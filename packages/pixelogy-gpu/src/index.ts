import { validateCamera } from './camera.js';
import { canvasRenderer, softwareFrame } from './canvas2d-renderer.js';
import { dimensions, frame, type Scene } from './scene.js';
import type { Backend } from './textures.js';
import type { GpuBackendKind, Surface, TileRenderer } from './types.js';
import { webgl2Renderer } from './webgl2-renderer.js';
import { webgpuRenderer } from './webgpu-renderer.js';

export type * from './types.js';
export { SpringCameraController } from './camera.js';
export { projectStack, extractOrthoSlice } from './projection.js';
export {
  LUT_NAMES,
  evaluateLutRgb,
  srgbToLinear,
  linearToSrgb,
  simulateCvdLinearRgb,
  simulateCvdSrgb,
} from './luts.js';
export {
  VOLUME3D_VERTEX_WGSL,
  VOLUME3D_FRAGMENT_WGSL,
  VOLUME3D_VERTEX_GLSL,
  VOLUME3D_FRAGMENT_GLSL,
  VOLUME3D_UNIFORM_FLOATS,
} from './shaders/volume3d-wgsl.js';
export {
  createVolume3dRenderer,
  computeVolume3dCamera,
  raycastPickLabel3d,
  renderVolume3dSoftware,
  type Volume3dRenderMode,
  type Volume3dFrameSpec,
  type Volume3dChannelInput,
  type Volume3dInputVolume,
  type Volume3dRendererHandle,
  type Volume3dCameraBasis,
} from './volume3d-webgpu.js';
export {
  QuadtreeTileAtlas,
  LruAtlasAllocator,
  HttpPyramidTileSource,
  createPyramidTileSource,
  buildPyramidLevels,
  selectPyramidLevel,
  computeVisibleTiles,
  resolveTileWithFallback,
  buildPageTableTextureData,
  decodePageTableEntry,
  tileKey,
  parseTileKey,
  normalizeTileCoord,
  bytesPerSample,
  DEFAULT_TILE_SIZE,
  DEFAULT_MAX_VRAM_BYTES as QUADTREE_DEFAULT_MAX_VRAM_BYTES,
  MAX_PYRAMID_CHANNELS,
  type VirtualPyramidPlan,
  type TileKey,
  type TileCoord,
  type PyramidLevelDescriptor,
  type PyramidCamera,
  type TileBounds,
  type PrioritizedTile,
  type VisibleTilesOptions,
  type ResidentSlotLookup,
  type ResolvedTileFallback,
  type PageTableEncoding,
  type PageTableBuffer,
  type DecodedPageTableEntry,
  type LruAtlasAllocatorOptions,
  type AtlasSlotRecord,
  type AtlasEviction,
  type AtlasAllocationResult,
  type AtlasVramStats,
  type TilePixelFormat,
  type TilePixelArray,
  type TileDataPayload,
  type PyramidTileSource,
  type HttpPyramidTileSourceOptions,
  type QuadtreeTileAtlasOptions,
  type TileStreamingReport,
  type BuildPageTableOptions,
} from './quadtree-atlas.js';
export * from './shaders/quadtree-wgsl.js';
export {
  Octree3dBrickCache,
  ObliqueMprPlane,
  serializeBrickKey,
  parseBrickKey,
  getParentBrickKey,
  getChildBrickKeys,
  computeVirtualVolumeStats,
  buildOctreeLevelSpecs,
  computeBrickMetadata,
  isBrickEmptyForWindow,
  computeAtlasGridLayout,
  selectVisibleBricks,
  packIndirectionMeta,
  unpackIndirectionMeta,
  decodeIndirectionEntry,
  buildOctreeIndirectionTexture,
  sampleObliqueSliceCpu,
  packOctree3dRaymarchUniforms,
  packObliqueMprUniforms,
  DEFAULT_BRICK_SIZE,
  DEFAULT_MAX_VRAM_BYTES as OCTREE3D_DEFAULT_MAX_VRAM_BYTES,
  DEFAULT_MAX_TEXTURE_DIM_3D,
  type OctreeBrickDtype,
  type BrickVoxelArray,
  type Vec3,
  type Quat4,
  type BrickKey,
  type OctreeLevelSpec,
  type VirtualVolumeStats,
  type BrickMetadata,
  type AtlasSlotCoord,
  type ResidentBrickEntry,
  type BrickCacheInsertResult,
  type BrickResolutionResult,
  type AtlasGridLayout,
  type Octree3dBrickCacheConfig,
  type Octree3dBrickCacheStats,
  type Octree3dChannelTransferConfig,
  type BrickSelectionOptions,
  type SelectedBrick,
  type BrickSelectionResult,
  type IndirectionEntry,
  type OctreeIndirectionTable,
  type ObliqueSlabMode,
  type ObliqueInterpolation,
  type CanonicalMprOrientation,
  type ObliqueMprPlaneConfig,
  type ObliqueSliceVolumeSource,
  type ObliqueSliceResult,
} from './octree3d-webgpu.js';
export {
  OCTREE3D_VERTEX_WGSL,
  OCTREE3D_RAYMARCH_U16_WGSL,
  OCTREE3D_RAYMARCH_F32_WGSL,
  OCTREE3D_OBLIQUE_MPR_U16_WGSL,
  OCTREE3D_OBLIQUE_MPR_F32_WGSL,
  buildOctree3dRaymarchWgsl,
  buildObliqueMprWgsl,
  OCTREE3D_MAX_CHANNELS,
  OCTREE3D_RAYMARCH_UNIFORM_FLOATS,
  OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS,
  INDIRECTION_FLAG_RESIDENT,
  INDIRECTION_FLAG_EMPTY,
  INDIRECTION_FLAG_FALLBACK,
  INDIRECTION_LOD_SHIFT,
  INDIRECTION_LOD_MASK,
} from './shaders/octree3d-wgsl.js';
export {
  SpatialTranscriptIndex,
  GpuTranscriptChunkPool,
  createTranscriptRenderer,
  selectVisibleTranscriptChunks,
  buildGeneDensityGrid,
  cameraToWorldBounds,
  packTranscripts,
  packTranscriptUniforms,
  packGeneCell,
  unpackGeneId,
  unpackCellBucket,
  hilbertXYToIndex,
  hilbertIndexToXY,
  geneBitmaskWordCount,
  createGeneBitmask,
  setGeneBit,
  hasGeneBit,
  createCellSelectionBitmask,
  TRANSCRIPT_STRIDE_12,
  TRANSCRIPT_STRIDE_16,
  DEFAULT_LOD_FRACTIONS,
  TRANSCRIPT_UNIFORM_FLOATS,
  type TranscriptBufferLayout,
  type TranscriptBounds,
  type TranscriptDatasetInput,
  type SpatialTranscriptIndexOptions,
  type SpatialTranscriptChunk,
  type TranscriptRecordView,
  type TranscriptViewportQuery,
  type TranscriptDrawRange,
  type TranscriptSelectionResult,
  type GeneDensityGridOptions,
  type GeneDensityGridResult,
  type GpuResidentChunkEntry,
  type TranscriptRenderFrame,
  type TranscriptRendererOptions,
  type TranscriptRendererHandle,
} from './transcript-renderer.js';
export {
  TRANSCRIPT_SHADER_COMPACT12_WGSL,
  TRANSCRIPT_SHADER_FULL16_WGSL,
  TRANSCRIPT_DENSITY_OVERLAY_WGSL,
  TRANSCRIPT_WGSL,
  TRANSCRIPT_UNIFORM_BYTES,
  OKABE_ITO_PALETTE,
  GLASBEY_PALETTE,
  resolveGenePaletteColor,
  buildGeneColorLut,
  createTranscriptShaderWgsl,
  type TranscriptShaderLayout,
  type TranscriptPaletteName,
  type GeneColorLutOptions,
} from './shaders/transcript-wgsl.js';

// Isolate canvas context types. A WebGPU canvas cannot later acquire a WebGL2
// or 2D context. Prefer an off-DOM HTMLCanvasElement over OffscreenCanvas+bitmaprenderer
// because macOS WebKit/WKWebView mis-scales transferFromImageBitmap on Retina displays
// and can keep stale WebGPU swapchain dimensions on resized OffscreenCanvas surfaces.
function surface(dest: Surface): Surface {
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, dest.width);
    canvas.height = Math.max(1, dest.height);
    return canvas;
  }
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(Math.max(1, dest.width), Math.max(1, dest.height));
  }
  return dest;
}
function present(dest: Surface, source: Surface) {
  const ctx = dest.getContext('2d') as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  if (ctx) {
    ctx.clearRect(0, 0, dest.width, dest.height);
    ctx.drawImage(source, 0, 0, dest.width, dest.height);
    return;
  }
  if ('transferToImageBitmap' in source) {
    const sink = dest.getContext('bitmaprenderer') as ImageBitmapRenderingContext | null;
    if (sink) {
      sink.transferFromImageBitmap(source.transferToImageBitmap());
      return;
    }
  }
  throw new Error('Presentation canvas is bound to an incompatible context');
}

export function createTileRenderer(preferred: 'auto' | GpuBackendKind = 'auto'): TileRenderer {
  const scene: Scene = { planes: new Map(), channels: new Map(), overlays: {} };
  let backend: GpuBackendKind = 'canvas2d-fallback';
  let reason: string | undefined;
  let dest: Surface | undefined, stage: Surface | undefined, driver: Backend | undefined;
  let alphaDriver: Backend | undefined;
  let generation = 0;

  function fallback(error: unknown) {
    reason = error instanceof Error ? error.message : String(error);
    const prev = driver;
    driver = undefined;
    stage = undefined;
    prev?.dispose();
    if (!dest) return;
    if (backend === 'webgpu') {
      try {
        const nextStage = surface(dest);
        driver = webgl2Renderer(nextStage);
        stage = nextStage;
        backend = 'webgl2';
        return;
      } catch (e) {
        reason += ' / ' + String(e);
      }
    }
    backend = 'canvas2d-fallback';
    const nextStage = surface(dest);
    driver = canvasRenderer(nextStage);
    stage = nextStage;
  }
  function render() {
    if (!dest || !driver || !stage) return dest ? undefined : renderer.renderToPixels();
    if (!dest.width || !dest.height) return;
    const f = frame(scene, dest.width, dest.height);
    if (f.overlays.sourceAlpha && stage !== dest) {
      alphaDriver ??= canvasRenderer(dest);
      alphaDriver.draw(f);
      return;
    }
    for (;;) {
      if (stage.width !== f.width) stage.width = f.width;
      if (stage.height !== f.height) stage.height = f.height;
      try {
        driver.draw(f);
        if (dest !== stage) present(dest, stage);
        return;
      } catch (error) {
        if (backend === 'canvas2d-fallback') throw error;
        fallback(error);
      }
    }
  }

  const renderer: TileRenderer = {
    get backend() {
      return scene.overlays.sourceAlpha ? 'canvas2d-fallback' : backend;
    },
    get fallbackReason() {
      return reason;
    },
    async init(canvas) {
      const id = ++generation;
      driver?.dispose();
      alphaDriver?.dispose();
      alphaDriver = undefined;
      driver = stage = undefined;
      dest = canvas;
      reason = undefined;
      backend = 'canvas2d-fallback';
      if (!canvas) return;
      if (
        preferred === 'canvas2d-fallback' ||
        (typeof OffscreenCanvas === 'undefined' && typeof document === 'undefined')
      ) {
        stage = canvas;
        driver = canvasRenderer(canvas);
        return;
      }
      stage = surface(canvas);
      try {
        if (preferred === 'webgl2') {
          backend = 'webgl2';
          driver = webgl2Renderer(stage);
        } else {
          backend = 'webgpu';
          const gpu = await webgpuRenderer(stage, (message) => {
            if (generation !== id || backend !== 'webgpu') return;
            try {
              fallback(message);
              render();
            } catch {
              // Scene may be transiently invalid while the GPU resets; next explicit render will draw.
            }
          });
          if (generation !== id || backend !== 'webgpu') gpu.dispose();
          else driver = gpu;
        }
      } catch (error) {
        if (id === generation) fallback(error);
      }
    },
    uploadPlane(input) {
      const { width, height, data, channel } = input;
      dimensions(width, height);
      if (
        !Number.isSafeInteger(channel) ||
        channel < 0 ||
        data.length !== width * height ||
        !(data instanceof Uint16Array || data instanceof Float32Array)
      )
        throw new RangeError('Invalid channel, dimensions or pixel type');
      const first = scene.planes.values().next().value;
      if (first && (first.width !== width || first.height !== height))
        throw new RangeError('Planes must be co-registered. Clear before switching image dimensions.');
      scene.planes.set(channel, { ...input });
    },
    replacePlanes(inputs) {
      let expectedWidth: number | undefined;
      let expectedHeight: number | undefined;
      for (const input of inputs) {
        const { width, height, data, channel } = input;
        dimensions(width, height);
        if (
          !Number.isSafeInteger(channel) ||
          channel < 0 ||
          data.length !== width * height ||
          !(data instanceof Uint16Array || data instanceof Float32Array)
        )
          throw new RangeError('Invalid channel, dimensions or pixel type');
        if (expectedWidth === undefined) {
          expectedWidth = width;
          expectedHeight = height;
        } else if (expectedWidth !== width || expectedHeight !== height) {
          throw new RangeError('Planes must be co-registered. Clear before switching image dimensions.');
        }
      }
      const prevFirst = scene.planes.values().next().value;
      const prevPlanes = new Map(scene.planes);
      const dimsChanged =
        expectedWidth === undefined ||
        (prevFirst !== undefined && (prevFirst.width !== expectedWidth || prevFirst.height !== expectedHeight));
      let layoutChanged = dimsChanged || prevPlanes.size !== inputs.length;
      if (!layoutChanged) {
        for (const input of inputs) {
          const prev = prevPlanes.get(input.channel);
          if (!prev || (prev.data instanceof Uint16Array) !== (input.data instanceof Uint16Array)) {
            layoutChanged = true;
            break;
          }
        }
      }
      scene.planes.clear();
      for (const input of inputs) scene.planes.set(input.channel, { ...input });
      if (dimsChanged) {
        scene.channels.clear();
        scene.overlays = { ...scene.overlays, sourceAlpha: undefined };
        if (scene.overlays.labels && expectedWidth !== undefined && expectedHeight !== undefined) {
          if (scene.overlays.labels.length !== expectedWidth * expectedHeight) {
            scene.overlays = { ...scene.overlays, labels: undefined };
          }
        } else if (expectedWidth === undefined) {
          scene.overlays = { ...scene.overlays, labels: undefined };
        }
      } else {
        for (const ch of [...scene.channels.keys()]) {
          const next = scene.planes.get(ch);
          const prev = prevPlanes.get(ch);
          if (!next || (prev && (prev.data instanceof Uint16Array) !== (next.data instanceof Uint16Array))) {
            scene.channels.delete(ch);
          }
        }
      }
      if (layoutChanged) driver?.clear?.();
    },
    setChannels(channels) {
      scene.channels = new Map(channels.map((c) => [c.channel, { ...c }]));
    },
    setCamera(camera) {
      validateCamera(camera);
      scene.camera = { ...camera };
    },
    setOverlays(overlays) {
      scene.overlays = { ...overlays };
    },
    render,
    renderToPixels(width, height) {
      const first = scene.planes.values().next().value;
      return softwareFrame(
        frame(
          scene,
          width ?? (dest?.width || first?.width || 1),
          height ?? (dest?.height || first?.height || 1),
        ),
      );
    },
    readPixel(x, y) {
      const first = scene.planes.values().next().value;
      if (
        !first ||
        !Number.isInteger(x) ||
        !Number.isInteger(y) ||
        x < 0 ||
        y < 0 ||
        x >= first.width ||
        y >= first.height
      )
        return null;
      const values: Record<number, number> = {};
      for (const [id, p] of scene.planes) values[id] = p.data[y * p.width + x]!;
      return { x, y, values };
    },
    clear() {
      scene.planes.clear();
      scene.channels.clear();
      scene.camera = undefined;
      scene.overlays = {};
      driver?.clear?.();
    },
    dispose() {
      ++generation;
      driver?.dispose();
      alphaDriver?.dispose();
      alphaDriver = undefined;
      driver = stage = dest = undefined;
      renderer.clear();
      backend = 'canvas2d-fallback';
    },
  };
  return renderer;
}
