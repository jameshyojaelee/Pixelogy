import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_BRICK_SIZE,
  DEFAULT_MAX_VRAM_BYTES,
  ObliqueMprPlane,
  Octree3dBrickCache,
  buildOctreeIndirectionTexture,
  buildOctreeLevelSpecs,
  computeAtlasGridLayout,
  computeBrickMetadata,
  computeVirtualVolumeStats,
  decodeIndirectionEntry,
  isBrickEmptyForWindow,
  packIndirectionMeta,
  packObliqueMprUniforms,
  packOctree3dRaymarchUniforms,
  parseBrickKey,
  sampleObliqueSliceCpu,
  selectVisibleBricks,
  serializeBrickKey,
  unpackIndirectionMeta,
  type BrickKey,
} from '../src/octree3d-webgpu.js';
import {
  INDIRECTION_FLAG_EMPTY,
  INDIRECTION_FLAG_FALLBACK,
  INDIRECTION_FLAG_RESIDENT,
  OCTREE3D_OBLIQUE_MPR_F32_WGSL,
  OCTREE3D_OBLIQUE_MPR_U16_WGSL,
  OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS,
  OCTREE3D_RAYMARCH_F32_WGSL,
  OCTREE3D_RAYMARCH_U16_WGSL,
  OCTREE3D_RAYMARCH_UNIFORM_FLOATS,
  OCTREE3D_VERTEX_WGSL,
} from '../src/shaders/octree3d-wgsl.js';
import { computeVolume3dCamera, type Volume3dFrameSpec } from '../src/volume3d-webgpu.js';

function makeFilledU16Brick(brickSize: number, value: number): Uint16Array {
  const arr = new Uint16Array(brickSize * brickSize * brickSize);
  arr.fill(value);
  return arr;
}

function makeFilledF32Brick(brickSize: number, value: number): Float32Array {
  const arr = new Float32Array(brickSize * brickSize * brickSize);
  arr.fill(value);
  return arr;
}

function makeBaseFrameSpec(overrides: Partial<Volume3dFrameSpec> = {}): Volume3dFrameSpec {
  return {
    width: 1024,
    height: 1024,
    yaw: 0,
    pitch: 0,
    zoom: 1.0,
    zScale: 1.0,
    mode: 'mip',
    clipX: [0, 1],
    clipY: [0, 1],
    clipZ: [0, 1],
    ...overrides,
  };
}

describe('Track 3B-2: Bricked 64^3 Multi-Resolution 3D Octree Cache & Oblique MPR Slicer', () => {
  describe('50+ GB virtual volume brick grid & pyramid math (overflow-safe)', () => {
    it('computes exact 50+ GB (2048x2048x2048 x 3ch u16) statistics and 6-level 64^3 pyramid without 32-bit overflow', () => {
      const stats = computeVirtualVolumeStats([2048, 2048, 2048], 3, 'u16', DEFAULT_BRICK_SIZE);

      expect(stats.totalVoxelsPerChannel).toBe(8_589_934_592n);
      expect(stats.totalVoxelsAllChannels).toBe(25_769_803_776n);
      expect(stats.totalBytes).toBe(51_539_607_552n); // 48 GiB / 51.54 GB (> 12x uint32 max)
      expect(stats.totalGiB).toBeCloseTo(48.0, 6);
      expect(stats.totalGB).toBeCloseTo(51.539607552, 6);
      expect(stats.brickGrid).toEqual([32, 32, 32]);
      expect(stats.bricksPerChannel).toBe(32_768);
      expect(stats.totalBricksAllChannels).toBe(98_304);
      expect(stats.bytesPerBrick).toBe(64 * 64 * 64 * 2); // 512 KiB

      const levels = buildOctreeLevelSpecs({
        dims: [2048, 2048, 2048],
        voxelUm: [0.325, 0.325, 1.0],
        brickSize: 64,
      });

      expect(levels.length).toBe(6); // 2048 -> 1024 -> 512 -> 256 -> 128 -> 64
      expect(levels[0]!.brickGrid).toEqual([32, 32, 32]);
      expect(levels[0]!.scaleFactor).toEqual([1, 1, 1]);
      expect(levels[3]!.dims).toEqual([256, 256, 256]);
      expect(levels[3]!.brickGrid).toEqual([4, 4, 4]);
      expect(levels[3]!.scaleFactor).toEqual([8, 8, 8]);
      expect(levels[5]!.dims).toEqual([64, 64, 64]);
      expect(levels[5]!.brickGrid).toEqual([1, 1, 1]);
      expect(levels[5]!.scaleFactor).toEqual([32, 32, 32]);
      expect(levels[5]!.voxelUm[0]).toBeCloseTo(0.325 * 32, 6);
      expect(levels[5]!.voxelUm[2]).toBeCloseTo(32.0, 6);

      // Verify anisotropic Z pyramid preserves Z resolution until physical pitch catches up
      const anisoLevels = buildOctreeLevelSpecs({
        dims: [2048, 2048, 512],
        voxelUm: [0.5, 0.5, 2.0],
        brickSize: 64,
        anisotropicZ: true,
      });
      expect(anisoLevels[1]!.dims).toEqual([1024, 1024, 512]);
      expect(anisoLevels[1]!.scaleFactor).toEqual([2, 2, 1]);
      expect(anisoLevels[2]!.dims).toEqual([512, 512, 512]);
      expect(anisoLevels[2]!.scaleFactor).toEqual([4, 4, 1]);
      expect(anisoLevels[3]!.dims).toEqual([256, 256, 256]);
      expect(anisoLevels[3]!.scaleFactor).toEqual([8, 8, 2]);
    });

    it('handles >500 GB f32 virtual volumes (4096x4096x2048 x 4ch f32) without overflow', () => {
      const stats = computeVirtualVolumeStats([4096, 4096, 2048], 4, 'f32', 64);
      expect(stats.totalVoxelsPerChannel).toBe(34_359_738_368n);
      expect(stats.totalBytes).toBe(549_755_813_888n); // 512 GiB
      expect(stats.totalGiB).toBeCloseTo(512.0, 6);
      expect(stats.brickGrid).toEqual([64, 64, 32]);
      expect(stats.totalBricksAllChannels).toBe(64 * 64 * 32 * 4);
    });

    it('round-trips BrickKey serialization and parsing cleanly', () => {
      const key: BrickKey = { level: 2, channel: 3, bx: 17, by: 9, bz: 31 };
      const id = serializeBrickKey(key);
      expect(id).toBe('2:3:17,9,31');
      expect(parseBrickKey(id)).toEqual(key);
    });
  });

  describe('Empty-space skipping accuracy & metadata', () => {
    it('classifies empty vs sparse non-empty u16 and f32 bricks and consumes 0 VRAM slots for empty bricks', () => {
      const cacheU16 = new Octree3dBrickCache({
        brickSize: 8,
        dtype: 'u16',
        maxVramBytes: 64 * 1024,
        emptyThreshold: 10,
      });

      const emptyKey: BrickKey = { level: 0, channel: 0, bx: 0, by: 0, bz: 0 };
      const belowThreshData = makeFilledU16Brick(8, 10);
      const resEmpty = cacheU16.put(emptyKey, belowThreshData);
      expect(resEmpty.status).toBe('empty_skipped');
      expect(resEmpty.slot).toBeNull();
      expect(resEmpty.metadata.isEmpty).toBe(true);
      expect(resEmpty.metadata.maxVal).toBe(10);
      expect(resEmpty.metadata.nonZeroCount).toBe(0);
      expect(cacheU16.getStats().residentCount).toBe(0);
      expect(cacheU16.getStats().usedVramBytes).toBe(0);
      expect(cacheU16.getStats().knownEmptyCount).toBe(1);

      // Single bright voxel makes brick non-empty
      const sparseKey: BrickKey = { level: 0, channel: 0, bx: 1, by: 0, bz: 0 };
      const sparseData = makeFilledU16Brick(8, 0);
      sparseData[123] = 4095;
      const resSparse = cacheU16.put(sparseKey, sparseData);
      expect(resSparse.status).toBe('inserted');
      expect(resSparse.slot).not.toBeNull();
      expect(resSparse.metadata.isEmpty).toBe(false);
      expect(resSparse.metadata.minVal).toBe(0);
      expect(resSparse.metadata.maxVal).toBe(4095);
      expect(resSparse.metadata.nonZeroCount).toBe(1);
      expect(cacheU16.getStats().residentCount).toBe(1);

      // Dynamic window culling detects bricks below display window minimum
      expect(isBrickEmptyForWindow(resSparse.metadata, 5000)).toBe(true);
      expect(isBrickEmptyForWindow(resSparse.metadata, 1000)).toBe(false);

      // Overwriting a resident brick with an empty brick releases its physical VRAM slot
      const resCleared = cacheU16.put(sparseKey, makeFilledU16Brick(8, 0));
      expect(resCleared.status).toBe('empty_skipped');
      expect(cacheU16.getStats().residentCount).toBe(0);

      // f32 brick with NaN values still detects valid extrema or empty when all NaN
      const allNan = new Float32Array(8 * 8 * 8).fill(Number.NaN);
      const nanMeta = computeBrickMetadata(emptyKey, allNan);
      expect(nanMeta.isEmpty).toBe(true);
      expect(nanMeta.nonZeroCount).toBe(0);

      const f32Mixed = new Float32Array(8 * 8 * 8).fill(-0.5);
      f32Mixed[0] = Number.NaN;
      f32Mixed[42] = 12.75;
      const f32Meta = computeBrickMetadata(sparseKey, f32Mixed, 0);
      expect(f32Meta.isEmpty).toBe(false);
      expect(f32Meta.minVal).toBeCloseTo(-0.5, 6);
      expect(f32Meta.maxVal).toBeCloseTo(12.75, 6);
      expect(f32Meta.nonZeroCount).toBe(1);
    });
  });

  describe('LRU eviction under strict 256 MiB VRAM cap (u16 and f32)', () => {
    it('packs exact 64^3 3D atlas layouts strictly within 256 MiB cap for u16 (512 slots) and f32 (256 slots)', () => {
      const u16Layout = computeAtlasGridLayout(DEFAULT_MAX_VRAM_BYTES, 64, 'u16');
      expect(u16Layout.bytesPerBrick).toBe(524_288); // 512 KiB
      expect(u16Layout.capacitySlots).toBe(512);
      expect(u16Layout.gridBricks).toEqual([8, 8, 8]);
      expect(u16Layout.dimsVoxels).toEqual([512, 512, 512]);
      expect(u16Layout.allocatedVramBytes).toBe(DEFAULT_MAX_VRAM_BYTES);

      const f32Layout = computeAtlasGridLayout(DEFAULT_MAX_VRAM_BYTES, 64, 'f32');
      expect(f32Layout.bytesPerBrick).toBe(1_048_576); // 1 MiB
      expect(f32Layout.capacitySlots).toBe(256);
      expect(f32Layout.gridBricks).toEqual([8, 8, 4]);
      expect(f32Layout.dimsVoxels).toEqual([512, 512, 256]);
      expect(f32Layout.allocatedVramBytes).toBe(DEFAULT_MAX_VRAM_BYTES);
    });

    it('evicts strictly in LRU order under 256 MiB VRAM cap and protects pinned coarse ancestors', () => {
      const cache = new Octree3dBrickCache({
        brickSize: 64,
        dtype: 'u16',
        maxVramBytes: DEFAULT_MAX_VRAM_BYTES, // 256 MiB -> 512 slots
      });
      expect(cache.capacitySlots).toBe(512);

      // Pin coarse root brick at slot 0
      const rootKey: BrickKey = { level: 5, channel: 0, bx: 0, by: 0, bz: 0 };
      const sharedNonEmpty = new Uint16Array(64 * 64 * 64);
      sharedNonEmpty[0] = 500;
      const rootInsert = cache.put(rootKey, sharedNonEmpty, { pinned: true });
      expect(rootInsert.status).toBe('inserted');

      // Fill remaining 511 slots with level-0 bricks
      const keys: BrickKey[] = [];
      for (let i = 0; i < 511; i += 1) {
        const k: BrickKey = {
          level: 0,
          channel: 0,
          bx: i % 32,
          by: Math.floor(i / 32) % 32,
          bz: Math.floor(i / 1024),
        };
        keys.push(k);
        const r = cache.put(k, sharedNonEmpty);
        expect(r.evictedKey).toBeNull();
      }
      expect(cache.getStats().residentCount).toBe(512);
      expect(cache.getStats().usedVramBytes).toBe(DEFAULT_MAX_VRAM_BYTES);

      // Touch keys[0] so keys[1] becomes the oldest unpinned LRU victim
      expect(cache.get(keys[0]!)).toBeDefined();

      // Insert 10 more bricks -> must evict keys[1..10], never rootKey and never keys[0]
      for (let extra = 0; extra < 10; extra += 1) {
        const newKey: BrickKey = { level: 0, channel: 1, bx: extra, by: 0, bz: 0 };
        const res = cache.put(newKey, sharedNonEmpty);
        expect(res.evictedKey).toEqual(keys[extra + 1]!);
        expect(cache.getStats().usedVramBytes).toBeLessThanOrEqual(DEFAULT_MAX_VRAM_BYTES);
        expect(cache.getStats().residentCount).toBe(512);
      }

      expect(cache.has(rootKey)).toBe(true);
      expect(cache.has(keys[0]!)).toBe(true);
      expect(cache.has(keys[1]!)).toBe(false);
      expect(cache.has(keys[10]!)).toBe(false);
      expect(cache.has(keys[11]!)).toBe(true);
      expect(cache.getStats().evictions).toBe(10);
    });

    it('uploads 256-byte-aligned 3D sub-bricks and indirection texture to a mocked WebGPU device', () => {
      const writeCalls: Array<{ bytesPerRow: number; origin: number[]; size: number[] }> = [];
      const createdFormats: string[] = [];
      const mockDevice = {
        createTexture: vi.fn((desc: { format: string; size: number[] }) => {
          createdFormats.push(desc.format);
          return { destroy: vi.fn(), size: desc.size };
        }),
        queue: {
          writeTexture: vi.fn(
            (
              dest: { origin?: number[] },
              _data: unknown,
              layout: { bytesPerRow: number },
              size: number[],
            ) => {
              writeCalls.push({
                bytesPerRow: layout.bytesPerRow,
                origin: dest.origin ?? [0, 0, 0],
                size,
              });
            },
          ),
        },
      } as unknown as GPUDevice;

      const origUsage = (globalThis as Record<string, unknown>)['GPUTextureUsage'];
      (globalThis as Record<string, unknown>)['GPUTextureUsage'] = { TEXTURE_BINDING: 4, COPY_DST: 2 };
      try {
        const levels = buildOctreeLevelSpecs({ dims: [16, 16, 16], brickSize: 8 });
        const cache = new Octree3dBrickCache({
          brickSize: 8,
          dtype: 'f32',
          maxVramBytes: 64 * 1024,
          device: mockDevice,
        });
        cache.put({ level: 0, channel: 0, bx: 0, by: 0, bz: 0 }, makeFilledF32Brick(8, 2.5));
        const table = buildOctreeIndirectionTexture(cache, levels, {
          baseLevel: 0,
          channels: [0],
          device: mockDevice,
        });

        expect(createdFormats).toEqual(['r32float', 'rgba16uint']);
        expect(table.texture).toBeDefined();
        expect(writeCalls.length).toBe(2);
        for (const call of writeCalls) {
          expect(call.bytesPerRow % 256).toBe(0);
        }
        cache.dispose();
      } finally {
        (globalThis as Record<string, unknown>)['GPUTextureUsage'] = origUsage;
      }
    });
  });

  describe('Coarse-to-fine parent fallback, indirection table & screen-space LOD selection', () => {
    it('maps resident fine bricks, coarse parent fallbacks with exact lodDelta, and empty bricks in the 3D indirection table', () => {
      const levels = buildOctreeLevelSpecs({ dims: [256, 256, 256], brickSize: 64 });
      // levels: 0 -> 4x4x4 bricks, 1 -> 2x2x2 bricks, 2 -> 1x1x1 root brick
      expect(levels.map((l) => l.brickGrid)).toEqual([
        [4, 4, 4],
        [2, 2, 2],
        [1, 1, 1],
      ]);

      const cache = new Octree3dBrickCache({
        brickSize: 8,
        dtype: 'u16',
        maxVramBytes: 128 * 1024,
      });
      const dummyBrick = makeFilledU16Brick(8, 100);
      const emptyBrick = makeFilledU16Brick(8, 0);

      // Load root (level 2), one mid brick (level 1: 0,0,0), one fine brick (level 0: 0,0,0), and mark (0,1,0,0) empty
      const rootRes = cache.put({ level: 2, channel: 0, bx: 0, by: 0, bz: 0 }, dummyBrick, { pinned: true });
      const midRes = cache.put({ level: 1, channel: 0, bx: 0, by: 0, bz: 0 }, dummyBrick);
      const fineRes = cache.put({ level: 0, channel: 0, bx: 0, by: 0, bz: 0 }, dummyBrick);
      cache.put({ level: 0, channel: 0, bx: 1, by: 0, bz: 0 }, emptyBrick);

      const table = buildOctreeIndirectionTexture(cache, levels, { baseLevel: 0, channels: [0] });
      expect(table.textureDims).toEqual([4, 4, 4]);
      expect(table.stats.residentExact).toBe(1);
      expect(table.stats.empty).toBe(1);
      expect(table.stats.residentFallback).toBe(64 - 2);
      expect(table.stats.missing).toBe(0);

      // Exact fine leaf (0,0,0) -> lodDelta 0, lodScale 1, fineRes.slot
      const eFine = decodeIndirectionEntry(table, 0, 0, 0, 0);
      expect(eFine.resident).toBe(true);
      expect(eFine.isFallback).toBe(false);
      expect(eFine.isEmpty).toBe(false);
      expect(eFine.lodDelta).toBe(0);
      expect(eFine.lodScale).toBe(1);
      expect([eFine.slotX, eFine.slotY, eFine.slotZ]).toEqual([
        fineRes.slot!.slotX,
        fineRes.slot!.slotY,
        fineRes.slot!.slotZ,
      ]);

      // Empty leaf (1,0,0) -> isEmpty true, resident false
      const eEmpty = decodeIndirectionEntry(table, 1, 0, 0, 0);
      expect(eEmpty.isEmpty).toBe(true);
      expect(eEmpty.resident).toBe(false);

      // Sibling (0,1,0) under mid (0,0,0) -> falls back to level 1 (lodDelta=1, lodScale=2)
      const eMidFallback = decodeIndirectionEntry(table, 0, 1, 0, 0);
      expect(eMidFallback.resident).toBe(true);
      expect(eMidFallback.isFallback).toBe(true);
      expect(eMidFallback.lodDelta).toBe(1);
      expect(eMidFallback.lodScale).toBe(2);
      expect([eMidFallback.slotX, eMidFallback.slotY, eMidFallback.slotZ]).toEqual([
        midRes.slot!.slotX,
        midRes.slot!.slotY,
        midRes.slot!.slotZ,
      ]);

      // Far leaf (3,3,3) -> falls back to root level 2 (lodDelta=2, lodScale=4)
      const eRootFallback = decodeIndirectionEntry(table, 3, 3, 3, 0);
      expect(eRootFallback.resident).toBe(true);
      expect(eRootFallback.isFallback).toBe(true);
      expect(eRootFallback.lodDelta).toBe(2);
      expect(eRootFallback.lodScale).toBe(4);
      expect([eRootFallback.slotX, eRootFallback.slotY, eRootFallback.slotZ]).toEqual([
        rootRes.slot!.slotX,
        rootRes.slot!.slotY,
        rootRes.slot!.slotZ,
      ]);

      // Verify bit-pack roundtrip
      const packed = packIndirectionMeta({ resident: true, isFallback: true }, 3);
      expect(packed & INDIRECTION_FLAG_RESIDENT).toBeTruthy();
      expect(packed & INDIRECTION_FLAG_FALLBACK).toBeTruthy();
      expect(packed & INDIRECTION_FLAG_EMPTY).toBe(0);
      expect(unpackIndirectionMeta(packed)).toEqual({
        resident: true,
        isEmpty: false,
        isFallback: true,
        lodDelta: 3,
        lodScale: 8,
      });
    });

    it('selects screen-space LOD bricks with frustum culling, empty skipping, budget cap, and fallback ancestors', () => {
      const levels = buildOctreeLevelSpecs({ dims: [512, 512, 512], brickSize: 64 });
      // levels: 0(8^3), 1(4^3), 2(2^3), 3(1^3)
      const farCam = computeVolume3dCamera(makeBaseFrameSpec({ zoom: 0.2, width: 256, height: 256 }), 512, 512, 512);
      const nearCam = computeVolume3dCamera(makeBaseFrameSpec({ zoom: 4.0, width: 1024, height: 1024 }), 512, 512, 512);

      // Far zoom on small viewport selects coarser bricks than high zoom on 1024px viewport
      const farSel = selectVisibleBricks(farCam, levels, [256, 256], 64);
      const nearSel = selectVisibleBricks(nearCam, levels, [1024, 1024], 32);

      expect(farSel.bricks.length).toBeGreaterThan(0);
      expect(nearSel.bricks.length).toBeGreaterThan(0);
      expect(nearSel.bricks.length).toBeLessThanOrEqual(32);

      const minLevelFar = Math.min(...farSel.bricks.map((b) => b.key.level));
      const minLevelNear = Math.min(...nearSel.bricks.map((b) => b.key.level));
      expect(minLevelNear).toBeLessThan(minLevelFar);
      expect(nearSel.fallbackAncestors.length).toBeGreaterThan(0);
      expect(nearSel.stats.frustumCulled).toBeGreaterThan(0);

      // Empty-space metadata skips entire empty octants
      const metadata = new Map<string, ReturnType<typeof computeBrickMetadata>>();
      for (let bz = 0; bz < 2; bz += 1) {
        for (let by = 0; by < 2; by += 1) {
          for (let bx = 0; bx < 2; bx += 1) {
            const k: BrickKey = { level: 2, channel: 0, bx, by, bz };
            if (bx === 0) {
              metadata.set(serializeBrickKey(k), {
                key: k,
                minVal: 0,
                maxVal: 0,
                isEmpty: true,
                nonZeroCount: 0,
              });
            }
          }
        }
      }
      const skipSel = selectVisibleBricks(nearCam, levels, [1024, 1024], 64, { metadata });
      expect(skipSel.stats.emptySkipped).toBeGreaterThanOrEqual(4);
      for (const b of skipSel.bricks) {
        // No brick from the empty left half (worldMax.x <= 0) should be selected
        expect(b.worldMax[0]).toBeGreaterThan(0);
      }

      // Clip box strictly culls clipped-out bricks
      const clipSel = selectVisibleBricks(nearCam, levels, [1024, 1024], 64, {
        clipMin: [0.5, 0.5, 0.5],
        clipMax: [1.0, 1.0, 1.0],
      });
      expect(clipSel.stats.clipCulled).toBeGreaterThan(0);
      for (const b of clipSel.bricks) {
        expect(b.worldMax[0]).toBeGreaterThan(0);
        expect(b.worldMax[1]).toBeGreaterThan(0);
        expect(b.worldMax[2]).toBeGreaterThan(0);
      }
    });
  });

  describe('Exact CPU Oblique MPR slicing on axial, coronal, sagittal & 45° diagonal slabs', () => {
    // Anisotropic analytical linear field: f(x_um, y_um, z_um) = A*x + B*y + C*z + D
    const dims: readonly [number, number, number] = [24, 20, 16];
    const voxelUm: readonly [number, number, number] = [0.5, 1.0, 2.0];
    const A = 3.0;
    const B = -2.0;
    const C = 5.0;
    const D = 100.0;
    const evalField = (xUm: number, yUm: number, zUm: number) => A * xUm + B * yUm + C * zUm + D;

    const makeLinearVolume = (): Float32Array => {
      const [vx, vy, nz] = dims;
      const data = new Float32Array(vx * vy * nz);
      for (let z = 0; z < nz; z += 1) {
        const zUm = (z + 0.5) * voxelUm[2];
        for (let y = 0; y < vy; y += 1) {
          const yUm = (y + 0.5) * voxelUm[1];
          for (let x = 0; x < vx; x += 1) {
            const xUm = (x + 0.5) * voxelUm[0];
            data[z * vx * vy + y * vx + x] = evalField(xUm, yUm, zUm);
          }
        }
      }
      return data;
    };

    const volumeData = makeLinearVolume();
    const denseSource = { kind: 'dense' as const, dims, data: volumeData };
    const centerUm: readonly [number, number, number] = [
      dims[0] * 0.5 * voxelUm[0], // 6.0 um
      dims[1] * 0.5 * voxelUm[1], // 10.0 um
      dims[2] * 0.5 * voxelUm[2], // 16.0 um
    ];

    it('matches analytical ground truth on axial, coronal, and sagittal canonical planes', () => {
      const orientations = ['axial', 'coronal', 'sagittal'] as const;
      for (const orient of orientations) {
        const plane = ObliqueMprPlane.preset(orient, centerUm, voxelUm, {
          pixelSpacingUm: 0.5,
          slabMode: 'slice',
          interpolation: 'trilinear',
        });
        const res = sampleObliqueSliceCpu(denseSource, plane, 16, 16);
        let checked = 0;

        for (let py = 0; py < res.height; py += 1) {
          for (let px = 0; px < res.width; px += 1) {
            const pUm = plane.pixelToWorldUm(px, py, res.width, res.height);
            const vox = plane.worldUmToVoxel(pUm);
            // Strictly interior points (away from 0.5-voxel boundary clamping) must match exact analytical field
            if (
              vox[0] >= 0.5 &&
              vox[0] <= dims[0] - 0.5 &&
              vox[1] >= 0.5 &&
              vox[1] <= dims[1] - 0.5 &&
              vox[2] >= 0.5 &&
              vox[2] <= dims[2] - 0.5
            ) {
              const expected = evalField(pUm[0], pUm[1], pUm[2]);
              const actual = res.data[py * res.width + px]!;
              expect(actual).toBeCloseTo(expected, 4);
              expect(res.insideMask[py * res.width + px]).toBe(1);
              checked += 1;
            }
          }
        }
        expect(checked).toBeGreaterThan(100);
      }
    });

    it('matches analytical ground truth on a 45-degree oblique diagonal plane & thick slabs (MIP, MinIP, Mean)', () => {
      // Rotate 45° around axis (1, 1, 0) using quaternion/axis-angle
      const thinPlane = ObliqueMprPlane.fromAxisAngle(
        centerUm,
        [1, 1, 0],
        Math.PI / 4,
        voxelUm,
        { pixelSpacingUm: 0.5, slabMode: 'slice', interpolation: 'trilinear' },
      );

      // Orthonormal right-handed basis check
      const dotUV =
        thinPlane.axisU[0] * thinPlane.axisV[0] +
        thinPlane.axisU[1] * thinPlane.axisV[1] +
        thinPlane.axisU[2] * thinPlane.axisV[2];
      const dotUN =
        thinPlane.axisU[0] * thinPlane.normal[0] +
        thinPlane.axisU[1] * thinPlane.normal[1] +
        thinPlane.axisU[2] * thinPlane.normal[2];
      expect(dotUV).toBeCloseTo(0, 6);
      expect(dotUN).toBeCloseTo(0, 6);

      const thinSlice = sampleObliqueSliceCpu(denseSource, thinPlane, 12, 12);
      let checkedThin = 0;
      for (let py = 0; py < 12; py += 1) {
        for (let px = 0; px < 12; px += 1) {
          const pUm = thinPlane.pixelToWorldUm(px, py, 12, 12);
          const vox = thinPlane.worldUmToVoxel(pUm);
          if (
            vox[0] >= 0.5 &&
            vox[0] <= dims[0] - 0.5 &&
            vox[1] >= 0.5 &&
            vox[1] <= dims[1] - 0.5 &&
            vox[2] >= 0.5 &&
            vox[2] <= dims[2] - 0.5
          ) {
            expect(thinSlice.data[py * 12 + px]!).toBeCloseTo(evalField(pUm[0], pUm[1], pUm[2]), 3);
            checkedThin += 1;
          }
        }
      }
      expect(checkedThin).toBeGreaterThan(60);

      // 45-degree diagonal plane constructed from normal = (1, 0, 1)/sqrt(2) with thick slab T = 4.0 um
      const slabT = 4.0;
      const diagNormal: readonly [number, number, number] = [Math.SQRT1_2, 0, Math.SQRT1_2];
      const gradDotN = Math.abs(A * diagNormal[0] + B * diagNormal[1] + C * diagNormal[2]);

      const mipPlane = ObliqueMprPlane.fromNormal(centerUm, diagNormal, voxelUm, {
        pixelSpacingUm: 0.4,
        slabThicknessUm: slabT,
        slabSteps: 17,
        slabMode: 'mip',
      });
      const minipPlane = ObliqueMprPlane.fromNormal(centerUm, diagNormal, voxelUm, {
        pixelSpacingUm: 0.4,
        slabThicknessUm: slabT,
        slabSteps: 17,
        slabMode: 'minip',
      });
      const meanPlane = ObliqueMprPlane.fromNormal(centerUm, diagNormal, voxelUm, {
        pixelSpacingUm: 0.4,
        slabThicknessUm: slabT,
        slabSteps: 17,
        slabMode: 'mean',
      });

      const mipRes = sampleObliqueSliceCpu(denseSource, mipPlane, 9, 9);
      const minipRes = sampleObliqueSliceCpu(denseSource, minipPlane, 9, 9);
      const meanRes = sampleObliqueSliceCpu(denseSource, meanPlane, 9, 9);

      // Check central pixel (4, 4) where entire +/- 2 um slab stays strictly inside volume bounds
      const idx = 4 * 9 + 4;
      const pCenter = mipPlane.pixelToWorldUm(4, 4, 9, 9);
      const fCenter = evalField(pCenter[0], pCenter[1], pCenter[2]);

      expect(meanRes.data[idx]!).toBeCloseTo(fCenter, 3);
      expect(mipRes.data[idx]!).toBeCloseTo(fCenter + 0.5 * slabT * gradDotN, 3);
      expect(minipRes.data[idx]!).toBeCloseTo(fCenter - 0.5 * slabT * gradDotN, 3);
      expect(mipRes.data[idx]!).toBeGreaterThan(meanRes.data[idx]!);
      expect(meanRes.data[idx]!).toBeGreaterThan(minipRes.data[idx]!);
    });

    it('samples oblique slices directly from CPU-mirrored Octree3dBrickCache including coarse parent fallback', () => {
      const levels = buildOctreeLevelSpecs({ dims: [16, 16, 16], voxelUm: [1, 1, 1], brickSize: 8 });
      const cache = new Octree3dBrickCache({
        brickSize: 8,
        dtype: 'u16',
        maxVramBytes: 64 * 1024,
        keepCpuMirror: true,
      });

      // Coarse root (level 1, 1x1x1 brick) filled with 200; fine brick (0,0,0) filled with 1000
      cache.put({ level: 1, channel: 0, bx: 0, by: 0, bz: 0 }, makeFilledU16Brick(8, 200), { pinned: true });
      cache.put({ level: 0, channel: 0, bx: 0, by: 0, bz: 0 }, makeFilledU16Brick(8, 1000));

      const plane = ObliqueMprPlane.preset('axial', [8, 8, 4], [1, 1, 1], {
        pixelSpacingUm: 1,
        slabMode: 'slice',
      });
      const res = sampleObliqueSliceCpu(
        { kind: 'octree', cache, levels, channel: 0, baseLevel: 0 },
        plane,
        16,
        16,
      );

      // Inside fine brick (px=3, py=3, z=4) -> 1000
      expect(res.data[3 * 16 + 3]!).toBeCloseTo(1000, 4);
      // Outside fine brick (px=12, py=12, z=4) -> falls back to coarse root -> 200
      expect(res.data[12 * 16 + 12]!).toBeCloseTo(200, 4);
    });
  });

  describe('WGSL shader & uniform packing invariants', () => {
    it('exports valid pure WGSL octree raymarching & oblique MPR shaders for native u16 and f32', () => {
      expect(OCTREE3D_VERTEX_WGSL).toContain('@vertex');
      expect(OCTREE3D_RAYMARCH_UNIFORM_FLOATS).toBe(92);
      expect(OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS).toBe(80);

      // Native u16 vs f32 brick atlas bindings
      expect(OCTREE3D_RAYMARCH_U16_WGSL).toContain('var brickAtlas: texture_3d<u32>');
      expect(OCTREE3D_RAYMARCH_F32_WGSL).toContain('var brickAtlas: texture_3d<f32>');
      expect(OCTREE3D_OBLIQUE_MPR_U16_WGSL).toContain('var brickAtlas: texture_3d<u32>');
      expect(OCTREE3D_OBLIQUE_MPR_F32_WGSL).toContain('var brickAtlas: texture_3d<f32>');

      // Indirection table, DDA empty-space skipping, all 4 modes, GPU transfer functions
      for (const wgsl of [OCTREE3D_RAYMARCH_U16_WGSL, OCTREE3D_RAYMARCH_F32_WGSL]) {
        expect(wgsl).toContain('var indirectionTex: texture_3d<u32>');
        expect(wgsl).toContain('var lutTex: texture_2d<f32>');
        expect(wgsl).toContain('var labelAtlas: texture_3d<u32>');
        expect(wgsl).toContain('fn isBrickCellEmpty');
        expect(wgsl).toContain('fn sampleBrickScalar');
        expect(wgsl).toContain('fn evalChannelTransfer');
        expect(wgsl).toContain('fn blinnPhong');
        expect(wgsl).toContain('fn glasbeyColor');
        expect(wgsl).toContain('tDelta');
        expect(wgsl).toContain('tMax');
        expect(wgsl).toContain('mode == 3');
        expect(wgsl).toContain('mode == 2');
        expect(wgsl).toContain('mode == 1');
      }

      // Oblique MPR thick-slab modes & anisotropic voxelUm sampling
      for (const wgsl of [OCTREE3D_OBLIQUE_MPR_U16_WGSL, OCTREE3D_OBLIQUE_MPR_F32_WGSL]) {
        expect(wgsl).toContain('struct ObliqueMprUniforms');
        expect(wgsl).toContain('voxelUm');
        expect(wgsl).toContain('slabThickness');
        expect(wgsl).toContain('slabMode == 1');
        expect(wgsl).toContain('slabMode == 2');
        expect(wgsl).toContain('slabMode == 3');
        expect(wgsl).toContain('fn lookupIndirection');
        expect(wgsl).toContain('fn evalChannelTransfer');
      }
    });

    it('packs raymarch and oblique MPR uniform buffers to exact 16-byte-aligned WGSL sizes', () => {
      const levels = buildOctreeLevelSpecs({ dims: [1024, 1024, 512], brickSize: 64 });
      const channels = [
        { channel: 0, windowMin: 100, windowMax: 4100, gamma: 1.2, opacity: 0.9, color: [0, 1, 1] as const },
        { channel: 1, windowMin: 0, windowMax: 65535, invert: true, lutRow: 2 },
      ];

      const rayBuf = packOctree3dRaymarchUniforms(makeBaseFrameSpec({ mode: 'alpha' }), levels[0]!, channels);
      expect(rayBuf.byteLength).toBe(OCTREE3D_RAYMARCH_UNIFORM_FLOATS * 4);
      expect(rayBuf.byteLength % 16).toBe(0);
      const rayU32 = new Uint32Array(rayBuf);
      expect(rayU32[32]).toBe(1024);
      expect(rayU32[34]).toBe(512);
      expect(rayU32[36]).toBe(16);
      expect(rayU32[39]).toBe(64);
      expect(rayU32[40]).toBe(2);

      const plane = ObliqueMprPlane.fromNormal([256, 256, 128], [1, 1, 1], [0.5, 0.5, 1.0], {
        pixelSpacingUm: 0.5,
        slabThicknessUm: 5.0,
        slabMode: 'mip',
      });
      const mprBuf = packObliqueMprUniforms(
        plane,
        512,
        512,
        levels[0]!.dims,
        levels[0]!.brickGrid,
        64,
        channels,
      );
      expect(mprBuf.byteLength).toBe(OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS * 4);
      expect(mprBuf.byteLength % 16).toBe(0);
      const mprF32 = new Float32Array(mprBuf);
      expect(mprF32[0]).toBe(512);
      expect(mprF32[3]).toBe(5.0);
      expect(mprF32[11]).toBe(1); // mip
    });
  });
});
