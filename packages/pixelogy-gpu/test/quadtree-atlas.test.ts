import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_MAX_VRAM_BYTES,
  DEFAULT_TILE_SIZE,
  HttpPyramidTileSource,
  LruAtlasAllocator,
  MAX_PYRAMID_CHANNELS,
  QuadtreeTileAtlas,
  buildPageTableTextureData,
  buildPyramidLevels,
  bytesPerSample,
  computeVisibleTiles,
  createPyramidTileSource,
  decodePageTableEntry,
  parseTileKey,
  resolveTileWithFallback,
  selectPyramidLevel,
  tileKey,
  type PyramidCamera,
  type TileKey,
} from '../src/quadtree-atlas.js';
import {
  QUADTREE_BINDINGS,
  QUADTREE_FRAGMENT_FLOAT_WGSL,
  QUADTREE_FRAGMENT_WGSL,
  QUADTREE_UNIFORM_BYTES,
  QUADTREE_UNIFORM_FLOATS,
  QUADTREE_VERTEX_WGSL,
  buildQuadtreeFragmentWgsl,
  packQuadtreeUniforms,
  quadtreeUsesHardwareSampler,
} from '../src/shaders/quadtree-wgsl.js';

function assertBalancedDelimiters(code: string): void {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ')': '(', '}': '{', ']': '[' };
  for (const ch of code) {
    if (ch === '(' || ch === '{' || ch === '[') {
      stack.push(ch);
    } else if (ch === ')' || ch === '}' || ch === ']') {
      const top = stack.pop();
      expect(top).toBe(pairs[ch]);
    }
  }
  expect(stack).toHaveLength(0);
}

describe('Pyramid geometry & 100K/1M gigapixel multi-level tile enumeration', () => {
  it('builds exact dyadic pyramid levels for a 100,000 x 100,000 slide', () => {
    const levels = buildPyramidLevels(100_000, 100_000, 512);
    // ceil(100000 / 512) = 196; 2^8 = 256 -> ceil(100000 / 256) = 391 <= 512 -> 1x1 root at level 8.
    expect(levels).toHaveLength(9);
    expect(levels[0]).toEqual({
      level: 0,
      width: 100_000,
      height: 100_000,
      downsample: 1,
      tileSize: 512,
      tilesX: 196,
      tilesY: 196,
    });
    expect(levels[1]).toMatchObject({ level: 1, width: 50_000, height: 50_000, downsample: 2, tilesX: 98, tilesY: 98 });
    expect(levels[4]).toMatchObject({ level: 4, width: 6_250, height: 6_250, downsample: 16, tilesX: 13, tilesY: 13 });
    expect(levels[8]).toMatchObject({ level: 8, width: 391, height: 391, downsample: 256, tilesX: 1, tilesY: 1 });
  });

  it('supports arbitrary gigapixel 1,000,000 x 1,000,000 slides and up to 40 channels across u8/u16/f32', () => {
    const levels = buildPyramidLevels(1_000_000, 1_000_000, 512);
    expect(levels[0]).toMatchObject({ level: 0, width: 1_000_000, height: 1_000_000, tilesX: 1954, tilesY: 1954 });
    const root = levels[levels.length - 1]!;
    expect(root.tilesX).toBe(1);
    expect(root.tilesY).toBe(1);
    expect(root.level).toBe(11);

    expect(bytesPerSample('u8')).toBe(1);
    expect(bytesPerSample('u16')).toBe(2);
    expect(bytesPerSample('f32')).toBe(4);
    expect(MAX_PYRAMID_CHANNELS).toBe(40);

    const atlas40 = new QuadtreeTileAtlas({
      width: 1_000_000,
      height: 1_000_000,
      channels: 40,
      format: 'u16',
      tileSize: 512,
    });
    expect(atlas40.allocator.maxVramBytes).toBe(DEFAULT_MAX_VRAM_BYTES);
    expect(atlas40.allocator.capacity).toBe(1024); // 512 MiB / (512*512*2 B) = 1024 slots

    // Enumerate visible tiles across all 40 channels in a tight native viewport.
    const camera: PyramidCamera = {
      panX: -500_000,
      panY: -500_000,
      zoom: 1,
      viewportWidth: 512,
      viewportHeight: 512,
    };
    const allChannels = Array.from({ length: 40 }, (_, i) => i);
    const plan = atlas40.planViewport(camera, 0, { channels: allChannels });
    expect(plan.level.level).toBe(0);
    // 500_000 / 512 = 976.5625 -> spans tx 976..977, ty 976..977 -> 2x2 spatial tiles x 40 channels = 160
    expect(plan.viewportBounds.width).toBe(2);
    expect(plan.viewportBounds.height).toBe(2);
    expect(plan.tiles).toHaveLength(160);
    expect(plan.tiles.some((t) => t.channel === 39)).toBe(true);
  });

  it('enumerates visible tiles accurately across zoom levels on a 100K x 100K slide', () => {
    const levels = buildPyramidLevels(100_000, 100_000, 512);

    // Level 0 (zoom = 1.0): viewport [1024..2560, 2048..3072] -> tx in [2..4], ty in [4..5]
    const camL0: PyramidCamera = {
      panX: -1024,
      panY: -2048,
      zoom: 1.0,
      viewportWidth: 1536,
      viewportHeight: 1024,
    };
    const planL0 = computeVisibleTiles(camL0, levels, 512, 1);
    expect(planL0.level.level).toBe(0);
    expect(planL0.viewportBounds).toEqual({ minTx: 2, maxTx: 4, minTy: 4, maxTy: 5, width: 3, height: 2 });
    expect(planL0.bounds).toEqual({ minTx: 1, maxTx: 5, minTy: 3, maxTy: 6, width: 5, height: 4 });
    expect(planL0.tiles).toHaveLength(20);
    expect(planL0.tiles.filter((t) => t.inViewport)).toHaveLength(6);
    expect(planL0.tiles.filter((t) => !t.inViewport)).toHaveLength(14);

    // Level 2 (zoom = 0.25, downsample = 4): viewport 1024x1024 covers 4096x4096 native px = 1024x1024 level-2 px = 2x2 tiles
    const camL2: PyramidCamera = {
      panX: 0,
      panY: 0,
      zoom: 0.25,
      viewportWidth: 1024,
      viewportHeight: 1024,
    };
    const planL2 = computeVisibleTiles(camL2, levels, 512, 0);
    expect(planL2.level.level).toBe(2);
    expect(planL2.viewportBounds).toEqual({ minTx: 0, maxTx: 1, minTy: 0, maxTy: 1, width: 2, height: 2 });
    expect(planL2.tiles).toHaveLength(4);

    // Far zoom-out (zoom = 0.002): selects coarsest single-tile root overview (level 8)
    const camRoot: PyramidCamera = {
      panX: 100,
      panY: 100,
      zoom: 0.002,
      viewportWidth: 1024,
      viewportHeight: 1024,
    };
    const planRoot = computeVisibleTiles(camRoot, levels, 512, 1);
    expect(planRoot.level.level).toBe(8);
    expect(planRoot.tiles).toHaveLength(1);
    expect(planRoot.tiles[0]).toMatchObject({ level: 8, tx: 0, ty: 0, inViewport: true });

    // Non-power-of-two zoom = 0.6 stays on level 0 to avoid blurry upscaling
    expect(selectPyramidLevel(0.6, levels).level).toBe(0);
    expect(selectPyramidLevel(0.5, levels).level).toBe(1);
  });

  it('handles off-slide viewports cleanly without throwing or emitting out-of-range tiles', () => {
    const levels = buildPyramidLevels(10_000, 10_000, 512);
    const offSlideCam: PyramidCamera = {
      panX: -50_000,
      panY: -50_000,
      zoom: 1,
      viewportWidth: 512,
      viewportHeight: 512,
    };
    const plan = computeVisibleTiles(offSlideCam, levels, 512, 1);
    expect(plan.viewportBounds.width).toBe(0);
    expect(plan.bounds.width).toBe(0);
    expect(plan.tiles).toHaveLength(0);
  });
});

describe('Center-outward priority ordering', () => {
  it('orders in-viewport tiles center-outward before overscan halo tiles deterministically', () => {
    const levels = buildPyramidLevels(100_000, 100_000, 512);
    // Center viewport precisely on tile (tx = 50, ty = 60) -> center pixel = (50.5*512, 60.5*512) = (25856, 30976)
    const vpW = 2560; // 5 tiles wide -> tx 48..52
    const vpH = 2560; // 5 tiles tall -> ty 58..62
    const camera: PyramidCamera = {
      panX: vpW / 2 - 50.5 * 512,
      panY: vpH / 2 - 60.5 * 512,
      zoom: 1,
      viewportWidth: vpW,
      viewportHeight: vpH,
    };

    const plan = computeVisibleTiles(camera, levels, 512, 1);
    expect(plan.viewportBounds).toEqual({ minTx: 48, maxTx: 52, minTy: 58, maxTy: 62, width: 5, height: 5 });
    expect(plan.bounds).toEqual({ minTx: 47, maxTx: 53, minTy: 57, maxTy: 63, width: 7, height: 7 });
    expect(plan.tiles).toHaveLength(49);

    // Tile 0 must be the exact center tile (50, 60) with distanceSq == 0.
    expect(plan.tiles[0]).toMatchObject({ tx: 50, ty: 60, inViewport: true });
    expect(plan.tiles[0]!.distanceSq).toBeCloseTo(0, 9);

    // Next 4 tiles must be the 4-connected cardinal neighbors at distanceSq == 1.
    const ring1 = plan.tiles.slice(1, 5);
    for (const t of ring1) {
      expect(t.inViewport).toBe(true);
      expect(t.distanceSq).toBeCloseTo(1, 9);
    }
    // Deterministic tie-breaking: (ty, tx) -> (50, 59), (49, 60), (51, 60), (50, 61)
    expect(ring1.map((t) => [t.tx, t.ty])).toEqual([
      [50, 59],
      [49, 60],
      [51, 60],
      [50, 61],
    ]);

    // All 25 viewport tiles must precede all 24 overscan halo tiles.
    const inView = plan.tiles.slice(0, 25);
    const halo = plan.tiles.slice(25);
    expect(inView.every((t) => t.inViewport)).toBe(true);
    expect(halo.every((t) => !t.inViewport)).toBe(true);

    // Within each partition, distanceSq is monotonically non-decreasing and priority is monotonically non-increasing.
    for (let i = 1; i < inView.length; i++) {
      expect(inView[i]!.distanceSq).toBeGreaterThanOrEqual(inView[i - 1]!.distanceSq - 1e-9);
      expect(inView[i]!.priority).toBeLessThanOrEqual(inView[i - 1]!.priority + 1e-9);
    }
    for (let i = 1; i < halo.length; i++) {
      expect(halo[i]!.distanceSq).toBeGreaterThanOrEqual(halo[i - 1]!.distanceSq - 1e-9);
      expect(halo[i]!.priority).toBeLessThanOrEqual(halo[i - 1]!.priority + 1e-9);
    }
  });
});

describe('LruAtlasAllocator under tight VRAM budget', () => {
  it('enforces strict VRAM ceiling, evicts exact LRU tile, and respects pinned root slots', () => {
    // 512 x 512 x u16 = 524,288 bytes (0.5 MiB) per slot.
    // Tight 2.2 MiB budget -> floor(2.2 MiB / 0.5 MiB) = 4 slots max.
    const maxVramBytes = Math.floor(2.2 * 1024 * 1024);
    const alloc = new LruAtlasAllocator({ tileSize: 512, format: 'u16', maxVramBytes });
    expect(alloc.bytesPerSlot).toBe(524_288);
    expect(alloc.capacity).toBe(4);

    const kRoot = tileKey({ level: 8, tx: 0, ty: 0 });
    const k1 = tileKey({ level: 0, tx: 1, ty: 0 });
    const k2 = tileKey({ level: 0, tx: 2, ty: 0 });
    const k3 = tileKey({ level: 0, tx: 3, ty: 0 });
    const k4 = tileKey({ level: 0, tx: 4, ty: 0 });
    const k5 = tileKey({ level: 0, tx: 5, ty: 0 });

    // Fill 4 slots; pin root tile in slot 0.
    expect(alloc.allocate(kRoot, true)).toEqual({ slot: 0, reused: false, evicted: null });
    expect(alloc.allocate(k1)).toEqual({ slot: 1, reused: false, evicted: null });
    expect(alloc.allocate(k2)).toEqual({ slot: 2, reused: false, evicted: null });
    expect(alloc.allocate(k3)).toEqual({ slot: 3, reused: false, evicted: null });
    expect(alloc.stats().usedVramBytes).toBe(4 * 524_288);
    expect(alloc.stats().usedVramBytes).toBeLessThanOrEqual(maxVramBytes);

    // Touch k1 so recency order (LRU -> MRU) becomes: kRoot(pinned), k2, k3, k1.
    expect(alloc.touch(k1)).toBe(1);

    // Allocate k4 -> must skip pinned kRoot and evict k2 (slot 2)!
    const r4 = alloc.allocate(k4);
    expect(r4.slot).toBe(2);
    expect(r4.reused).toBe(false);
    expect(r4.evicted).toEqual({ key: k2, coord: parseTileKey(k2), slot: 2 });
    expect(alloc.has(kRoot)).toBe(true);
    expect(alloc.has(k2)).toBe(false);
    expect(alloc.has(k4)).toBe(true);

    // Allocate k5 -> must evict k3 (slot 3).
    const r5 = alloc.allocate(k5);
    expect(r5.slot).toBe(3);
    expect(r5.evicted?.key).toBe(k3);

    // Re-allocating resident k1 is an O(1) hit without eviction.
    const rHit = alloc.allocate(k1);
    expect(rHit).toEqual({ slot: 1, reused: true, evicted: null });

    const stats = alloc.stats();
    expect(stats.usedSlots).toBe(4);
    expect(stats.pinnedSlots).toBe(1);
    expect(stats.hits).toBe(1);
    expect(stats.misses).toBe(6);
    expect(stats.evictions).toBe(2);
    expect(stats.usedVramBytes).toBeLessThanOrEqual(stats.maxVramBytes);
  });

  it('rejects budgets too small for 1 slot and throws when all slots are pinned', () => {
    // 512x512 f32 = 1 MiB per slot
    expect(() => new LruAtlasAllocator({ tileSize: 512, format: 'f32', maxVramBytes: 512 * 1024 })).toThrow(RangeError);

    const tiny = new LruAtlasAllocator({ tileSize: 512, format: 'f32', maxVramBytes: 2 * 1024 * 1024 });
    expect(tiny.capacity).toBe(2);
    tiny.allocate(tileKey({ level: 5, tx: 0, ty: 0 }), true);
    tiny.allocate(tileKey({ level: 4, tx: 0, ty: 0 }), true);
    expect(() => tiny.allocate(tileKey({ level: 0, tx: 0, ty: 0 }))).toThrow(RangeError);

    // Unpinning restores evictability.
    expect(tiny.unpin(tileKey({ level: 4, tx: 0, ty: 0 }))).toBe(true);
    const res = tiny.allocate(tileKey({ level: 0, tx: 0, ty: 0 }));
    expect(res.evicted?.key).toBe(tileKey({ level: 4, tx: 0, ty: 0 }));
  });
});

describe('Coarse-to-fine fallback chain across 6 levels', () => {
  it('resolves continuously across levels 5 -> 4 -> 3 -> 2 -> 1 -> 0 with exact world-coordinate UV equivalence', () => {
    // 100K x 100K slide has 9 levels (0..8). Pick a level-0 tile (tx=45, ty=77) and walk 6 levels (5 down to 0).
    const levels = buildPyramidLevels(100_000, 100_000, 512);
    const resident = new Map<TileKey, number>();

    const target = { level: 0, tx: 45, ty: 77, channel: 2 };

    // Initially empty -> returns null.
    expect(resolveTileWithFallback(target, levels, resident)).toBeNull();

    // Expected ancestor chain across 6 levels:
    // L5: floor(45/32)=1, floor(77/32)=2
    // L4: floor(45/16)=2, floor(77/16)=4
    // L3: floor(45/8)=5,  floor(77/8)=9
    // L2: floor(45/4)=11, floor(77/4)=19
    // L1: floor(45/2)=22, floor(77/2)=38
    // L0: (45, 77)
    const chain = [
      { level: 5, tx: 1, ty: 2, slot: 10 },
      { level: 4, tx: 2, ty: 4, slot: 11 },
      { level: 3, tx: 5, ty: 9, slot: 12 },
      { level: 2, tx: 11, ty: 19, slot: 13 },
      { level: 1, tx: 22, ty: 38, slot: 14 },
      { level: 0, tx: 45, ty: 77, slot: 15 },
    ];

    // Pick an arbitrary fractional sample inside level-0 tile (45, 77): localUv = (0.37, 0.81).
    const sampleLocalU = 0.37;
    const sampleLocalV = 0.81;
    const expectedWorldX = (target.tx + sampleLocalU) * 512;
    const expectedWorldY = (target.ty + sampleLocalV) * 512;

    for (const step of chain) {
      resident.set(tileKey({ level: step.level, tx: step.tx, ty: step.ty, channel: target.channel }), step.slot);

      const resolved = resolveTileWithFallback(target, levels, resident);
      expect(resolved).not.toBeNull();
      expect(resolved!.slot).toBe(step.slot);
      expect(resolved!.resolved).toEqual({ level: step.level, tx: step.tx, ty: step.ty, channel: target.channel });
      expect(resolved!.levelDelta).toBe(step.level);
      expect(resolved!.scaleFactor).toBe(1 << step.level);
      expect(resolved!.isExact).toBe(step.level === 0);
      expect(resolved!.uvScale).toBeCloseTo(1 / (1 << step.level), 12);

      // Verify exact world-space coordinate equivalence from fallback UV!
      const atlasU = resolved!.uvOffsetX + sampleLocalU * resolved!.uvScale;
      const atlasV = resolved!.uvOffsetY + sampleLocalV * resolved!.uvScale;
      expect(atlasU).toBeGreaterThanOrEqual(0);
      expect(atlasU).toBeLessThanOrEqual(1);
      expect(atlasV).toBeGreaterThanOrEqual(0);
      expect(atlasV).toBeLessThanOrEqual(1);

      const downsample = 1 << step.level;
      const reconstructedWorldX = (resolved!.resolved.tx + atlasU) * 512 * downsample;
      const reconstructedWorldY = (resolved!.resolved.ty + atlasV) * 512 * downsample;
      expect(reconstructedWorldX).toBeCloseTo(expectedWorldX, 6);
      expect(reconstructedWorldY).toBeCloseTo(expectedWorldY, 6);
    }
  });
});

describe('Page-table indirection texture encoding & decoding accuracy', () => {
  it('encodes exact hits, multi-level fallbacks, and missing tiles accurately in RGBA16U and RGBA32U', () => {
    const levels = buildPyramidLevels(100_000, 100_000, 512);
    const atlas = new QuadtreeTileAtlas({
      width: 100_000,
      height: 100_000,
      tileSize: 512,
      format: 'u16',
      maxVramBytes: 16 * 1024 * 1024,
    });

    // Viewport showing level-0 tiles tx in [4..7], ty in [8..9] (4x2 tiles, overscan=0)
    const cam: PyramidCamera = {
      panX: -4 * 512,
      panY: -8 * 512,
      zoom: 1,
      viewportWidth: 4 * 512,
      viewportHeight: 2 * 512,
    };
    const plan = atlas.planViewport(cam, 0);
    expect(plan.bounds).toEqual({ minTx: 4, maxTx: 7, minTy: 8, maxTy: 9, width: 4, height: 2 });

    // Populate mixed residency:
    // - Exact level-0 tile (4, 8) -> slot 0
    // - Level-1 parent (2, 4) covering (4..5, 8..9) -> slot 1 (serves (5,8), (4,9), (5,9) as 2x fallback)
    // - Level-2 grandparent (1, 2) covering (4..7, 8..11) -> slot 2 (serves (6,8), (7,8), (6,9), (7,9) as 4x fallback)
    const sExact = atlas.insertTile({ level: 0, tx: 4, ty: 8 }).slot;
    const sL1 = atlas.insertTile({ level: 1, tx: 2, ty: 4 }).slot;
    const sL2 = atlas.insertTile({ level: 2, tx: 1, ty: 2 }).slot;

    const pt16 = atlas.buildPageTable(plan, 'rgba16uint', 0);
    const pt32 = atlas.buildPageTable(plan, 'rgba32uint', 0);

    expect(pt16.data).toBeInstanceOf(Uint16Array);
    expect(pt32.data).toBeInstanceOf(Uint32Array);
    expect(pt16.data.length).toBe(4 * 2 * 4);
    expect(pt16.exactCount).toBe(1);
    expect(pt16.fallbackCount).toBe(7);
    expect(pt16.missingCount).toBe(0);
    expect(Array.from(pt16.data)).toEqual(Array.from(pt32.data));

    // Local (0, 0) -> tile (4, 8): exact hit
    expect(decodePageTableEntry(pt16, 0, 0)).toEqual({
      resident: true,
      slot: sExact,
      scaleFactor: 1,
      levelDelta: 0,
      subTileX: 0,
      subTileY: 0,
      uvOffsetX: 0,
      uvOffsetY: 0,
      uvScale: 1,
    });

    // Local (1, 1) -> tile (5, 9): level-1 fallback in bottom-right quadrant of (2, 4)
    expect(decodePageTableEntry(pt16, 1, 1)).toEqual({
      resident: true,
      slot: sL1,
      scaleFactor: 2,
      levelDelta: 1,
      subTileX: 1,
      subTileY: 1,
      uvOffsetX: 0.5,
      uvOffsetY: 0.5,
      uvScale: 0.5,
    });

    // Local (3, 1) -> tile (7, 9): level-2 fallback at subTile (3, 1) inside grandparent (1, 2)
    expect(decodePageTableEntry(pt16, 3, 1)).toEqual({
      resident: true,
      slot: sL2,
      scaleFactor: 4,
      levelDelta: 2,
      subTileX: 3,
      subTileY: 1,
      uvOffsetX: 0.75,
      uvOffsetY: 0.25,
      uvScale: 0.25,
    });

    // Verify missing tiles encode as (0, 0, 0, 0).
    const emptyPt = buildPageTableTextureData(plan, levels, new Map(), { encoding: 'rgba16uint' });
    expect(emptyPt.missingCount).toBe(8);
    expect(decodePageTableEntry(emptyPt, 0, 0).resident).toBe(false);
    expect(Array.from(emptyPt.data).every((v) => v === 0)).toBe(true);

    // Verify overflow guard for rgba16uint vs rgba32uint on huge slot indices (> 65534).
    const hugeMap = new Map<TileKey, number>([[tileKey({ level: 0, tx: 4, ty: 8 }), 70_000]]);
    expect(() => buildPageTableTextureData(plan, levels, hugeMap, { encoding: 'rgba16uint' })).toThrow(RangeError);
    const hugePt32 = buildPageTableTextureData(plan, levels, hugeMap, { encoding: 'rgba32uint' });
    expect(decodePageTableEntry(hugePt32, 0, 0).slot).toBe(70_000);
  });
});

describe('PyramidTileSource & QuadtreeTileAtlas streaming', () => {
  it('formats bioimg:// and HTTP tile URLs and streams visible tiles with slot upload callbacks', async () => {
    const bioimgSource = new HttpPyramidTileSource({ assetId: 'slide-42', format: 'u16' });
    expect(bioimgSource.buildUrl({ level: 2, tx: 11, ty: 19 }, 512)).toBe(
      'bioimg://localhost/pyramid/slide-42/2/11/19?tile_size=512',
    );
    expect(bioimgSource.buildUrl({ level: 0, tx: 3, ty: 4, channel: 7 }, 512)).toBe(
      'bioimg://localhost/pyramid/slide-42/0/3/4?tile_size=512&channel=7',
    );

    const fetchedUrls: string[] = [];
    const uploadedSlots: number[] = [];

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      fetchedUrls.push(url);
      const pixels = new Uint16Array(64 * 64);
      pixels.fill(1234);
      return new Response(pixels.buffer, { status: 200 });
    }) as unknown as typeof fetch;

    const source = createPyramidTileSource({
      assetId: 'wsi-001',
      baseUrl: 'https://tiles.example.org/pyramid',
      format: 'u16',
      fetchImpl: mockFetch,
    });

    const atlas = new QuadtreeTileAtlas({
      width: 256,
      height: 256,
      tileSize: 64,
      format: 'u16',
      maxVramBytes: 1024 * 1024,
      source,
      onUploadSlot: (slot) => uploadedSlots.push(slot),
    });

    const cam: PyramidCamera = { panX: 0, panY: 0, zoom: 1, viewportWidth: 128, viewportHeight: 128 };
    const plan = atlas.planViewport(cam, 0);
    const report = await atlas.requestVisibleTiles(plan, { includeFallbackAncestors: true });

    expect(report.failed).toBe(0);
    expect(report.completed).toBeGreaterThanOrEqual(4);
    expect(uploadedSlots.length).toBe(report.completed);
    // Root overview tile is pinned automatically.
    expect(atlas.allocator.getRecord(tileKey({ level: 2, tx: 0, ty: 0 }))?.pinned).toBe(true);
    // Exact visible tiles are now resident.
    expect(atlas.resolveTile({ level: 0, tx: 0, ty: 0 })?.isExact).toBe(true);
    expect(fetchedUrls.some((u) => u.startsWith('https://tiles.example.org/pyramid/wsi-001/'))).toBe(true);

    // Second request hits cache without re-fetching.
    const report2 = await atlas.requestVisibleTiles(plan, { includeFallbackAncestors: true });
    expect(report2.started).toBe(0);
    expect(report2.alreadyResident).toBe(report2.requested);

    // Out-of-bounds tile returns null instead of aliasing an edge ancestor.
    expect(atlas.resolveTile({ level: 0, tx: 999, ty: 0 })).toBeNull();

    atlas.dispose();
  });

  it('cancels stale in-flight fetches on pan and pads partial edge tiles cleanly', async () => {
    const abortedUrls: string[] = [];
    let resolveFirstFetch: (() => void) | undefined;

    const slowFetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      return new Promise<Response>((resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          abortedUrls.push(url);
          reject(new DOMException('Aborted', 'AbortError'));
        });
        if (url.includes('/0/0/0')) {
          resolveFirstFetch = () => {
            // Partial 32x16 edge tile padded into 64x64 slot
            const partial = new Uint8Array(32 * 16).fill(200);
            resolve(
              new Response(partial.buffer, {
                status: 200,
                headers: { 'x-tile-width': '32', 'x-tile-height': '16' },
              }),
            );
          };
        } else {
          const full = new Uint8Array(64 * 64).fill(42);
          resolve(new Response(full.buffer, { status: 200 }));
        }
      });
    }) as unknown as typeof fetch;

    const source = createPyramidTileSource({
      assetId: 'edge-slide',
      format: 'u8',
      fetchImpl: slowFetch,
    });

    // Verify partial edge tile decoding + padding to 64x64
    const pPartial = source.fetchTile({ level: 0, tx: 0, ty: 0 }, 64);
    await Promise.resolve();
    resolveFirstFetch?.();
    const payload = await pPartial;
    expect(payload.width).toBe(64);
    expect(payload.height).toBe(64);
    expect(payload.data).toBeInstanceOf(Uint8Array);
    expect(payload.data[0]).toBe(200);
    expect(payload.data[31]).toBe(200);
    expect(payload.data[32]).toBe(0); // padded region zeroed

    // Verify stale request cancellation when viewport shifts
    const neverResolveFetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          abortedUrls.push(url);
          reject(new DOMException('Aborted', 'AbortError'));
        });
      });
    }) as unknown as typeof fetch;

    const atlas = new QuadtreeTileAtlas({
      width: 512,
      height: 512,
      tileSize: 64,
      format: 'u8',
      source: createPyramidTileSource({ assetId: 'cancel-test', format: 'u8', fetchImpl: neverResolveFetch }),
    });

    const planA = atlas.planViewport({ panX: 0, panY: 0, zoom: 1, viewportWidth: 64, viewportHeight: 64 }, 0);
    const pendingA = atlas.requestVisibleTiles(planA, { includeFallbackAncestors: false });
    await Promise.resolve();
    expect(atlas.stats().inFlightCount).toBe(1);

    const cancelled = atlas.cancelStaleRequests(new Set([tileKey({ level: 0, tx: 7, ty: 7 })]));
    expect(cancelled).toBe(1);
    const reportA = await pendingA;
    expect(reportA.failed).toBe(0);
    expect(abortedUrls.some((u) => u.includes('cancel-test/0/0/0'))).toBe(true);
    atlas.dispose();
  });
});

describe('WGSL virtual-pyramid shader syntax & binding invariants', () => {
  it('verifies balanced syntax, entry points, bindings, border clamping, fallback scaling, and LUT windowing', () => {
    const shaders = [
      { name: 'vertex', code: QUADTREE_VERTEX_WGSL, isFragment: false, sampler: false, atlasType: '' },
      { name: 'default-u16', code: QUADTREE_FRAGMENT_WGSL, isFragment: true, sampler: false, atlasType: 'u32' },
      { name: 'float-manual', code: QUADTREE_FRAGMENT_FLOAT_WGSL, isFragment: true, sampler: false, atlasType: 'f32' },
      {
        name: 'float-hw-sampler',
        code: buildQuadtreeFragmentWgsl({ format: 'r32float', filterFloat: true }),
        isFragment: true,
        sampler: true,
        atlasType: 'f32',
      },
      {
        name: 'r16unorm',
        code: buildQuadtreeFragmentWgsl({ format: 'r16unorm', filterFloat: false }),
        isFragment: true,
        sampler: false,
        atlasType: 'f32',
      },
      {
        name: 'r8uint',
        code: buildQuadtreeFragmentWgsl({ format: 'r8uint', filterFloat: false }),
        isFragment: true,
        sampler: false,
        atlasType: 'u32',
      },
    ];

    expect(quadtreeUsesHardwareSampler({ format: 'r16uint', filterFloat: true })).toBe(false);
    expect(quadtreeUsesHardwareSampler({ format: 'r32float', filterFloat: true })).toBe(true);

    for (const s of shaders) {
      assertBalancedDelimiters(s.code);
      if (!s.isFragment) {
        expect(s.code).toContain('@vertex fn vertex(@builtin(vertex_index)');
        continue;
      }
      expect(s.code).toContain('@fragment fn fragment(@builtin(position)');
      expect(s.code).toContain(`@group(0) @binding(${QUADTREE_BINDINGS.params}) var<uniform> params: QuadtreeParams;`);
      expect(s.code).toContain(`@group(0) @binding(${QUADTREE_BINDINGS.pageTable}) var pageTable: texture_2d<u32>;`);
      expect(s.code).toContain(
        `@group(0) @binding(${QUADTREE_BINDINGS.tileAtlas}) var tileAtlas: texture_2d_array<${s.atlasType}>;`,
      );
      expect(s.code).toContain(`@group(0) @binding(${QUADTREE_BINDINGS.palettes}) var palettes: texture_2d<f32>;`);

      if (s.sampler) {
        expect(s.code).toContain(`@group(0) @binding(${QUADTREE_BINDINGS.sampler}) var atlasSampler: sampler;`);
        expect(s.code).toContain('textureSampleLevel(tileAtlas, atlasSampler');
      } else {
        expect(s.code).not.toContain('var atlasSampler: sampler');
      }

      // Verify virtual-pyramid indirection, border clamping, fallback UV scaling, and linear LUT windowing.
      expect(s.code).toContain('textureLoad(pageTable, vec2i(ptCoord), 0)');
      expect(s.code).toContain('let slot = i32(entry.r - 1u);');
      expect(s.code).toContain('let uvScale = 1.0 / scaleFactor;');
      expect(s.code).toContain('let rawAtlasUv = subOrigin + localUv * uvScale;');
      expect(s.code).toContain('clamp(rawAtlasUv, vec2f(inset), vec2f(1.0 - inset))');
      expect(s.code).toContain('applyLutWindow');
      expect(s.code).toContain('0x7f800000u');
    }
  });

  it('packs 96-byte aligned QuadtreeParams uniform buffer with exact f32/u32 binary layout', () => {
    expect(QUADTREE_UNIFORM_FLOATS).toBe(24);
    expect(QUADTREE_UNIFORM_BYTES).toBe(96);

    const buf = packQuadtreeUniforms({
      panX: -1024,
      panY: -2048,
      zoom: 0.5,
      downsample: 2,
      levelWidth: 50_000,
      levelHeight: 50_000,
      tileSize: DEFAULT_TILE_SIZE,
      borderInset: 0.5,
      originTileX: 10,
      originTileY: 20,
      pageTableWidth: 6,
      pageTableHeight: 4,
      displayMin: 100,
      displayMax: 4095,
      gamma: 1.2,
      opacity: 0.85,
      lutRow: 5,
      invert: true,
      bilinear: true,
      blendMode: 1,
      formatKind: 1,
      fallbackColor: [0.02, 0.03, 0.04, 1.0],
    });

    expect(buf.byteLength).toBe(96);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);

    expect(f32[0]).toBe(-1024);
    expect(f32[1]).toBe(-2048);
    expect(f32[2]).toBe(0.5);
    expect(f32[3]).toBe(2);
    expect(f32[4]).toBe(50_000);
    expect(f32[5]).toBe(50_000);
    expect(f32[6]).toBe(512);
    expect(f32[7]).toBe(0.5);

    expect(u32[8]).toBe(10);
    expect(u32[9]).toBe(20);
    expect(u32[10]).toBe(6);
    expect(u32[11]).toBe(4);

    expect(f32[12]).toBe(100);
    expect(f32[13]).toBe(4095);
    expect(f32[14]).toBeCloseTo(1.2, 5);
    expect(f32[15]).toBeCloseTo(0.85, 5);

    expect(u32[16]).toBe(5); // lutRow
    expect(u32[17]).toBe(3); // invert (1) | bilinear (2)
    expect(u32[18]).toBe(1); // blendMode
    expect(u32[19]).toBe(1); // formatKind

    expect(f32[20]).toBeCloseTo(0.02, 5);
    expect(f32[21]).toBeCloseTo(0.03, 5);
    expect(f32[22]).toBeCloseTo(0.04, 5);
    expect(f32[23]).toBe(1.0);
  });
});
