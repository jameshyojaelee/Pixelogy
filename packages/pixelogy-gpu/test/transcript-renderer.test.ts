import { performance } from 'node:perf_hooks';
import { describe, expect, it, vi } from 'vitest';
import {
  GLASBEY_PALETTE,
  OKABE_ITO_PALETTE,
  TRANSCRIPT_DENSITY_OVERLAY_WGSL,
  TRANSCRIPT_SHADER_COMPACT12_WGSL,
  TRANSCRIPT_SHADER_FULL16_WGSL,
  TRANSCRIPT_UNIFORM_BYTES,
  TRANSCRIPT_UNIFORM_FLOATS,
  TRANSCRIPT_WGSL,
  buildGeneColorLut,
  createTranscriptShaderWgsl,
  resolveGenePaletteColor,
} from '../src/shaders/transcript-wgsl.js';
import {
  GpuTranscriptChunkPool,
  SpatialTranscriptIndex,
  TRANSCRIPT_STRIDE_12,
  TRANSCRIPT_STRIDE_16,
  buildGeneDensityGrid,
  createCellSelectionBitmask,
  createGeneBitmask,
  createTranscriptRenderer,
  hasGeneBit,
  hilbertIndexToXY,
  hilbertXYToIndex,
  packGeneCell,
  packTranscriptUniforms,
  packTranscripts,
  selectVisibleTranscriptChunks,
  setGeneBit,
  unpackCellBucket,
  unpackGeneId,
} from '../src/transcript-renderer.js';

/** Fast deterministic PRNG (xorshift32) for reproducible 1M-transcript synthetic benchmarks. */
function makePrng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

function assertBalancedDelimiters(code: string, label: string): void {
  const stack: string[] = [];
  const pairs: Record<string, string> = { '}': '{', ')': '(', ']': '[' };
  for (let i = 0; i < code.length; i += 1) {
    const ch = code[i]!;
    if (ch === '{' || ch === '(' || ch === '[') {
      stack.push(ch);
    } else if (ch === '}' || ch === ')' || ch === ']') {
      expect(stack.pop(), `${label}: unmatched '${ch}' at offset ${i}`).toBe(pairs[ch]);
    }
  }
  expect(stack.length, `${label}: unclosed delimiters remaining`).toBe(0);
}

describe('2D Hilbert Space-Filling Curve Math & Locality', () => {
  it('forms an exact bijection with strict 4-neighbor adjacency across orders 1..6', () => {
    for (const order of [1, 2, 3, 4, 6]) {
      const n = 1 << order;
      const total = n * n;
      const seen = new Uint8Array(total);

      let prevX = -1;
      let prevY = -1;
      for (let d = 0; d < total; d += 1) {
        const { x, y } = hilbertIndexToXY(order, d);
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThan(n);
        expect(y).toBeGreaterThanOrEqual(0);
        expect(y).toBeLessThan(n);

        // Round-trip xy -> d
        expect(hilbertXYToIndex(order, x, y)).toBe(d);

        // Uniqueness (bijection)
        const flat = y * n + x;
        expect(seen[flat]).toBe(0);
        seen[flat] = 1;

        // Strict Hilbert spatial locality: every step moves exactly 1 grid cell
        if (d > 0) {
          const manhattan = Math.abs(x - prevX) + Math.abs(y - prevY);
          expect(manhattan).toBe(1);
        }
        prevX = x;
        prevY = y;
      }
    }
  });

  it('supports high-resolution order 16 (65536x65536) without 32-bit signed overflow', () => {
    const order = 16;
    const maxCoord = (1 << order) - 1;
    const testPoints: Array<[number, number]> = [
      [0, 0],
      [maxCoord, 0],
      [0, maxCoord],
      [maxCoord, maxCoord],
      [32767, 32768],
      [12345, 54321],
    ];
    for (const [x, y] of testPoints) {
      const d = hilbertXYToIndex(order, x, y);
      expect(d).toBeGreaterThanOrEqual(0);
      expect(d).toBeLessThan(4294967296);
      expect(hilbertIndexToXY(order, d)).toEqual({ x, y });
    }
    expect(() => hilbertXYToIndex(0, 0, 0)).toThrow(RangeError);
    expect(() => hilbertXYToIndex(17, 0, 0)).toThrow(RangeError);
    expect(() => hilbertXYToIndex(4, -1, 0)).toThrow(RangeError);
    expect(() => hilbertIndexToXY(4, 256)).toThrow(RangeError);
  });
});

describe('Compact 12-Byte & Full 16-Byte GPU Transcript Binary Layout', () => {
  it('packs and unpacks 16-bit gene IDs and cell buckets losslessly in 12 bytes', () => {
    expect(TRANSCRIPT_STRIDE_12).toBe(12);
    expect(TRANSCRIPT_STRIDE_16).toBe(16);

    const cases: Array<[number, number]> = [
      [0, 0],
      [1, 42],
      [32767, 32768],
      [65535, 65535],
      [512, 19001],
    ];
    for (const [gene, cell] of cases) {
      const packed = packGeneCell(gene, cell);
      expect(unpackGeneId(packed)).toBe(gene);
      expect(unpackCellBucket(packed)).toBe(cell);
    }

    const buf12 = packTranscripts(
      {
        x: new Float32Array([12.5, 99.25]),
        y: new Float32Array([44.75, 108.5]),
        geneIds: new Uint16Array([7, 4095]),
        cellIds: new Uint16Array([120, 65000]),
      },
      'compact12',
    );
    expect(buf12.byteLength).toBe(24);
    const f32 = new Float32Array(buf12);
    const u32 = new Uint32Array(buf12);
    expect(f32[0]).toBe(12.5);
    expect(f32[1]).toBe(44.75);
    expect(unpackGeneId(u32[2]!)).toBe(7);
    expect(unpackCellBucket(u32[2]!)).toBe(120);
    expect(f32[3]).toBe(99.25);
    expect(f32[4]).toBe(108.5);
    expect(unpackGeneId(u32[5]!)).toBe(4095);
    expect(unpackCellBucket(u32[5]!)).toBe(65000);
  });

  it('preserves full 32-bit cell IDs (>65,535) in full16 layout inside SpatialTranscriptIndex', () => {
    const idx = SpatialTranscriptIndex.build(
      {
        x: new Float32Array([10, 20, 30, 40]),
        y: new Float32Array([5, 15, 25, 35]),
        geneIds: new Uint32Array([0, 3, 500, 1200]),
        cellIds: new Uint32Array([0, 70_000, 1_500_000, 4_000_000]),
      },
      { layout: 'full16', hilbertOrder: 2 },
    );
    expect(idx.strideBytes).toBe(16);
    expect(idx.packedBuffer.byteLength).toBe(64);
    expect(idx.maxCellId).toBe(4_000_000);

    const recovered = new Map<number, number>();
    for (let i = 0; i < idx.count; i += 1) {
      const rec = idx.readTranscript(i);
      recovered.set(rec.geneId, rec.cellId);
    }
    expect(recovered.get(0)).toBe(0);
    expect(recovered.get(3)).toBe(70_000);
    expect(recovered.get(500)).toBe(1_500_000);
    expect(recovered.get(1200)).toBe(4_000_000);
  });
});

describe('1,000,000-Transcript Hilbert Indexing, Sub-ms Culling & LOD Budget Enforcement', () => {
  // Build one shared 1,000,000-transcript synthetic spatial tissue (100k x 100k um WSI, 256 genes):
  // - Genes 0..99: ubiquitous tissue background
  // - Genes 100..149: Tumor-exclusive niche confined strictly to top-left quadrant [0..45000, 0..45000]
  // - Genes 150..199: Immune-exclusive niche confined strictly to bottom-right quadrant [55000..100000, 55000..100000]
  const N = 1_000_000;
  const WSI_SIZE = 100_000;
  const GENE_COUNT = 200;

  const x = new Float32Array(N);
  const y = new Float32Array(N);
  const geneIds = new Uint16Array(N);
  const cellIds = new Uint16Array(N);
  const rand = makePrng(20260603);

  for (let i = 0; i < N; i += 1) {
    let px: number;
    let py: number;
    let g: number;
    if (i < 600_000) {
      // Ubiquitous genes across full slide
      px = rand() * WSI_SIZE;
      py = rand() * WSI_SIZE;
      g = (rand() * 100) | 0;
    } else if (i < 800_000) {
      // Tumor markers strictly in [0, 45000] x [0, 45000]
      px = rand() * 45_000;
      py = rand() * 45_000;
      g = 100 + ((rand() * 50) | 0);
    } else {
      // Immune markers strictly in [55000, 100000] x [55000, 100000]
      px = 55_000 + rand() * 45_000;
      py = 55_000 + rand() * 45_000;
      g = 150 + ((rand() * 50) | 0);
    }
    x[i] = px;
    y[i] = py;
    geneIds[i] = g;
    cellIds[i] = 1 + ((i * 2654435761) >>> 17) % 50_000;
  }

  const buildStart = performance.now();
  const index = SpatialTranscriptIndex.build(
    { x, y, geneIds, cellIds },
    { layout: 'compact12', geneCount: GENE_COUNT },
  );
  const buildMs = performance.now() - buildStart;

  it('indexes 1,000,000 transcripts into Hilbert-ordered 12-byte chunks with tight AABBs and gene bitmasks', () => {
    expect(index.count).toBe(N);
    expect(index.packedBuffer.byteLength).toBe(N * 12);
    expect(index.chunks.length).toBeGreaterThan(64);
    expect(index.chunks.length).toBeLessThanOrEqual(4096);
    expect(buildMs).toBeLessThan(15_000);

    // Chunks must be strictly ordered along the 2D Hilbert curve and partition [0, N) contiguously
    let expectedOffset = 0;
    let prevHilbert = -1;
    for (const chunk of index.chunks) {
      expect(chunk.hilbertIndex).toBeGreaterThan(prevHilbert);
      expect(chunk.firstIndex).toBe(expectedOffset);
      expect(chunk.byteOffset).toBe(expectedOffset * 12);
      expect(chunk.byteLength).toBe(chunk.count * 12);
      expect(chunk.minX).toBeLessThanOrEqual(chunk.maxX);
      expect(chunk.minY).toBeLessThanOrEqual(chunk.maxY);
      expect(chunk.lodCounts[chunk.lodCounts.length - 1]).toBe(chunk.count);
      // Monotonic LOD prefix counts
      for (let l = 1; l < chunk.lodCounts.length; l += 1) {
        expect(chunk.lodCounts[l]!).toBeGreaterThanOrEqual(chunk.lodCounts[l - 1]!);
      }
      prevHilbert = chunk.hilbertIndex;
      expectedOffset += chunk.count;
    }
    expect(expectedOffset).toBe(N);

    // Spot-check transcripts inside a chunk lie strictly inside chunk AABB and have bit set in geneBitmask
    const sampleChunk = index.chunks[Math.floor(index.chunks.length / 2)]!;
    for (let k = 0; k < Math.min(200, sampleChunk.count); k += 1) {
      const rec = index.readTranscript(sampleChunk.firstIndex + k);
      expect(rec.x).toBeGreaterThanOrEqual(sampleChunk.minX);
      expect(rec.x).toBeLessThanOrEqual(sampleChunk.maxX);
      expect(rec.y).toBeGreaterThanOrEqual(sampleChunk.minY);
      expect(rec.y).toBeLessThanOrEqual(sampleChunk.maxY);
      expect(hasGeneBit(sampleChunk.geneBitmask, rec.geneId)).toBe(true);
    }
  });

  it('performs sub-millisecond viewport + gene-bitmask culling with accurate pruning and DrawIndirect output', () => {
    // Query a 10,000 x 10,000 um ROI inside bottom-right immune zone [65000..75000, 65000..75000]
    const zoom = 0.1; // 1000 px / 10000 um
    const immuneRoiCamera = {
      panX: -65_000 * zoom,
      panY: -65_000 * zoom,
      zoom,
    };

    // 1) All-gene frustum culling must discard >90% of WSI chunks
    const roiAll = selectVisibleTranscriptChunks(index, {
      camera: immuneRoiCamera,
      viewportWidth: 1000,
      viewportHeight: 1000,
    });
    expect(roiAll.visibleChunkCount).toBeGreaterThan(0);
    expect(roiAll.culledByFrustum).toBeGreaterThan(index.chunks.length * 0.9);
    expect(roiAll.culledByGeneMask).toBe(0);

    // DrawIndirect data must match draws exactly ([6, instanceCount, 0, firstInstance])
    expect(roiAll.drawIndirectData.length).toBe(roiAll.draws.length * 4);
    for (let i = 0; i < roiAll.draws.length; i += 1) {
      const d = roiAll.draws[i]!;
      expect(roiAll.drawIndirectData[i * 4]).toBe(6);
      expect(roiAll.drawIndirectData[i * 4 + 1]).toBe(d.instanceCount);
      expect(roiAll.drawIndirectData[i * 4 + 2]).toBe(0);
      expect(roiAll.drawIndirectData[i * 4 + 3]).toBe(d.firstInstance);
    }

    // 2) Querying tumor-exclusive gene (geneId=120) inside immune ROI must cull 100% of frustum chunks by gene bitmask!
    const tumorMask = createGeneBitmask(GENE_COUNT, [120]);
    const tumorInImmuneRoi = selectVisibleTranscriptChunks(index, {
      camera: immuneRoiCamera,
      viewportWidth: 1000,
      viewportHeight: 1000,
      activeGeneMask: tumorMask,
    });
    expect(tumorInImmuneRoi.visibleChunkCount).toBe(0);
    expect(tumorInImmuneRoi.totalDrawnInstances).toBe(0);
    expect(tumorInImmuneRoi.culledByGeneMask).toBe(roiAll.visibleChunkCount);

    // 3) Querying immune-exclusive gene (geneId=175) inside immune ROI retains chunks
    const immuneMask = createGeneBitmask(GENE_COUNT, [175]);
    const immuneInImmuneRoi = selectVisibleTranscriptChunks(index, {
      camera: immuneRoiCamera,
      viewportWidth: 1000,
      viewportHeight: 1000,
      activeGeneMask: immuneMask,
    });
    expect(immuneInImmuneRoi.visibleChunkCount).toBeGreaterThan(0);

    // 4) Sub-millisecond query latency check (warm median across 50 iterations)
    // Warm up JIT
    for (let w = 0; w < 10; w += 1) {
      selectVisibleTranscriptChunks(index, {
        camera: immuneRoiCamera,
        viewportWidth: 1000,
        viewportHeight: 1000,
        activeGeneMask: immuneMask,
        maxPointsPerFrame: 250_000,
      });
    }
    const timings: number[] = [];
    for (let iter = 0; iter < 50; iter += 1) {
      const t0 = performance.now();
      selectVisibleTranscriptChunks(index, {
        camera: immuneRoiCamera,
        viewportWidth: 1000,
        viewportHeight: 1000,
        activeGeneMask: immuneMask,
        maxPointsPerFrame: 250_000,
      });
      timings.push(performance.now() - t0);
    }
    timings.sort((a, b) => a - b);
    const medianMs = timings[Math.floor(timings.length / 2)]!;
    expect(medianMs).toBeLessThan(1.0);
  });

  it('enforces hard maxPointsPerFrame LOD budgets at WSI zoom-out and reveals 100% on cellular zoom-in', () => {
    // Full WSI overview (100,000 um fitted into 800x800 px -> zoom = 0.008)
    const overviewCam = { panX: 0, panY: 0, zoom: 0.008 };

    // Natural screen-space LOD prevents 1M overdraw into 800x800 viewport
    const naturalLod = selectVisibleTranscriptChunks(index, {
      camera: overviewCam,
      viewportWidth: 800,
      viewportHeight: 800,
      targetPixelsPerTranscript: 2.0,
    });
    expect(naturalLod.totalVisibleTranscripts).toBe(N);
    expect(naturalLod.totalDrawnInstances).toBeLessThan(N * 0.35);
    expect(naturalLod.effectiveLodFraction).toBeLessThan(0.35);

    // Strict maxPointsPerFrame caps across multiple budgets
    for (const budget of [500, 10_000, 75_000, 250_000]) {
      const res = selectVisibleTranscriptChunks(index, {
        camera: overviewCam,
        viewportWidth: 800,
        viewportHeight: 800,
        maxPointsPerFrame: budget,
      });
      expect(res.totalDrawnInstances).toBeLessThanOrEqual(budget);
      expect(res.totalDrawnInstances).toBeGreaterThan(0);
      let sum = 0;
      for (const d of res.draws) {
        expect(d.instanceCount).toBeLessThanOrEqual(d.chunkCount);
        sum += d.instanceCount;
      }
      expect(sum).toBe(res.totalDrawnInstances);
    }

    // Zoomed-in cellular view (250 um ROI filling 1000x1000 px -> zoom = 4.0) reveals 100% of visible transcripts
    const cellZoom = 4.0;
    const cellView = selectVisibleTranscriptChunks(index, {
      camera: { panX: -20_000 * cellZoom, panY: -20_000 * cellZoom, zoom: cellZoom },
      viewportWidth: 1000,
      viewportHeight: 1000,
      maxPointsPerFrame: 2_000_000,
    });
    expect(cellView.visibleChunkCount).toBeGreaterThan(0);
    expect(cellView.effectiveLodFraction).toBe(1.0);
    expect(cellView.totalDrawnInstances).toBe(cellView.totalVisibleTranscripts);
    for (const d of cellView.draws) {
      expect(d.instanceCount).toBe(d.chunkCount);
    }
  });

  it('stratifies LOD prefixes across genes even when input transcripts are strictly sorted by geneId', () => {
    const count = 20_000;
    const sx = new Float32Array(count);
    const sy = new Float32Array(count);
    const sg = new Uint16Array(count);
    const rng = makePrng(777);
    // Input strictly sorted by geneId (0..19, 1000 transcripts each)
    for (let i = 0; i < count; i += 1) {
      sx[i] = rng() * 1000;
      sy[i] = rng() * 1000;
      sg[i] = Math.floor(i / 1000);
    }
    const sortedIdx = SpatialTranscriptIndex.build(
      { x: sx, y: sy, geneIds: sg },
      { hilbertOrder: 2 },
    );

    // Inspect only the coarsest 1/16 prefix of chunk 0: must still represent nearly all 20 genes
    const chunk0 = sortedIdx.chunks[0]!;
    const prefixCount = chunk0.lodCounts[1]!;
    const genesInPrefix = new Set<number>();
    for (let k = 0; k < prefixCount; k += 1) {
      genesInPrefix.add(sortedIdx.readTranscript(chunk0.firstIndex + k).geneId);
    }
    expect(genesInPrefix.size).toBeGreaterThanOrEqual(15);
  });

  it('enforces bounded VRAM maxGpuBytes and deterministic LRU eviction in GpuTranscriptChunkPool', () => {
    // Tight 240 KB VRAM cap on 12 MB dataset -> must strictly cap totalGpuBytes <= 240 KB
    const vramCap = 240 * 1024;
    const bounded = selectVisibleTranscriptChunks(index, {
      camera: { panX: 0, panY: 0, zoom: 0.01 },
      viewportWidth: 1000,
      viewportHeight: 1000,
      maxGpuBytes: vramCap,
    });
    expect(bounded.totalGpuBytes).toBeLessThanOrEqual(vramCap);
    expect(bounded.visibleChunkCount).toBeGreaterThan(0);
    expect(bounded.culledByVramBudget).toBeGreaterThan(0);

    // Direct LRU eviction + compaction test on GpuTranscriptChunkPool
    const pool = new GpuTranscriptChunkPool(360, TRANSCRIPT_STRIDE_12); // fits 30 records = 3 chunks of 10
    pool.beginFrame();
    const e0 = pool.ensureResident(0, 120);
    const e1 = pool.ensureResident(1, 120);
    const e2 = pool.ensureResident(2, 120);
    expect(e0?.byteOffsetInPool).toBe(0);
    expect(e1?.byteOffsetInPool).toBe(120);
    expect(e2?.byteOffsetInPool).toBe(240);
    expect(pool.residentBytes).toBe(360);
    expect(pool.uploads).toBe(3);

    // Touch chunks 1 and 2 in frame 2; chunk 0 becomes LRU and must be evicted for chunk 3
    pool.beginFrame();
    pool.ensureResident(1, 120);
    pool.ensureResident(2, 120);
    const e3 = pool.ensureResident(3, 120);
    expect(e3).not.toBeNull();
    expect(pool.residentBytes).toBe(360);
    expect(pool.evictions).toBe(1);
    expect(pool.get(0)).toBeUndefined();
    expect(pool.get(3)?.chunkId).toBe(3);
  });
});

describe('Co-Expression Density Heatmap Aggregator (buildGeneDensityGrid)', () => {
  it('computes exact spatial bin counts, co-expression peaks, Pearson r, and dual-gene RGBA colormaps', () => {
    // 4x1 grid over x in [0, 400), y in [0, 100):
    // - Bin 0 [0..100):   Gene A = 10, Gene B = 0   (A-only -> cyan)
    // - Bin 1 [100..200): Gene A = 20, Gene B = 20  (Strong co-expression -> gold/bright)
    // - Bin 2 [200..300): Gene A = 0,  Gene B = 15  (B-only -> magenta)
    // - Bin 3 [300..400): Gene A = 0,  Gene B = 0   (Empty -> transparent)
    const xs: number[] = [];
    const ys: number[] = [];
    const gs: number[] = [];

    const pushPts = (xCenter: number, geneId: number, n: number) => {
      for (let i = 0; i < n; i += 1) {
        xs.push(xCenter + (i % 5));
        ys.push(50);
        gs.push(geneId);
      }
    };
    pushPts(50, 1, 10); // Bin 0, Gene A
    pushPts(150, 1, 20); // Bin 1, Gene A
    pushPts(150, 2, 20); // Bin 1, Gene B
    pushPts(250, 2, 15); // Bin 2, Gene B
    pushPts(50, 99, 50); // Unrelated distractor gene 99 (must be ignored!)

    const idx = SpatialTranscriptIndex.build(
      {
        x: new Float32Array(xs),
        y: new Float32Array(ys),
        geneIds: new Uint16Array(gs),
      },
      { hilbertOrder: 2, bounds: { minX: 0, minY: 0, maxX: 400, maxY: 100 } },
    );

    const grid = buildGeneDensityGrid(idx, {
      gridWidth: 4,
      gridHeight: 1,
      geneA: 1,
      geneB: 2,
      bounds: { minX: 0, minY: 0, maxX: 400, maxY: 100 },
      logScale: false,
    });

    expect(Array.from(grid.countsA)).toEqual([10, 20, 0, 0]);
    expect(Array.from(grid.countsB)).toEqual([0, 20, 15, 0]);
    expect(grid.totalA).toBe(30);
    expect(grid.totalB).toBe(35);
    expect(grid.maxCountA).toBe(20);
    expect(grid.maxCountB).toBe(20);
    expect(grid.occupiedBinsA).toBe(2);
    expect(grid.occupiedBinsB).toBe(2);
    expect(grid.colocalizedBins).toBe(1);

    // Co-expression peaks at 1.0 in Bin 1 and is 0 elsewhere
    expect(grid.coexpression[0]).toBe(0);
    expect(grid.coexpression[1]).toBeCloseTo(1.0, 5);
    expect(grid.coexpression[2]).toBe(0);
    expect(grid.coexpression[3]).toBe(0);

    // RGBA sanity checks:
    // Bin 0 (A-only cyan): B & G high, R = 0, alpha > 0
    expect(grid.rgba[0]).toBe(0);
    expect(grid.rgba[2]).toBeGreaterThan(100);
    expect(grid.rgba[3]).toBeGreaterThan(100);
    // Bin 1 (co-expression gold): R, G, B all high, alpha = 255
    expect(grid.rgba[4]).toBeGreaterThan(220);
    expect(grid.rgba[5]).toBeGreaterThan(220);
    expect(grid.rgba[7]).toBe(255);
    // Bin 2 (B-only magenta): R high, G low, alpha > 0
    expect(grid.rgba[8]).toBeGreaterThan(150);
    expect(grid.rgba[9]).toBeLessThan(80);
    expect(grid.rgba[11]).toBeGreaterThan(150);
    // Bin 3 (empty): fully transparent
    expect(grid.rgba[15]).toBe(0);

    // Single-gene mode works cleanly with zero countsB
    const single = idx.buildDensityGrid({
      gridWidth: 4,
      gridHeight: 1,
      geneA: [1],
      bounds: { minX: 0, minY: 0, maxX: 400, maxY: 100 },
    });
    expect(single.totalA).toBe(30);
    expect(single.totalB).toBe(0);
    expect(single.colocalizedBins).toBe(0);
    expect(single.rgba[3]).toBeGreaterThan(0);
    expect(single.rgba[15]).toBe(0);
  });

  it('distinguishes strongly correlated vs mutually exclusive spatial gene pairs via Pearson r', () => {
    const xs: number[] = [];
    const ys: number[] = [];
    const gs: number[] = [];
    // 8 spatial bins: Gene 0 & Gene 1 track identically; Gene 2 is strictly mutually exclusive
    for (let b = 0; b < 8; b += 1) {
      const cx = b * 100 + 50;
      const inLeftHalf = b < 4;
      const nPos = inLeftHalf ? 25 : 0;
      const nNeg = inLeftHalf ? 0 : 25;
      for (let i = 0; i < nPos; i += 1) {
        xs.push(cx, cx);
        ys.push(50, 50);
        gs.push(0, 1);
      }
      for (let i = 0; i < nNeg; i += 1) {
        xs.push(cx);
        ys.push(50);
        gs.push(2);
      }
    }
    const idx = SpatialTranscriptIndex.build(
      { x: new Float32Array(xs), y: new Float32Array(ys), geneIds: new Uint16Array(gs) },
      { bounds: { minX: 0, minY: 0, maxX: 800, maxY: 100 } },
    );

    const pos = buildGeneDensityGrid(idx, {
      gridWidth: 8,
      gridHeight: 1,
      geneA: 0,
      geneB: 1,
      bounds: { minX: 0, minY: 0, maxX: 800, maxY: 100 },
    });
    const neg = buildGeneDensityGrid(idx, {
      gridWidth: 8,
      gridHeight: 1,
      geneA: 0,
      geneB: 2,
      bounds: { minX: 0, minY: 0, maxX: 800, maxY: 100 },
    });
    expect(pos.pearsonR).toBeCloseTo(1.0, 5);
    expect(neg.pearsonR).toBeCloseTo(-1.0, 5);
  });
});

describe('WGSL Shader Syntax Invariants, Palettes & WebGPU Pipeline Lifecycle', () => {
  it('emits structurally sound WGSL shaders for compact12, full16, and density overlay', () => {
    expect(TRANSCRIPT_UNIFORM_FLOATS).toBe(20);
    expect(TRANSCRIPT_UNIFORM_BYTES).toBe(80);
    expect(TRANSCRIPT_WGSL).toBe(TRANSCRIPT_SHADER_COMPACT12_WGSL);
    expect(createTranscriptShaderWgsl('compact12')).toBe(TRANSCRIPT_SHADER_COMPACT12_WGSL);
    expect(createTranscriptShaderWgsl('full16')).toBe(TRANSCRIPT_SHADER_FULL16_WGSL);

    for (const [label, code] of [
      ['compact12', TRANSCRIPT_SHADER_COMPACT12_WGSL],
      ['full16', TRANSCRIPT_SHADER_FULL16_WGSL],
      ['density', TRANSCRIPT_DENSITY_OVERLAY_WGSL],
    ] as const) {
      assertBalancedDelimiters(code, label);
      expect(code).toContain('@vertex');
      expect(code).toContain('fn vs_main');
      expect(code).toContain('@fragment');
      expect(code).toContain('fn fs_main');
      expect(code).toContain('@builtin(position)');
      expect(code).toContain('@location(0)');
      expect(code).toContain('@group(0) @binding(0) var<uniform>');
      // Pure WGSL must not leak GLSL directives
      expect(code).not.toContain('#version');
      expect(code).not.toContain('gl_Position');
    }

    // Instanced SDF-disc + LUT + cell-selection bitmask invariants
    for (const code of [TRANSCRIPT_SHADER_COMPACT12_WGSL, TRANSCRIPT_SHADER_FULL16_WGSL]) {
      expect(code).toContain('@builtin(vertex_index)');
      expect(code).toContain('@builtin(instance_index)');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> transcripts');
      expect(code).toContain('@group(0) @binding(2) var<storage, read> geneLut: array<vec4<f32>>');
      expect(code).toContain('@group(0) @binding(3) var<storage, read> cellSelectionMask: array<u32>');
      expect(code).toContain('fn isCellSelected(cellId: u32) -> bool');
      expect(code).toContain('cellId >> 5u');
      expect(code).toContain('1u << (cellId & 31u)');
      expect(code).toContain('smoothstep(-feather, feather, sdf)');
      expect(code).toContain('discard;');
    }

    expect(TRANSCRIPT_SHADER_COMPACT12_WGSL).toContain('packedGeneCell: u32');
    expect(TRANSCRIPT_SHADER_COMPACT12_WGSL).toContain('rec.packedGeneCell & 0xffffu');
    expect(TRANSCRIPT_SHADER_COMPACT12_WGSL).toContain('(rec.packedGeneCell >> 16u) & 0xffffu');

    expect(TRANSCRIPT_SHADER_FULL16_WGSL).toContain('geneId: u32');
    expect(TRANSCRIPT_SHADER_FULL16_WGSL).toContain('cellId: u32');
  });

  it('builds Okabe-Ito and Glasbey per-gene RGBA LUTs and cell/gene bitmasks accurately', () => {
    expect(OKABE_ITO_PALETTE.length).toBe(8);
    expect(GLASBEY_PALETTE.length).toBe(32);

    // High gene IDs (>32) generate valid finite sRGB triples in [0, 1]
    const highGeneColor = resolveGenePaletteColor(500, 'glasbey');
    for (const c of highGeneColor) {
      expect(c).toBeGreaterThanOrEqual(0);
      expect(c).toBeLessThanOrEqual(1);
    }

    const mask = createGeneBitmask(64, [2, 35]);
    setGeneBit(mask, 60, true);
    setGeneBit(mask, 2, false);
    expect(hasGeneBit(mask, 2)).toBe(false);
    expect(hasGeneBit(mask, 35)).toBe(true);
    expect(hasGeneBit(mask, 60)).toBe(true);

    const lut = buildGeneColorLut(64, { palette: 'okabe-ito', visibleGenes: mask, opacity: 0.85 });
    expect(lut.length).toBe(64 * 4);
    expect(lut[2 * 4 + 3]).toBe(0); // hidden -> vertex-culled
    expect(lut[35 * 4 + 3]).toBeCloseTo(0.85, 5);
    expect(lut[60 * 4 + 3]).toBeCloseTo(0.85, 5);

    const cellMask = createCellSelectionBitmask(1000, [1, 33, 999]);
    expect(((cellMask[0]! >>> 1) & 1)).toBe(1);
    expect(((cellMask[1]! >>> 1) & 1)).toBe(1);
    expect(((cellMask[999 >>> 5]! >>> (999 & 31)) & 1)).toBe(1);
    expect(((cellMask[0]! >>> 0) & 1)).toBe(0);

    const uniforms = packTranscriptUniforms({
      camera: { panX: 12, panY: -8, zoom: 2.5 },
      viewportWidth: 1920,
      viewportHeight: 1080,
      pointRadiusPx: 3,
      aaFeatherPx: 0.75,
      opacity: 0.9,
      highlightBoost: 1.4,
      dimmedAlpha: 0.15,
      haloRadiusScale: 1.5,
      hasSelectionMask: true,
      geneCount: 64,
      cellMaskWords: cellMask.length,
      layout: 'compact12',
      bounds: { minX: 0, minY: 0, maxX: 1000, maxY: 1000 },
    });
    expect(uniforms.byteLength).toBe(80);
    const uf = new Float32Array(uniforms);
    const uu = new Uint32Array(uniforms);
    expect(uf[2]).toBe(2.5);
    expect(uf[11]).toBe(1.0);
    expect(uu[12]).toBe(64);
    expect(uu[13]).toBe(cellMask.length);
  });

  it('initializes hardware WebGPU instanced pipeline when navigator.gpu is available and falls back cleanly without it', async () => {
    const idx = SpatialTranscriptIndex.build(
      {
        x: new Float32Array([10, 20, 30, 40, 50, 60]),
        y: new Float32Array([10, 20, 30, 40, 50, 60]),
        geneIds: new Uint16Array([0, 1, 2, 0, 1, 2]),
        cellIds: new Uint16Array([1, 2, 3, 4, 5, 6]),
      },
      { hilbertOrder: 2 },
    );

    // 1) Headless software fallback
    const sw = await createTranscriptRenderer(null, { maxGpuBytes: 4096 });
    expect(sw.backend).toBe('software');
    sw.setIndex(idx);
    const swSel = sw.render({
      camera: { panX: 0, panY: 0, zoom: 10 },
      viewportWidth: 800,
      viewportHeight: 800,
    });
    expect(swSel.totalDrawnInstances).toBe(6);
    sw.dispose();

    // 2) Mocked WebGPU hardware path
    const drawCalls: Array<[number, number, number, number]> = [];
    const writeBufferSpy = vi.fn();
    const submitSpy = vi.fn();
    const destroySpy = vi.fn();

    const mockDevice = {
      createShaderModule: vi.fn(({ code }: { code: string }) => ({ code })),
      createBindGroupLayout: vi.fn(() => ({})),
      createPipelineLayout: vi.fn(() => ({})),
      createRenderPipelineAsync: vi.fn(async () => ({})),
      createBuffer: vi.fn((desc: { size: number }) => ({ size: desc.size, destroy: vi.fn() })),
      createBindGroup: vi.fn(() => ({})),
      queue: {
        writeBuffer: writeBufferSpy,
        submit: submitSpy,
      },
      createCommandEncoder: vi.fn(() => ({
        beginRenderPass: vi.fn(() => ({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          draw: vi.fn((vc: number, ic: number, fv: number, fi: number) => {
            drawCalls.push([vc, ic, fv, fi]);
          }),
          end: vi.fn(),
        })),
        finish: vi.fn(() => ({})),
      })),
      destroy: destroySpy,
    };

    const origDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const origStage = (globalThis as Record<string, unknown>)['GPUShaderStage'];
    const origBufUsage = (globalThis as Record<string, unknown>)['GPUBufferUsage'];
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
    (globalThis as Record<string, unknown>)['GPUShaderStage'] = { VERTEX: 1, FRAGMENT: 2 };
    (globalThis as Record<string, unknown>)['GPUBufferUsage'] = {
      UNIFORM: 64,
      STORAGE: 128,
      COPY_DST: 8,
    };

    try {
      const mockCanvas = {
        width: 800,
        height: 800,
        getContext: (kind: string) =>
          kind === 'webgpu'
            ? {
                configure: vi.fn(),
                getCurrentTexture: () => ({ createView: () => ({}) }),
              }
            : null,
      } as unknown as HTMLCanvasElement;

      const hw = await createTranscriptRenderer(mockCanvas, {
        layout: 'compact12',
        maxGpuBytes: 4096,
        palette: 'okabe-ito',
      });
      expect(hw.backend).toBe('webgpu');
      hw.setIndex(idx);
      hw.setCellSelectionMask(createCellSelectionBitmask(10, [2, 5]));

      const sel = hw.render({
        camera: { panX: 0, panY: 0, zoom: 10 },
        viewportWidth: 800,
        viewportHeight: 800,
      });
      expect(sel.totalDrawnInstances).toBe(6);
      expect(submitSpy).toHaveBeenCalledTimes(1);
      expect(drawCalls.length).toBeGreaterThan(0);
      let drawn = 0;
      for (const [vc, ic] of drawCalls) {
        expect(vc).toBe(6);
        drawn += ic;
      }
      expect(drawn).toBe(6);
      expect(hw.pool.residentBytes).toBe(6 * 12);

      hw.dispose();
      expect(destroySpy).toHaveBeenCalledTimes(1);
    } finally {
      if (origDescriptor) {
        Object.defineProperty(globalThis, 'navigator', origDescriptor);
      } else {
        delete (globalThis as Record<string, unknown>)['navigator'];
      }
      (globalThis as Record<string, unknown>)['GPUShaderStage'] = origStage;
      (globalThis as Record<string, unknown>)['GPUBufferUsage'] = origBufUsage;
    }
  });
});
