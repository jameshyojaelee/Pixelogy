import { describe, expect, it } from 'vitest';
import {
  applyDihedralTransformWasm,
  detectBlotSpliceSeamsWasm,
  scanManuscriptPanelsWasm,
  type DihedralTransform,
} from '../src/v2-integrity-bridge.js';

/**
 * Pure 32-bit LCG identical to `ParityLcg` in
 * `crates/pixelogy-engine/tests/v2_manuscript_scanner.rs` for 0-bit Native <-> WASM parity.
 */
class ParityLcg {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  nextU32(): number {
    this.state = (Math.imul(this.state, 1664525) + 1013904223) >>> 0;
    return this.state;
  }
}

function makeExactParityPanel(width: number, height: number, seed: number): Float64Array {
  const rng = new ParityLcg(seed);
  const blobs: Array<[number, number, number, number]> = [];
  const maxX = Math.max(1, width - 12);
  const maxY = Math.max(1, height - 12);
  for (let i = 0; i < 28; i += 1) {
    const cx = 6 + (rng.nextU32() % maxX);
    const cy = 6 + (rng.nextU32() % maxY);
    const r = 5 + (rng.nextU32() % 9);
    const amp = 4 + (rng.nextU32() % 8);
    blobs.push([cx, cy, r * r, amp]);
  }

  const img = new Float64Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const noise = ((rng.nextU32() >>> 24) & 15) - 8;
      let val = 30 + noise;
      for (const [cx, cy, r2, amp] of blobs) {
        const dx = x - cx;
        const dy = y - cy;
        const d2 = dx * dx + dy * dy;
        if (d2 < r2) {
          val += Math.trunc(((r2 - d2) * amp) / 4);
        }
      }
      img[y * width + x] = val;
    }
  }
  return img;
}

function makeExactParitySplicedBlot(
  width: number,
  height: number,
  xSeam: number,
): Float64Array {
  const rngL = new ParityLcg(9101);
  const rngR = new ParityLcg(9102);
  const img = new Float64Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const nl = ((rngL.nextU32() >>> 24) & 7) - 3;
      const nr = ((rngR.nextU32() >>> 24) & 7) - 3;
      let val = x < xSeam ? 200 + nl : 222 + nr;
      const dy = y - 44;
      if (Math.abs(dy) <= 6) {
        const d1 = x - 24;
        if (Math.abs(d1) <= 9) {
          val -= (10 - Math.abs(d1)) * (7 - Math.abs(dy)) * 2;
        }
        const d2 = x - 72;
        if (Math.abs(d2) <= 9) {
          val -= (10 - Math.abs(d2)) * (7 - Math.abs(dy)) * 2;
        }
      }
      img[y * width + x] = val;
    }
  }
  return img;
}

function copyRect(
  src: Float64Array,
  srcW: number,
  sx: number,
  sy: number,
  rw: number,
  rh: number,
  dst: Float64Array,
  dstW: number,
  dx: number,
  dy: number,
  gain: number,
  offset: number,
): void {
  for (let y = 0; y < rh; y += 1) {
    for (let x = 0; x < rw; x += 1) {
      dst[(dy + y) * dstW + (dx + x)] = src[(sy + y) * srcW + (sx + x)] * gain + offset;
    }
  }
}

describe('Wave V2-3 Track 3A — Local Manuscript Integrity Scanner & Blot Splice Detector (WASM)', () => {
  it('detects all 8 dihedral cross-folder duplicates, partial crops, and intra-panel clones with 0 FP', async () => {
    const w = 96;
    const h = 88;
    const base = makeExactParityPanel(w, h, 3101);

    const transforms: DihedralTransform[] = [
      'identity',
      'rot90',
      'rot180',
      'rot270',
      'flip_h',
      'flip_v',
      'flip_h_rot90',
      'flip_v_rot90',
    ];

    for (const op of transforms) {
      const transformed = await applyDihedralTransformWasm(base, w, h, op);
      const scaled = new Float64Array(transformed.pixels.length);
      for (let i = 0; i < scaled.length; i += 1) {
        scaled[i] = transformed.pixels[i]! * 1.2 + 11.0;
      }

      const rep = await scanManuscriptPanelsWasm([
        {
          panel_id: 'src',
          folder_group: 'folder_A',
          check_splice_seams: false,
          width: w,
          height: h,
          pixels: base,
        },
        {
          panel_id: `dup_${op}`,
          folder_group: 'folder_B',
          check_splice_seams: false,
          width: transformed.width,
          height: transformed.height,
          pixels: scaled,
        },
      ]);

      expect(rep.matches.length).toBe(1);
      expect(rep.matches[0]!.transform).toBe(op);
      expect(rep.matches[0]!.is_cross_folder).toBe(true);
      expect(rep.matches[0]!.ncc).toBeGreaterThan(0.995);
    }

    // Intra-panel self-cloning + distinct controls + blank background (0 FP)
    const cloned = new Float64Array(makeExactParityPanel(128, 128, 3201));
    copyRect(cloned, 128, 13, 19, 40, 36, cloned, 128, 75, 71, 1.0, 0.0);

    const ctrl1 = makeExactParityPanel(128, 128, 3202);
    const ctrl2 = makeExactParityPanel(128, 128, 3203);
    const blank = new Float64Array(96 * 96).fill(128);

    const repIntra = await scanManuscriptPanelsWasm([
      { panel_id: 'cloned_panel', check_splice_seams: false, width: 128, height: 128, pixels: cloned },
      { panel_id: 'ctrl_1', check_splice_seams: false, width: 128, height: 128, pixels: ctrl1 },
      { panel_id: 'ctrl_2', check_splice_seams: false, width: 128, height: 128, pixels: ctrl2 },
      { panel_id: 'blank', check_splice_seams: false, width: 96, height: 96, pixels: blank },
    ]);

    expect(repIntra.summary.intra_panel_matches).toBe(1);
    expect(repIntra.summary.cross_panel_matches).toBe(0);
    expect(repIntra.matches[0]!.kind).toBe('intra_panel_clone');
    expect(repIntra.matches[0]!.ncc).toBeGreaterThan(0.98);
    expect(repIntra.summary.uniform_tiles_filtered).toBeGreaterThan(0);
  }, 120_000);

  it('detects vertical & horizontal blot-splice seams cleanly and handles NaN/tiny inputs safely', async () => {
    const w = 96;
    const h = 96;
    const vBlot = makeExactParitySplicedBlot(w, h, 48);
    const vSeams = await detectBlotSpliceSeamsWasm(vBlot, w, h, 'blot_v');
    expect(vSeams.some((s) => s.orientation === 'vertical' && s.coordinate === 48)).toBe(true);

    // Transpose vertical blot -> horizontal splice at y = 48
    const hBlot = new Float64Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        hBlot[x * h + y] = vBlot[y * w + x]!;
      }
    }
    const hSeams = await detectBlotSpliceSeamsWasm(hBlot, h, w, 'blot_h');
    expect(hSeams.some((s) => s.orientation === 'horizontal' && s.coordinate === 48)).toBe(true);

    // NaN & tiny safety
    const dirty = new Float64Array(32 * 32).fill(50);
    dirty[0] = Number.NaN;
    dirty[5] = Number.POSITIVE_INFINITY;
    const dirtySeams = await detectBlotSpliceSeamsWasm(dirty, 32, 32, 'dirty');
    expect(dirtySeams).toEqual([]);

    const tinyRep = await scanManuscriptPanelsWasm([
      { panel_id: 'tiny', width: 4, height: 4, pixels: new Float64Array(16).fill(Number.NaN) },
    ]);
    expect(tinyRep.summary.clean).toBe(true);
  });

  it('achieves 0-bit Native <-> WASM SHA-256 parity on the golden multi-panel + blot-splice fixture', async () => {
    const w = 96;
    const h = 96;
    const pA = makeExactParityPanel(w, h, 9001);
    const pBRot = await applyDihedralTransformWasm(pA, w, h, 'rot90');

    const pD = makeExactParityPanel(w, h, 9005);
    const pC = makeExactParityPanel(w, h, 9002);
    copyRect(pD, w, 14, 18, 44, 40, pC, w, 39, 31, 1.25, 8.0);

    const pInset = new Float64Array(48 * 48);
    for (let y = 0; y < 48; y += 1) {
      for (let x = 0; x < 48; x += 1) {
        pInset[y * 48 + x] = pD[(46 + y) * w + (46 + x)]!;
      }
    }

    const pBlot = makeExactParitySplicedBlot(w, h, 48);

    const panels = [
      {
        panel_id: 'golden_A',
        folder_group: 'dir_1',
        check_splice_seams: false,
        width: w,
        height: h,
        pixels: pA,
      },
      {
        panel_id: 'golden_B_rot90',
        folder_group: 'dir_2',
        check_splice_seams: false,
        width: pBRot.width,
        height: pBRot.height,
        pixels: pBRot.pixels,
      },
      {
        panel_id: 'golden_D_parent',
        folder_group: 'dir_1',
        check_splice_seams: false,
        width: w,
        height: h,
        pixels: pD,
      },
      {
        panel_id: 'golden_C_crop',
        folder_group: 'dir_2',
        check_splice_seams: false,
        width: w,
        height: h,
        pixels: pC,
      },
      {
        panel_id: 'golden_inset',
        inset_parent_id: 'golden_D_parent',
        check_splice_seams: false,
        width: 48,
        height: 48,
        pixels: pInset,
      },
      {
        panel_id: 'golden_blot_splice',
        folder_group: 'dir_3',
        check_splice_seams: true,
        width: w,
        height: h,
        pixels: pBlot,
      },
    ];

    const rep1 = await scanManuscriptPanelsWasm(panels);
    const rep2 = await scanManuscriptPanelsWasm(panels);

    expect(rep1).toEqual(rep2);
    expect(rep1.summary.excluded_inset_pairs).toBe(1);
    expect(rep1.summary.cross_folder_matches).toBe(2);
    expect(rep1.summary.total_matches).toBe(2);
    expect(rep1.summary.vertical_splice_seams).toBe(1);
    expect(rep1.splice_seams[0]!.coordinate).toBe(48);
    expect(rep1.provenance_sha256).toBe(
      '9d00bf928d70e4ba8f5989cb742e973cb649f63ebaad42398da510f4f34ee1e6',
    );
  }, 120_000);
});
