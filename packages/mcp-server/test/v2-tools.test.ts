import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PRIVACY_PIXEL_REDACTED,
  PixelogyMcpServer,
  V2_MCP_TOOL_NAMES,
  V2_RUO_NOTICE,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempHome(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-mcp-v2-test-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

function makeTexturedPanel(w: number, h: number, seed: number): number[] {
  let state = (seed >>> 0) || 1;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const spots: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 32; i += 1) {
    spots.push([4 + next() * (w - 8), 4 + next() * (h - 8), 2 + next() * 3.5, 8000 + next() * 25000]);
  }
  const out = new Array<number>(w * h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      let val = 1500 + next() * 1400;
      for (const [cx, cy, rad, amp] of spots) {
        const r2 = (x - cx) ** 2 + (y - cy) ** 2;
        if (r2 < rad * rad * 9) {
          val += amp * Math.exp(-r2 / (2 * rad * rad));
        }
      }
      out[y * w + x] = Math.round(val);
    }
  }
  return out;
}

describe('@pixelogy/mcp-server V2 tools: schemas, live WASM execution, RUO notices & 3-tier Privacy Shield', () => {
  it('registers all 21 V2 MCP tools with strict read-only local annotations and preserves all 30 V1 + 7 V3 + 30 Grand Plan tools (88 total)', () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempHome() });
    const tools = server.listTools();
    expect(tools.length).toBe(88);

    const byName = new Map(tools.map((t) => [t.name, t]));
    for (const v2Name of V2_MCP_TOOL_NAMES) {
      const desc = byName.get(v2Name);
      expect(desc, `Missing V2 tool ${v2Name}`).toBeDefined();
      expect(desc!.inputSchema.type).toBe('object');
      expect(desc!.outputSchema.type).toBe('object');
      expect(desc!.annotations.readOnlyHint).toBe(true);
      expect(desc!.annotations.idempotentHint).toBe(true);
      expect(desc!.annotations.destructiveHint).toBe(false);
      expect(desc!.annotations.openWorldHint).toBe(false);
    }
  });

  it('executes all 13 V2 MCP tools live in WASM and preserves permanent RUO notices on FISH, Pathology & Preclinical', async () => {
    const home = makeTempHome();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: home });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as {
        isError?: boolean;
        content: Array<{ type: string; text?: string }>;
        structuredContent: Record<string, unknown>;
      };
    };

    // 1. pixelogy_scan_manuscript (cross-folder duplicate detection)
    const panelA = makeTexturedPanel(48, 48, 42);
    const panelB = makeTexturedPanel(48, 48, 9999);
    const scanRes = await callTool('pixelogy_scan_manuscript', {
      panels: [
        { panel_id: 'fig1_a', folder_group: 'fig1', width: 48, height: 48, pixels: panelA, check_splice_seams: false },
        { panel_id: 'fig2_b', folder_group: 'fig2', width: 48, height: 48, pixels: panelB, check_splice_seams: false },
        { panel_id: 'fig2_clone', folder_group: 'fig2', width: 48, height: 48, pixels: panelA, check_splice_seams: false },
      ],
      params: { detect_splice_seams: false },
    });
    expect(scanRes.isError).toBeUndefined();
    expect(scanRes.content.some((c) => c.type === 'image')).toBe(false);
    expect(scanRes.structuredContent.integrityBlocked).toBe(true);
    expect(scanRes.structuredContent.pixelDataEmitted).toBe(false);
    const scanReport = scanRes.structuredContent.report as {
      summary: { total_matches: number; cross_folder_matches: number };
      matches: Array<{ source_bbox: unknown; target_bbox: unknown; ncc: number }>;
    };
    expect(scanReport.summary.total_matches).toBeGreaterThanOrEqual(1);
    expect(scanReport.summary.cross_folder_matches).toBeGreaterThanOrEqual(1);
    expect(scanReport.matches[0]!.ncc).toBeGreaterThan(0.95);

    // 2. pixelogy_deconvolve
    const spot2d = new Array<number>(24 * 24).fill(100);
    for (let y = 0; y < 24; y += 1) {
      for (let x = 0; x < 24; x += 1) {
        const r2 = (x - 12) ** 2 + (y - 12) ** 2;
        spot2d[y * 24 + x] = 100 + 20000 * Math.exp(-r2 / (2 * 2.0 * 2.0));
      }
    }
    const deconvRes = await callTool('pixelogy_deconvolve', {
      image: spot2d,
      width: 24,
      height: 24,
      psfSpec: { kind: 'gaussian2d', size_x: 9, size_y: 9, sigma_x: 1.6, sigma_y: 1.6 },
      params: { iterations: 10 },
    });
    expect(deconvRes.isError).toBeUndefined();
    expect((deconvRes.structuredContent.report as { sharpening_ratio: number }).sharpening_ratio).toBeGreaterThan(1.05);

    // 3. pixelogy_objects_3d
    const sphere3d = new Array<number>(14 * 14 * 14).fill(0);
    for (let z = 0; z < 14; z += 1) {
      for (let y = 0; y < 14; y += 1) {
        for (let x = 0; x < 14; x += 1) {
          if ((x - 7) ** 2 + (y - 7) ** 2 + (z - 7) ** 2 <= 16) {
            sphere3d[(z * 14 + y) * 14 + x] = 30000;
          }
        }
      }
    }
    const objRes = await callTool('pixelogy_objects_3d', {
      volume: sphere3d,
      width: 14,
      height: 14,
      depth: 14,
    });
    expect(objRes.isError).toBeUndefined();
    expect(objRes.structuredContent.objectCount).toBe(1);

    // 4. pixelogy_vesselness
    const tube2d = new Array<number>(24 * 24).fill(50);
    for (let y = 0; y < 24; y += 1) {
      for (let x = 0; x < 24; x += 1) {
        tube2d[y * 24 + x] = 50 + 25000 * Math.exp(-((y - 12) ** 2) / (2 * 1.4 * 1.4));
      }
    }
    const vesRes = await callTool('pixelogy_vesselness', {
      image: tube2d,
      width: 24,
      height: 24,
    });
    expect(vesRes.isError).toBeUndefined();
    expect((vesRes.structuredContent.report as { max_response: number }).max_response).toBeGreaterThan(0.4);

    // 5. pixelogy_classify_pixels
    const regImg = new Array<number>(20 * 20).fill(500);
    const brushSamples: Array<{ x: number; y: number; class_id: number }> = [];
    for (let y = 0; y < 20; y += 1) {
      for (let x = 10; x < 20; x += 1) {
        regImg[y * 20 + x] = 32000;
      }
    }
    for (let y = 2; y < 18; y += 2) {
      brushSamples.push({ x: 3, y, class_id: 1 });
      brushSamples.push({ x: 6, y, class_id: 1 });
      brushSamples.push({ x: 14, y, class_id: 2 });
      brushSamples.push({ x: 17, y, class_id: 2 });
    }
    const clfRes = await callTool('pixelogy_classify_pixels', {
      action: 'train_and_predict',
      channels: [regImg],
      width: 20,
      height: 20,
      samples: brushSamples,
    });
    expect(clfRes.isError).toBeUndefined();
    expect((clfRes.structuredContent.diagnostics as { oob_accuracy: number }).oob_accuracy).toBeGreaterThanOrEqual(0.85);

    // 6. pixelogy_molbio_analyze (Hill Kd isotherm)
    const molbioRes = await callTool('pixelogy_molbio_analyze', {
      assay: 'hill_fit',
      concentrationsNm: [0, 1, 3, 10, 30, 100, 300],
      boundFractions: [0.0, 0.091, 0.231, 0.5, 0.75, 0.909, 0.968],
      constrainBounds: true,
    });
    expect(molbioRes.isError).toBeUndefined();
    const hillKd = (molbioRes.structuredContent.report as { kd: number }).kd;
    expect(Math.abs(hillKd - 10.0)).toBeLessThan(0.5);

    // 7. pixelogy_cellbio_analyze (FISH [RUO] + FRAP)
    const fishMask = new Array<number>(24 * 24).fill(0);
    const fishProbe = new Array<number>(24 * 24).fill(50);
    for (let y = 4; y < 20; y += 1) {
      for (let x = 4; x < 20; x += 1) {
        fishMask[y * 24 + x] = 1;
      }
    }
    for (let y = 0; y < 24; y += 1) {
      for (let x = 0; x < 24; x += 1) {
        const r2 = (x - 12) ** 2 + (y - 12) ** 2;
        fishProbe[y * 24 + x] = 50 + 18000 * Math.exp(-r2 / 2.2);
      }
    }
    const fishRes = await callTool('pixelogy_cellbio_analyze', {
      assay: 'fish',
      labelMask: fishMask,
      primaryProbe: fishProbe,
      width: 24,
      height: 24,
    });
    expect(fishRes.isError).toBeUndefined();
    expect(fishRes.structuredContent.ruo_notice).toBe(V2_RUO_NOTICE);
    expect((fishRes.structuredContent.report as { ruo_notice: string }).ruo_notice).toBe(V2_RUO_NOTICE);

    const kFrap = Math.LN2 / 8.0;
    const frapTimes = Array.from({ length: 30 }, (_, i) => i * 2.0);
    const frapBleach = frapTimes.map((t, i) => (i < 4 ? 1000 : 200 + 600 * (1 - Math.exp(-kFrap * (t - 8)))));
    const frapRes = await callTool('pixelogy_cellbio_analyze', {
      assay: 'frap_traces',
      timeS: frapTimes,
      bleach: frapBleach,
      params: { bleach_frame_idx: 4 },
    });
    expect(frapRes.isError).toBeUndefined();
    expect(Math.abs((frapRes.structuredContent.report as { t_half_s: number }).t_half_s - 8.0)).toBeLessThan(1.0);

    // 8. pixelogy_microbio_analyze (Kirby–Bauer disk diffusion)
    const kb = new Array<number>(64 * 64).fill(200);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const r = Math.hypot(x - 32, y - 32);
        if (r <= 5) kb[y * 64 + x] = 245; // bright paper disk
        else if (r <= 14) kb[y * 64 + x] = 30; // dark clearing halo
        else kb[y * 64 + x] = 180; // bacterial lawn
      }
    }
    const microRes = await callTool('pixelogy_microbio_analyze', {
      assay: 'kirby_bauer',
      image: kb,
      width: 64,
      height: 64,
      params: {
        pixel_size_mm: 0.5,
        disks: [{ disk_id: 'AMP', center_x: 32, center_y: 32, disk_diameter_mm: 5.0 }],
      },
    });
    expect(microRes.isError).toBeUndefined();
    expect((microRes.structuredContent.report as { disk_count: number }).disk_count).toBe(1);

    // 9. pixelogy_pathology_analyze (Cavalieri stereology + IHC — mandatory RUO notice!)
    const pathRes = await callTool('pixelogy_pathology_analyze', {
      assay: 'stereology_cavalieri_counts',
      sections: [
        { section_index: 0, point_count: 12 },
        { section_index: 1, point_count: 24 },
        { section_index: 2, point_count: 12 },
      ],
      params: { section_spacing_um: 50, area_per_point_um2: 100 },
    });
    expect(pathRes.isError).toBeUndefined();
    expect(pathRes.structuredContent.ruo_notice).toBe(V2_RUO_NOTICE);
    expect((pathRes.structuredContent.report as { ruo_notice: string }).ruo_notice).toBe(V2_RUO_NOTICE);
    expect(
      Math.abs((pathRes.structuredContent.report as { estimated_volume_um3: number }).estimated_volume_um3 - 240_000),
    ).toBeLessThan(1e-3);

    // 10. pixelogy_em_analyze (2D FFT crystallographic lattice d-spacing)
    const fftImg = new Array<number>(64 * 64);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        fftImg[y * 64 + x] = 128 + 100 * Math.cos((2 * Math.PI * x) / 8.0);
      }
    }
    const emRes = await callTool('pixelogy_em_analyze', {
      assay: 'fft_dspacing',
      image: fftImg,
      width: 64,
      height: 64,
      params: { nm_per_px: 0.1 },
    });
    expect(emRes.isError).toBeUndefined();
    const dSpace = (emRes.structuredContent.report as { primary_d_spacing_nm: number }).primary_d_spacing_nm;
    expect(Math.abs(dSpace - 0.8)).toBeLessThan(0.1);

    // 11. pixelogy_physiology_analyze (CASA motility tracks)
    const physRes = await callTool('pixelogy_physiology_analyze', {
      assay: 'casa_tracks',
      tracks: [
        {
          track_id: 1,
          points: Array.from({ length: 12 }, (_, f) => ({ frame: f, x_px: 10 + f * 3, y_px: 10 })),
        },
      ],
      params: { fps: 30, pixel_size_um: 1.0 },
    });
    expect(physRes.isError).toBeUndefined();
    expect((physRes.structuredContent.report as { track_count: number }).track_count).toBe(1);
    expect((physRes.structuredContent.report as { mean_vsl_um_s: number }).mean_vsl_um_s).toBeCloseTo(90, 0);

    // 12. pixelogy_preclinical_analyze (IVIS flux — mandatory RUO notice!)
    const ivis = new Array<number>(24 * 24).fill(100);
    for (let y = 8; y < 16; y += 1) {
      for (let x = 8; x < 16; x += 1) {
        ivis[y * 24 + x] = 5000;
      }
    }
    const preRes = await callTool('pixelogy_preclinical_analyze', {
      assay: 'ivis_flux',
      image: ivis,
      width: 24,
      height: 24,
      params: {
        fov_cm: 12,
        calibration: { mode: 'direct_radiance' },
        rois: [
          { id: 'r1', geometry: { shape: 'circle', cx: 12, cy: 12, radius_px: 4 } },
          { id: 'bg', is_background: true, geometry: { shape: 'rect', x: 1, y: 1, width: 4, height: 4 } },
        ],
      },
    });
    expect(preRes.isError).toBeUndefined();
    expect(preRes.structuredContent.ruo_notice).toBe(V2_RUO_NOTICE);
    expect((preRes.structuredContent.report as { ruo_notice: string }).ruo_notice).toBe(V2_RUO_NOTICE);

    // 13. pixelogy_biophysics_analyze (FLIM decay + SMLM DBSCAN)
    const flimT = Array.from({ length: 64 }, (_, i) => i * 0.2);
    const flimC = flimT.map((t) => 10000 * Math.exp(-t / 2.5) + 10);
    const bioRes = await callTool('pixelogy_biophysics_analyze', {
      assay: 'flim_decay',
      timeNs: flimT,
      counts: flimC,
    });
    expect(bioRes.isError).toBeUndefined();
    expect(
      Math.abs((bioRes.structuredContent.report as { single_exp: { tau_ns: number } }).single_exp.tau_ns - 2.5),
    ).toBeLessThan(0.15);

    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < 15; i += 1) {
      xs.push(100 + (i % 5) * 4);
      ys.push(100 + Math.floor(i / 5) * 4);
    }
    const smlmRes = await callTool('pixelogy_biophysics_analyze', {
      assay: 'smlm_dbscan',
      xNm: xs,
      yNm: ys,
      params: { eps_nm: 15, min_pts: 5 },
    });
    expect(smlmRes.isError).toBeUndefined();
    expect((smlmRes.structuredContent.report as { cluster_count: number }).cluster_count).toBe(1);
  });

  it('enforces 3-tier Air-Gapped Privacy Shield on V2 tools: works offline, never leaks pixels, redacts paths & blocks explicit pixel egress', async () => {
    const panel = makeTexturedPanel(48, 48, 77);

    for (const tier of ['metrics_only_redaction', 'airgapped_local_only'] as const) {
      const home = makeTempHome();
      const server = new PixelogyMcpServer({
        pixelogyHomeDir: home,
        privacyTier: tier,
        clientHost: 'claude_desktop',
      });

      // 1. pixelogy_scan_manuscript succeeds 100% locally in metrics_only & airgapped,
      // redacts local filesystem paths, and NEVER emits pixel blocks
      const scanResp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: {
          name: 'pixelogy_scan_manuscript',
          arguments: {
            panels: [
              {
                panel_id: '/Users/alice/secret_patient_study/fig1_a.tif',
                folder_group: '/Users/alice/secret_patient_study',
                width: 48,
                height: 48,
                pixels: panel,
                check_splice_seams: false,
              },
              {
                panel_id: '/Users/alice/other_folder/fig2_clone.tif',
                folder_group: '/Users/alice/other_folder',
                width: 48,
                height: 48,
                pixels: panel,
                check_splice_seams: false,
              },
            ],
            params: { detect_splice_seams: false },
          },
        },
      });
      const res = scanResp!.result as {
        isError?: boolean;
        content: Array<{ type: string; text?: string }>;
        structuredContent: Record<string, unknown>;
      };
      expect(res.isError).toBeUndefined();
      expect(res.content.some((c) => c.type === 'image')).toBe(false);
      expect(res.structuredContent.privacyTier).toBe(tier);
      expect(res.structuredContent.pixelDataEmitted).toBe(false);
      expect(res.structuredContent.integrityBlocked).toBe(true);
      const serialized = JSON.stringify(res.structuredContent);
      expect(serialized).not.toContain('/Users/alice/');
      expect(serialized).toContain('redacted://');

      // 2. Explicit pixel/preview request on ANY V2 tool is HARD-BLOCKED with PRIVACY_PIXEL_REDACTED
      const blockedResp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: {
          name: 'pixelogy_scan_manuscript',
          arguments: {
            includePreviewPng: true,
            panels: [{ panel_id: 'a', width: 48, height: 48, pixels: panel }],
          },
        },
      });
      const blocked = blockedResp!.result as {
        isError: boolean;
        structuredContent: Record<string, unknown>;
      };
      expect(blocked.isError).toBe(true);
      expect(blocked.structuredContent.code).toBe(PRIVACY_PIXEL_REDACTED);
      expect(blocked.structuredContent.redacted).toBe(true);
    }
  });
});
