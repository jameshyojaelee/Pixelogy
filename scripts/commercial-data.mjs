#!/usr/bin/env node
/**
 * Deterministic real-engine data layers for the Pixelogy flagship commercial ("The Wall").
 *
 * Every picture, outline, count, and number in the film comes from here. Images are decoded by
 * Pixelogy's codecs and measured by Pixelogy's Rust/WASM engines and local MCP server. Nothing is
 * painted by hand. Three inputs are constructed on purpose and carry an on-screen label in the film:
 * the built-in `western_blot_dilution_v1` fixture ("DEMO 16-BIT BLOT"), the rotated copy of one
 * panel ("DEMO DUPLICATE"), and photon noise added to a real field ("SIMULATED LOW LIGHT").
 *
 * Inputs
 *   apps/web/public/samples/*   bundled CC0 / public-domain specimens
 *   --blot FILE                 16-bit Western blot, CC BY 4.0 (fetched and checked when omitted)
 *   --visium DIR                bundle from scripts/visium_mouse_brain.py (10x Genomics, CC BY 4.0)
 *   --ai DIR                    bundle from scripts/commercial_ai_layers.py (denoise, SAM 2.1,
 *                               and BBBC034 3D nuclei, CC BY 4.0)
 *
 * Usage
 *   node scripts/commercial-data.mjs --out DIR --visium DIR --ai DIR [--blot FILE]
 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import {
  computeTumorMarginBandsWasm,
  decodeBytesWasm,
  decodeSam2PromptWasm,
  detectSaturationWasm,
  extractPatchEmbeddingsWasm,
  findSimilarTissueWasm,
  generateFixtureWasm,
  rasterizePolygonMaskWasm,
  runBlotDensitometryWasm,
  runColonyAssayWithMaskWasm,
  runHistologyDeconvolutionWasm,
  runSegmentationWasm,
  runSmartTissueWandWasm,
  scanManuscriptPanelsWasm,
} from '../packages/pixelogy-data/dist/index.js';
import { PixelogyMcpServer } from '../packages/mcp-server/dist/index.js';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const samples = join(root, 'apps/web/public/samples');

const BLOT = {
  url: 'https://zenodo.org/records/1424619/files/Fig4A_Western_Blot1_whole_cell_lysate_raw_image.tif?download=1',
  sha256: 'abb96ed390f419e62c087c75262633c0af3f3a8cf5644297ec47fe8eeb4e0e33',
};
export const COLONY_MIN_AREA_PX = 8;
const MARGIN_EDGES_PX = [-40, -15, 0, 25, 60, 100];

/** Lasso in normalized (area, intensity) plot space. */
const LASSO = [
  [0.72, 0.52],
  [0.68, 0.38],
  [0.79, 0.27],
  [0.95, 0.27],
  [1.03, 0.36],
  [1.02, 0.5],
  [0.9, 0.58],
];

const bytesOf = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
const sha256 = (b) => createHash('sha256').update(b).digest('hex');

async function decodeSample(name) {
  const dec = await decodeBytesWasm(new Uint8Array(readFileSync(join(samples, name))), name);
  return dec;
}

/** Split an interleaved or planar RGB decode into three Float64 planes. */
function rgbPlanes(dec) {
  const { size_x: w, size_y: h } = dec.summary;
  const n = w * h;
  if (dec.planes.length >= 3) {
    return { w, h, planes: dec.planes.slice(0, 3).map((p) => Float64Array.from(p.pixels)) };
  }
  const px = dec.planes[0].pixels;
  assert.equal(px.length, n * 3, 'expected interleaved RGB');
  return { w, h, planes: [0, 1, 2].map((c) => Float64Array.from({ length: n }, (_, i) => px[i * 3 + c])) };
}

function interleave(planes, n) {
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = planes[c][i];
  return out;
}

/** Exact squared Euclidean distance transform (Felzenszwalb-Huttenlocher), distance to `feature`. */
function distanceTo(feature, w, h) {
  const INF = 1e12;
  const pass = (f, n, out) => {
    const v = new Int32Array(n);
    const z = new Float64Array(n + 1);
    let k = 0;
    z[0] = -1e18;
    z[1] = 1e18;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]));
      while (s <= z[k]) {
        k--;
        s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]));
      }
      v[++k] = q;
      z[k] = s;
      z[k + 1] = 1e18;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      out[q] = (q - v[k]) ** 2 + f[v[k]];
    }
  };
  const g = new Float64Array(w * h);
  const inC = new Float64Array(h);
  const outC = new Float64Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) inC[y] = feature(y * w + x) ? 0 : INF;
    pass(inC, h, outC);
    for (let y = 0; y < h; y++) g[y * w + x] = outC[y];
  }
  const out = new Float32Array(w * h);
  const outR = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    pass(g.subarray(y * w, (y + 1) * w), w, outR);
    for (let x = 0; x < w; x++) out[y * w + x] = Math.sqrt(outR[x]);
  }
  return out;
}

/** Area, centroid, mean intensity, and bounding box per label. */
function regionTable(labels, w, h, intensity) {
  const rows = new Map();
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const id = labels[y * w + x];
      if (!id) continue;
      let r = rows.get(id);
      if (!r) rows.set(id, (r = { id, area: 0, sx: 0, sy: 0, si: 0, x0: x, y0: y, x1: x, y1: y }));
      r.area++;
      r.sx += x;
      r.sy += y;
      r.si += intensity ? intensity[y * w + x] : 0;
      r.x0 = Math.min(r.x0, x);
      r.x1 = Math.max(r.x1, x);
      r.y1 = y;
    }
  }
  return [...rows.values()].map((r) => ({
    id: r.id,
    area: r.area,
    x: r.sx / r.area,
    y: r.sy / r.area,
    mean: r.si / r.area,
    box: [r.x0, r.y0, r.x1, r.y1],
  }));
}

function quantile(values, q) {
  const s = Float64Array.from(values).sort();
  return s[Math.max(0, Math.min(s.length - 1, Math.round((s.length - 1) * q)))];
}

function pointInPolygon([x, y], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

async function loadBlot(path) {
  let bytes;
  if (path) bytes = readFileSync(path);
  else {
    const res = await fetch(BLOT.url, { headers: { 'user-agent': 'Mozilla/5.0' } });
    assert(res.ok, `blot download failed: HTTP ${res.status}`);
    bytes = Buffer.from(await res.arrayBuffer());
  }
  assert.equal(sha256(bytes), BLOT.sha256, 'blot SHA-256 mismatch');
  return new Uint8Array(bytes);
}

export async function generateCommercialData({ out, blot, visium, ai }) {
  mkdirSync(out, { recursive: true });
  const save = (name, arr) => writeFileSync(join(out, name), bytesOf(arr));
  const meta = {};

  // --- H-DAB tissue: similarity, wand, margin bands, stain separation -------------------------
  const hdab = rgbPlanes(await decodeSample('cmmi_ihc_hdab.png'));
  const { w: W, h: H } = hdab;
  save('hdab_rgb.u8', interleave(hdab.planes, W * H));
  const simClick = [300, 360];
  const grid = await extractPatchEmbeddingsWasm(hdab.planes, W, H, 16, true);
  const sim = await findSimilarTissueWasm(grid, [simClick], [], 24);
  save('hdab_heat.f32', Float32Array.from(sim.heatmap));

  const wandClick = [320, 410];
  const wand = await runSmartTissueWandWasm(hdab.planes, W, H, [wandClick], {
    tolerance: 2.4,
    edge_weight: 0.65,
    fill_holes: true,
    simplify_epsilon_px: 1.5,
  });
  const mask = await rasterizePolygonMaskWasm(wand.polygon, W, H);
  const outside = distanceTo((i) => mask[i], W, H);
  const inside = distanceTo((i) => !mask[i], W, H);
  save('hdab_sdf.f32', Float32Array.from(mask, (m, i) => (m ? -inside[i] : outside[i])));
  const margin = await computeTumorMarginBandsWasm(mask, W, H, null, MARGIN_EDGES_PX, []);

  const stains = await runHistologyDeconvolutionWasm({
    r: hdab.planes[0],
    g: hdab.planes[1],
    b: hdab.planes[2],
    width: W,
    height: H,
  });
  save('hdab_h_od.f32', Float32Array.from(stains.stain1Od));
  save('hdab_dab_od.f32', Float32Array.from(stains.stain2Od));
  meta.hdab = {
    w: W,
    h: H,
    simClick,
    wandClick,
    heatGrid: [grid.grid_cols, grid.grid_rows],
    topMatches: sim.top_matches?.length ?? 24,
    wandPolygon: wand.polygon,
    wandAreaPx: wand.area_px,
    marginEdgesPx: MARGIN_EDGES_PX,
    marginBands: margin.bands.length,
    marginCalibration: margin.calibration_status,
    hMax: quantile(stains.stain1Od, 0.995),
    dabMax: quantile(stains.stain2Od, 0.995),
  };

  // --- Real 16-bit Western blot: display window moves, measurement is taken from raw pixels ----
  const blotDec = await decodeBytesWasm(await loadBlot(blot), 'western_blot_16bit.tif');
  const bw = blotDec.summary.size_x;
  const bh = blotDec.summary.size_y;
  const blotRaw = Uint16Array.from(blotDec.planes[0].pixels);
  const signal = Float64Array.from(blotRaw, (v) => 65535 - v); // dark bands on a light membrane
  const dens = await runBlotDensitometryWasm(signal, bw, bh, {});
  const again = await runBlotDensitometryWasm(signal, bw, bh, {});
  assert.deepEqual(
    again.lanes.map((l) => l.total_integrated_area),
    dens.lanes.map((l) => l.total_integrated_area),
  );
  save('blot.u16', blotRaw);
  const first = dens.lanes[0];
  meta.blot = {
    w: bw,
    h: bh,
    lanes: dens.lanes.length,
    lane1: {
      area: Math.round(first.total_integrated_area),
      centerX: first.lane.initial_center_x,
      widthPx: first.lane.lane_width_px,
    },
  };

  // --- Built-in demo blot with real detector clipping for the HiLo check -----------------------
  const demo = await generateFixtureWasm('western_blot_dilution_v1');
  const dw = demo.summary.size_x;
  const dh = demo.summary.size_y;
  const demoPx = Uint16Array.from(demo.planes[0].pixels);
  const sat = await detectSaturationWasm(demo.planes[0].pixels, dw, dh, 16);
  const clipped = Uint8Array.from(demoPx, (v) => (v >= 65535 ? 1 : 0));
  const nClipped = clipped.reduce((a, b) => a + b, 0);
  assert.equal(nClipped, sat.saturated_pixel_count, 'clipped mask must match the engine count');
  save('demo_blot.u16', demoPx);
  save('demo_clip.u8', clipped);
  meta.demoBlot = { w: dw, h: dh, clipped: sat.saturated_pixel_count };

  // --- U2OS nuclei: segmentation, per-nucleus table, gate, denoise and SAM 2.1 layers ----------
  const u2 = await decodeSample('bbbc039_u2os_nuclei.tif');
  const uw = u2.summary.size_x;
  const uh = u2.summary.size_y;
  const uPix = Float64Array.from(u2.planes[0].pixels);
  const seg = await runSegmentationWasm(uPix, uw, uh, { min_area_px: 40 });
  save('u2os.u16', Uint16Array.from(uPix));
  save('u2os_labels.u16', Uint16Array.from(seg.nucleiLabels));
  const cells = regionTable(seg.nucleiLabels, uw, uh, uPix);
  const scale01 = (values) => {
    const lo = quantile(values, 0.01);
    const hi = quantile(values, 0.99);
    return values.map((v) => Math.max(0, Math.min(1, (v - lo) / (hi - lo))));
  };
  const ax = scale01(cells.map((c) => c.area));
  const ay = scale01(cells.map((c) => c.mean));
  cells.forEach((c, i) => {
    c.u = ax[i];
    c.v = ay[i];
    c.gated = pointInPolygon([c.u, c.v], LASSO);
  });
  assert.equal(cells.length, seg.objectCount);
  const aiMeta = JSON.parse(readFileSync(join(ai, 'ai_meta.json'), 'utf8'));
  assert.deepEqual([aiMeta.width, aiMeta.height], [uw, uh]);
  for (const f of ['noisy.f32', 'denoised.f32']) writeFileSync(join(out, f), readFileSync(join(ai, f)));
  const logitBytes = readFileSync(join(ai, 'sam_logits.f32'));
  const logits = new Float32Array(new Uint8Array(logitBytes).buffer);
  const [nm, lh, lw] = aiMeta.sam.shape;
  const samMask = await decodeSam2PromptWasm(logits, aiMeta.sam.scores, nm, lh, lw, uh, uw, {
    points: [{ x: aiMeta.sam.click[0], y: aiMeta.sam.click[1], positive: true }],
  });
  save('sam_mask.u8', Uint8Array.from(samMask.mask));
  meta.u2os = {
    w: uw,
    h: uh,
    lo: quantile(uPix, 0.02),
    hi: quantile(uPix, 0.996),
    count: seg.objectCount,
    cells,
    lasso: LASSO,
    gated: cells.filter((c) => c.gated).length,
    sam: { click: aiMeta.sam.click, iou: samMask.selected_iou, areaPx: samMask.area_px },
    denoiseBackend: aiMeta.denoise.backend,
  };

  // --- Colony plate ---------------------------------------------------------------------------
  const col = await decodeSample('nih_cell_colony.tif');
  const cw = col.summary.size_x;
  const ch = col.summary.size_y;
  const cPix = Float64Array.from(col.planes[0].pixels);
  const plate = await runColonyAssayWithMaskWasm({
    image: cPix,
    width: cw,
    height: ch,
  });
  const colonies = regionTable(plate.labels, cw, ch);
  assert.equal(colonies.length, plate.report.wells[0].colony_count);
  assert(Math.min(...colonies.map((c) => c.area)) >= COLONY_MIN_AREA_PX);
  save('colony.u8', Uint8Array.from(cPix));
  meta.colony = {
    w: cw,
    h: ch,
    count: colonies.length,
    minAreaPx: COLONY_MIN_AREA_PX,
    items: colonies.map(({ x, y, area }) => ({ x, y, area })),
  };

  // --- BBBC034 hiPSC confocal volume with Pixelogy 3D instance labels -------------------------
  const { nx, ny, nz } = aiMeta.volume;
  for (const f of ['volume_raw.u8', 'volume_occ.u8', 'volume_near.u8']) {
    const bytes = readFileSync(join(ai, f));
    assert.equal(bytes.length, nx * ny * nz);
    writeFileSync(join(out, f), bytes);
  }
  meta.volume = aiMeta.volume;

  // --- Visium: spots and raw UMI counts exactly as the Pixelogy reader returned them -----------
  const spots = JSON.parse(readFileSync(join(visium, 'spatial_visium_spots.json'), 'utf8'));
  writeFileSync(join(out, 'visium_he.png'), readFileSync(join(visium, 'spatial_visium_he.png')));
  meta.visium = spots;

  // --- Manuscript scan: eight real panels, one of them a constructed 90-degree copy -----------
  const P = 256;
  const bpae = rgbPlanes(await decodeSample('nih_fluorescent_cells.tif'));
  save('bpae_rgb.u8', interleave(bpae.planes, bpae.w * bpae.h));
  const luma = ({ w, planes: [r, g, b] }, ox, oy, size) =>
    Float64Array.from({ length: P * P }, (_, i) => {
      const x = ox + Math.floor((((i % P) + 0.5) * size) / P);
      const y = oy + Math.floor(((((i / P) | 0) + 0.5) * size) / P);
      const k = y * w + x;
      return 0.299 * r[k] + 0.587 * g[k] + 0.114 * b[k];
    });
  const gray = (px, w) => ({ w, planes: [px, px, px] });
  const cropB = [80, 80];
  const original = luma(gray(uPix, uw), ...cropB, P);
  const rotated = new Float64Array(P * P);
  for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) rotated[x * P + (P - 1 - y)] = original[y * P + x];
  const figure = [
    { id: 'a', src: 'bpae', at: [0, 0, 256] },
    { id: 'b', src: 'u2os', at: [...cropB, P] },
    { id: 'c', src: 'blot', at: [110, 150, 200] },
    { id: 'd', src: 'hdab', at: [220, 262, 220] },
    { id: 'e', src: 'u2os', at: [430, 250, P] },
    { id: 'f', src: 'bpae', at: [256, 256, 256] },
    { id: 'g', src: 'u2os', at: [...cropB, P], rotate: 90 },
    { id: 'h', src: 'hdab', at: [0, 262, 200] },
  ];
  const source = { bpae, hdab, u2os: gray(uPix, uw), blot: gray(Float64Array.from(blotRaw), bw) };
  const scan = await scanManuscriptPanelsWasm(
    figure.map((f) => ({
      panel_id: f.id,
      folder_group: f.id,
      width: P,
      height: P,
      pixels: Array.from(f.rotate ? rotated : luma(source[f.src], ...f.at)),
      check_splice_seams: false,
    })),
    { detect_splice_seams: false },
  );
  assert.equal(scan.matches.length, 1, 'only the constructed copy may match');
  const hit = JSON.stringify(scan.matches[0]);
  assert(/"b"/.test(hit) && /"g"/.test(hit), 'the match must be b and g');
  meta.scan = { w: bpae.w, h: bpae.h, figure, match: ['b', 'g'], engine: scan.matches[0] };

  // --- Local MCP server -----------------------------------------------------------------------
  const mcp = new PixelogyMcpServer({
    pixelogyHomeDir: join(out, 'mcp-home'),
    workspaceRoot: samples,
    privacyTier: 'metrics_only_redaction',
  });
  const call = async (id, name, args) => {
    const res = await mcp.handleMessage({
      jsonrpc: '2.0',
      id,
      method: 'tools/call',
      params: { name, arguments: args },
    });
    assert(!res?.result?.isError, `${name} failed`);
    return res.result.structuredContent;
  };
  const opened = await call(1, 'inspect_image', { filePath: join(samples, 'cmmi_ihc_hdab.png') });
  const found = await call(2, 'pixelogy_find_similar_tissue', {
    assetId: opened.assetId,
    positivePointsPx: [simClick],
    patchSize: 16,
  });
  assert.equal(found.privacyTier, 'metrics_only_redaction');
  assert.equal(found.pixelDataEmitted, false);
  meta.mcp = {
    tools: mcp.listTools().length,
    tool: 'pixelogy_find_similar_tissue',
    privacyTier: found.privacyTier,
    pixelDataEmitted: found.pixelDataEmitted,
    topMatches: found.similarity.topMatches.length,
  };

  writeFileSync(join(out, 'meta.json'), JSON.stringify(meta));
  return meta;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const { values } = parseArgs({
    options: {
      out: { type: 'string' },
      blot: { type: 'string' },
      visium: { type: 'string' },
      ai: { type: 'string' },
    },
  });
  for (const k of ['out', 'visium', 'ai']) assert(values[k], `--${k} is required`);
  for (const k of ['visium', 'ai']) assert(existsSync(values[k]), `missing ${k}: ${values[k]}`);
  const m = await generateCommercialData(values);
  console.log(
    JSON.stringify(
      {
        similarity: m.hdab.heatGrid,
        wandAreaPx: m.hdab.wandAreaPx,
        marginBands: [m.hdab.marginBands, m.hdab.marginCalibration],
        blotLane1: m.blot.lane1,
        clippedPx: m.demoBlot.clipped,
        nuclei: [m.u2os.count, 'gated', m.u2os.gated],
        sam: m.u2os.sam,
        colonies: m.colony.count,
        volume: m.volume,
        visiumSpots: m.visium.n_spots,
        scan: m.scan.engine,
        mcp: m.mcp,
      },
      null,
      1,
    ),
  );
}
