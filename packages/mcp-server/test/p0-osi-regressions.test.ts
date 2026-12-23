import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PRIVACY_PIXEL_REDACTED,
  PixelogyMcpServer,
  assertWorkspacePathAllowed,
  loadEffectivePrivacyPolicy,
  redactFilePath,
  renderAnnotatedPreviewPng,
  resetRedactionSession,
  scrubImageMetadataAllowlist,
  startMcpHttpServer,
  type HttpMcpServerHandle,
} from '../src/index.js';

const tempDirs: string[] = [];
const handles: HttpMcpServerHandle[] = [];

function makeTempDir(prefix = 'pixelogy-p0-osi-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

/** Write an uncompressed TIFF with configurable sampleFormat (1=uint, 2=int, 3=float) and bitsPerSample. */
function writeTiff(
  filePath: string,
  width: number,
  height: number,
  spp: number,
  bitsPerSample: number,
  sampleFormat: 1 | 2 | 3,
  dataBuf: Buffer,
  description?: string,
): void {
  const entries: Array<{ tag: number; type: number; count: number; value: number; extra?: Buffer }> = [
    { tag: 256, type: 4, count: 1, value: width },
    { tag: 257, type: 4, count: 1, value: height },
    { tag: 258, type: 3, count: spp, value: bitsPerSample },
    { tag: 259, type: 3, count: 1, value: 1 },
    { tag: 262, type: 3, count: 1, value: spp >= 3 ? 2 : 1 },
    { tag: 273, type: 4, count: 1, value: 0 }, // patched below
    { tag: 277, type: 3, count: 1, value: spp },
    { tag: 278, type: 4, count: 1, value: height },
    { tag: 279, type: 4, count: 1, value: dataBuf.length },
    { tag: 339, type: 3, count: spp, value: sampleFormat },
  ];
  if (description) {
    const descBuf = Buffer.from(`${description}\0`, 'ascii');
    entries.push({ tag: 270, type: 2, count: descBuf.length, value: 0, extra: descBuf });
  }
  entries.sort((a, b) => a.tag - b.tag);

  const ifdOffset = 8;
  const ifdBytes = 2 + entries.length * 12 + 4;
  let cursor = ifdOffset + ifdBytes;

  const extraChunks: Array<{ offset: number; buf: Buffer }> = [];
  for (const e of entries) {
    if (e.tag === 258 && spp > 2) {
      const bpsBuf = Buffer.alloc(spp * 2);
      for (let i = 0; i < spp; i += 1) bpsBuf.writeUInt16LE(bitsPerSample, i * 2);
      e.value = cursor;
      extraChunks.push({ offset: cursor, buf: bpsBuf });
      cursor += bpsBuf.length;
    } else if (e.tag === 339 && spp > 2) {
      const sfBuf = Buffer.alloc(spp * 2);
      for (let i = 0; i < spp; i += 1) sfBuf.writeUInt16LE(sampleFormat, i * 2);
      e.value = cursor;
      extraChunks.push({ offset: cursor, buf: sfBuf });
      cursor += sfBuf.length;
    } else if (e.extra && e.extra.length > 4) {
      e.value = cursor;
      extraChunks.push({ offset: cursor, buf: e.extra });
      cursor += e.extra.length;
    }
  }
  const pixelOffset = cursor;
  const stripEntry = entries.find((e) => e.tag === 273)!;
  stripEntry.value = pixelOffset;

  const totalLen = pixelOffset + dataBuf.length;
  const out = Buffer.alloc(totalLen);
  out.write('II', 0, 'ascii');
  out.writeUInt16LE(42, 2);
  out.writeUInt32LE(ifdOffset, 4);
  out.writeUInt16LE(entries.length, ifdOffset);

  let pos = ifdOffset + 2;
  for (const e of entries) {
    out.writeUInt16LE(e.tag, pos);
    out.writeUInt16LE(e.type, pos + 2);
    out.writeUInt32LE(e.count, pos + 4);
    if (e.extra && e.extra.length <= 4) {
      e.extra.copy(out, pos + 8);
    } else if (e.type === 3 && e.count === 1) {
      out.writeUInt16LE(e.value, pos + 8);
    } else if (e.type === 3 && e.count === 2) {
      out.writeUInt16LE(e.value, pos + 8);
      out.writeUInt16LE(e.value, pos + 10);
    } else {
      out.writeUInt32LE(e.value, pos + 8);
    }
    pos += 12;
  }
  out.writeUInt32LE(0, pos);
  for (const chunk of extraChunks) {
    chunk.buf.copy(out, chunk.offset);
  }
  dataBuf.copy(out, pixelOffset);
  fs.writeFileSync(filePath, out);
}

afterEach(async () => {
  while (handles.length > 0) {
    await handles.pop()!.close();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Pixelogy OSI Phase 0 P0 & OSI v2 Regression Suite (P0-PX-1 .. P0-PX-7)', () => {
  it('P0-PX-1: uncalibrated TIFF preserves um_per_px: null, calibrationSource: uncalibrated, refuses physical units, and triggers INT-006', async () => {
    const dir = makeTempDir();
    const home = makeTempDir();
    const tiffPath = path.join(dir, 'uncalibrated_nuclei.tif');
    const w = 32;
    const h = 32;
    const buf = Buffer.alloc(w * h * 2);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const inSpot = Math.hypot(x - 16, y - 16) <= 5;
        buf.writeUInt16LE(inSpot ? 40000 : 1000, (y * w + x) * 2);
      }
    }
    writeTiff(tiffPath, w, h, 1, 16, 1, buf);

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: dir,
    });
    const inspect = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'inspect_image', arguments: { filePath: tiffPath } },
    });
    const sc = (inspect!.result as { structuredContent: Record<string, unknown> }).structuredContent;
    expect(sc.um_per_px).toBeNull();
    expect(sc.pixelSizeUm).toBeNull();
    expect(sc.calibrationSource).toBe('uncalibrated');

    const assetId = String(sc.assetId);
    const seg = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'segment_cells', arguments: { assetId, nuclearChannelIndex: 0 } },
    });
    const segSc = (seg!.result as { structuredContent: Record<string, unknown> }).structuredContent;
    expect(segSc.um_per_px).toBeNull();
    expect((segSc.physicalMetrics as { status: string; um2: null; mm2: null }).status).toBe('refused');
    expect((segSc.physicalMetrics as { um2: null }).um2).toBeNull();
    expect((segSc.physicalMetrics as { mm2: null }).mm2).toBeNull();

    // Reviewer #2 audit must fire INT-006 because physical_size_x is null (never fabricated 1.0!)
    const audit = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'run_reviewer2_audit', arguments: { journalProfile: 'nature' } },
    });
    const findings = (
      audit!.result as { structuredContent: { findings: Array<{ rule_id: string }> } }
    ).structuredContent.findings;
    expect(findings.some((f) => f.rule_id === 'INT-006')).toBe(true);
  });

  it('P0-PX-2: typed metadata allowlist drops aperio.* & image_description, path redaction uses non-deterministic opaque handles, and symlinked/malformed desktop-runtime.json fails closed', () => {
    // 1. Typed metadata allowlist drops aperio.* and image_description while keeping safe technical keys
    const scrubbed = scrubImageMetadataAllowlist(
      {
        width: 1024,
        height: 768,
        bit_depth: 8,
        um_per_px: 0.25,
        channel_count: 3,
        wavelength_nm: 525,
        objective: '20x',
        'aperio.User': 'DR_SMITH',
        'aperio.Filename': 'Patient_MRN_9876543.svs',
        'aperio.ScanScope ID': 'SS9911',
        image_description: 'Aperio Image Library|User=DR_SMITH|Barcode=9876543',
        PatientName: 'Jane Doe',
        MRN: '9876543',
        sourcePath: '/hospital/pathology/MRN_9876543.svs',
      },
      true,
    );
    expect(scrubbed.width).toBe(1024);
    expect(scrubbed.um_per_px).toBe(0.25);
    expect(scrubbed.wavelength_nm).toBe(525);
    expect(scrubbed.objective).toBe('20x');
    expect(scrubbed['aperio.User']).toBeUndefined();
    expect(scrubbed['aperio.Filename']).toBeUndefined();
    expect(scrubbed.image_description).toBeUndefined();
    expect(scrubbed.PatientName).toBeUndefined();
    expect(scrubbed.MRN).toBeUndefined();
    expect(scrubbed.sourcePath).toBeUndefined();

    // 2. Opaque random per-session path handles (NOT deterministic SHA-256 of MRN!)
    resetRedactionSession();
    const mrnFile = '/hospital/slides/MRN_1234567.svs';
    const r1 = redactFilePath(mrnFile, true);
    const deterministicBaseHash = crypto
      .createHash('sha256')
      .update('MRN_1234567.svs')
      .digest('hex')
      .slice(0, 12);
    expect(r1).not.toContain(deterministicBaseHash);
    expect(r1).toMatch(/^redacted:\/\/[0-9a-f]{12}\/file_[0-9a-f]{12}\.svs$/);

    // Same session maps consistently, but rotating session changes the handle
    expect(redactFilePath(mrnFile, true)).toBe(r1);
    resetRedactionSession();
    const r2 = redactFilePath(mrnFile, true);
    expect(r2).not.toBe(r1);

    // 3. Symlinked or malformed desktop-runtime.json FAILS CLOSED to airgapped_local_only!
    const homeMal = makeTempDir();
    fs.writeFileSync(path.join(homeMal, 'desktop-runtime.json'), '{corrupted json');
    const pMal = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: homeMal,
      overrideTier: 'open_local_default',
      env: {},
    });
    expect(pMal.tier).toBe('airgapped_local_only');

    const homeSym = makeTempDir();
    const decoys = path.join(homeSym, 'decoy.json');
    fs.writeFileSync(decoys, JSON.stringify({ privacyMode: 'open_local_default' }));
    fs.symlinkSync(decoys, path.join(homeSym, 'desktop-runtime.json'));
    const pSym = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: homeSym,
      overrideTier: 'open_local_default',
      env: {},
    });
    expect(pSym.tier).toBe('airgapped_local_only');
  });

  it('P0-PX-3: empty default workspace (no demo preload), closed-schema UNKNOWN_ARGUMENT + did_you_mean, honest Methods text, native Float32/Int16 preservation, and honest assay refusals', async () => {
    const dir = makeTempDir();
    const home = makeTempDir();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: dir,
    });

    // 1. Default privacy tier is Summary-Only & workspace starts empty (no silent demo blot)
    expect(server.policy.tier).toBe('metrics_only_redaction');
    expect(server.state.assets.size).toBe(0);

    // Calling quantify_bands({}) fails with MISSING_ASSET_ID instead of analyzing a demo blot!
    const noAsset = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'quantify_bands', arguments: {} },
    });
    const noAssetRes = noAsset!.result as { isError: boolean; structuredContent: Record<string, unknown> };
    expect(noAssetRes.isError).toBe(true);
    expect(noAssetRes.structuredContent.code).toBe('MISSING_ASSET_ID');
    expect(noAssetRes.structuredContent.executed).toBe(false);

    // 2. Closed-schema rejects misspelled argument (`assetID` -> `did_you_mean: "assetId"`)
    const typo = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'quantify_bands', arguments: { assetID: 'fixture_western_blot_dilution_v1' } },
    });
    const typoRes = typo!.result as { isError: boolean; structuredContent: Record<string, unknown> };
    expect(typoRes.isError).toBe(true);
    expect(typoRes.structuredContent.code).toBe('UNKNOWN_ARGUMENT');
    expect(typoRes.structuredContent.executed).toBe(false);
    expect(typoRes.structuredContent.did_you_mean).toBe('assetId');

    // 3. Empty session generate_methods_text NEVER claims 11-rule Reviewer #2 audit ran!
    const methods = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'generate_methods_text', arguments: { journalProfile: 'nature' } },
    });
    const methodsSc = (methods!.result as { structuredContent: Record<string, unknown> }).structuredContent;
    expect(methodsSc.executedOperationsCount).toBe(0);
    expect(methodsSc.reviewer2AuditExecuted).toBe(false);
    expect(String(methodsSc.methodsText)).toContain('No Reviewer #2 integrity audit has been executed');
    expect(String(methodsSc.methodsText)).not.toContain('All quantitative panels underwent automated 11-rule');

    // 4. Native Float32 & Int16 planes preserved losslessly (no Uint16Array truncation!)
    const f32Path = path.join(dir, 'float_ratios.tif');
    const f32Vals = new Float32Array([0.125, 0.5, 1.75, 3.25]);
    writeTiff(f32Path, 2, 2, 1, 32, 3, Buffer.from(f32Vals.buffer));
    const f32Loaded = await server.state.registerImageFromFile(f32Path, dir);
    expect(f32Loaded.asset.dtype).toBe('float32');
    expect(f32Loaded.asset.planes[0]).toBeInstanceOf(Float32Array);
    expect(f32Loaded.asset.planes[0]![0]).toBeCloseTo(0.125, 6);
    expect(f32Loaded.asset.planes[0]![2]).toBeCloseTo(1.75, 6);

    const i16Path = path.join(dir, 'signed_ct.tif');
    const i16Vals = new Int16Array([-1000, -50, 0, 500]);
    writeTiff(i16Path, 2, 2, 1, 16, 2, Buffer.from(i16Vals.buffer));
    const i16Loaded = await server.state.registerImageFromFile(i16Path, dir);
    expect(i16Loaded.asset.dtype).toBe('int16');
    expect(i16Loaded.asset.planes[0]).toBeInstanceOf(Int16Array);
    expect(i16Loaded.asset.planes[0]![0]).toBe(-1000);

    // 5. Single-frame RGB photo MUST be refused for wound_healing (never fabricate 0/1/2h from RGB channels!)
    const rgbPath = path.join(dir, 'single_rgb_photo.tif');
    const rgbData = Buffer.alloc(16 * 16 * 3, 120);
    writeTiff(rgbPath, 16, 16, 3, 8, 1, rgbData);
    const rgbLoaded = await server.state.registerImageFromFile(rgbPath, dir);
    const fakeWound = await server.handleMessage({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: {
        name: 'quantify_assay',
        arguments: { assetId: rgbLoaded.asset.assetId, assayType: 'wound_healing' },
      },
    });
    const fakeWoundRes = fakeWound!.result as { isError: boolean; structuredContent: Record<string, unknown> };
    expect(fakeWoundRes.isError).toBe(true);
    expect(fakeWoundRes.structuredContent.status).toBe('refused');
    expect(fakeWoundRes.structuredContent.code).toBe('NO_VALIDATED_ENGINE');

    // 6. Colony assay without untreated control MUST NOT hardcode survivingFractionVsUntreated = 1.0!
    const colonyRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: {
        name: 'quantify_assay',
        arguments: { assetId: rgbLoaded.asset.assetId, assayType: 'colony', seededCells: 100 },
      },
    });
    const colonySc = (colonyRes!.result as { structuredContent: Record<string, unknown> }).structuredContent;
    expect(colonySc.survivingFractionVsUntreated).toBeNull();
    expect(colonySc.survivingFractionStatus).toBe('refused');

    // 7. Hash-bound <=512px thumbnail approval under Summary-Only works for approved SHA-256 only
    const blotLoad = await server.handleMessage({
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'western_blot_dilution_v1' } },
    });
    const blotSc = (blotLoad!.result as { structuredContent: { assetId: string; sha256: string } })
      .structuredContent;
    // Blocked by default under Summary-Only
    const deniedThumb = await server.handleMessage({
      jsonrpc: '2.0',
      id: 7,
      method: 'tools/call',
      params: { name: 'render_preview_png', arguments: { assetId: blotSc.assetId, maxDim: 512 } },
    });
    expect((deniedThumb!.result as { structuredContent: { code: string } }).structuredContent.code).toBe(
      PRIVACY_PIXEL_REDACTED,
    );
    // Approve this exact image hash -> <=512px allowed, >512px still refused!
    server.approveThumbnailForImage(blotSc.sha256);
    const allowedThumb = await server.handleMessage({
      jsonrpc: '2.0',
      id: 8,
      method: 'tools/call',
      params: { name: 'render_preview_png', arguments: { assetId: blotSc.assetId, maxDim: 512 } },
    });
    expect((allowedThumb!.result as { isError?: boolean }).isError).toBeUndefined();
    const oversizedThumb = await server.handleMessage({
      jsonrpc: '2.0',
      id: 9,
      method: 'tools/call',
      params: { name: 'render_preview_png', arguments: { assetId: blotSc.assetId, maxDim: 1024 } },
    });
    expect((oversizedThumb!.result as { isError: boolean }).isError).toBe(true);
  });

  it('P0-PX-6: png.ts computes nice-number physical scale bars from umPerExportedPx and omits fake bars when uncalibrated', () => {
    const pixels = new Uint16Array(1024 * 512).fill(12000);
    const calPreview = renderAnnotatedPreviewPng({
      width: 1024,
      height: 512,
      pixels,
      detectorCeiling: 65535,
      maxDim: 512,
      umPerPx: 0.5,
    });
    // Downsized 1024 -> 512 (scale = 0.5), so 1 exported px = 1.0 um!
    expect(calPreview.scaleFactor).toBeCloseTo(0.5, 4);
    expect(calPreview.umPerPx).toBe(0.5);
    expect(calPreview.umPerExportedPx).toBeCloseTo(1.0, 4);
    expect(calPreview.contentRect).toEqual({ x: 0, y: 0, width: 512, height: 256 });
    expect(calPreview.scaleBar.status).toBe('measured');
    if (calPreview.scaleBar.status === 'measured') {
      expect([50, 100, 200]).toContain(calPreview.scaleBar.lengthUm);
      expect(calPreview.scaleBar.lengthPx).toBeCloseTo(calPreview.scaleBar.lengthUm / calPreview.umPerExportedPx!, 0);
    }

    const uncalPreview = renderAnnotatedPreviewPng({
      width: 1024,
      height: 512,
      pixels,
      detectorCeiling: 65535,
      maxDim: 512,
      umPerPx: null,
    });
    expect(uncalPreview.umPerPx).toBeNull();
    expect(uncalPreview.umPerExportedPx).toBeNull();
    expect(uncalPreview.scaleBar).toEqual({ status: 'refused', reason: 'uncalibrated_image' });
  });

  it('P0-PX-7: rotates MCP bearer token per launch (0600) and requires explicit bounded workspaceRoot', async () => {
    const home = makeTempDir();
    const h1 = await startMcpHttpServer({ pixelogyHomeDir: home, port: 0 });
    const token1 = h1.token;
    await h1.close();

    const h2 = await startMcpHttpServer({ pixelogyHomeDir: home, port: 0 });
    handles.push(h2);
    const token2 = h2.token;

    // Token MUST rotate across launches (preventing post-crash reuse!)
    expect(token2).not.toBe(token1);
    expect(fs.readFileSync(h2.tokenPath, 'utf8').trim()).toBe(token2);

    // Mandatory workspaceRoot enforcement (rejects undefined, '/', and '$HOME')
    expect(() => assertWorkspacePathAllowed('/tmp/a.tif', undefined)).toThrow(
      /WORKSPACE_ROOT_REQUIRED/,
    );
    expect(() => assertWorkspacePathAllowed('/tmp/a.tif', '/')).toThrow(
      /WORKSPACE_BOUNDARY_VIOLATION/,
    );
    expect(() => assertWorkspacePathAllowed(path.join(os.homedir(), 'a.tif'), os.homedir())).toThrow(
      /WORKSPACE_BOUNDARY_VIOLATION/,
    );
  });
});
