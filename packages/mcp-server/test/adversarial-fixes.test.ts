import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PRIVACY_PIXEL_REDACTED,
  PixelogyMcpServer,
  ensureMcpToken,
  executeAiCliBridgeRequest,
  getAiCliBridgeStatus,
  loadEffectivePrivacyPolicy,
  redactFilePath,
  sanitizeErrorMessage,
  sniffFormatPath,
  type CliCommandRunParams,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-adv-mcp-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

/** Write an uncompressed 16-bit grayscale little-endian baseline TIFF cleanly in pure Node. */
function writeGrayscale16Tiff(
  filePath: string,
  width: number,
  height: number,
  pixels: Uint16Array,
): void {
  const numEntries = 9;
  const ifdOffset = 8;
  const pixelOffset = ifdOffset + 2 + numEntries * 12 + 4;
  const byteLen = pixelOffset + pixels.length * 2;
  const buf = Buffer.alloc(byteLen);

  buf.write('II', 0, 'ascii');
  buf.writeUInt16LE(42, 2);
  buf.writeUInt32LE(ifdOffset, 4);

  let pos = ifdOffset;
  buf.writeUInt16LE(numEntries, pos);
  pos += 2;

  const writeEntry = (tag: number, type: number, count: number, value: number) => {
    buf.writeUInt16LE(tag, pos);
    buf.writeUInt16LE(type, pos + 2);
    buf.writeUInt32LE(count, pos + 4);
    if (type === 3 && count === 1) {
      buf.writeUInt16LE(value, pos + 8);
    } else {
      buf.writeUInt32LE(value, pos + 8);
    }
    pos += 12;
  };

  writeEntry(256, 4, 1, width);
  writeEntry(257, 4, 1, height);
  writeEntry(258, 3, 1, 16);
  writeEntry(259, 3, 1, 1);
  writeEntry(262, 3, 1, 1);
  writeEntry(273, 4, 1, pixelOffset);
  writeEntry(277, 3, 1, 1);
  writeEntry(278, 4, 1, height);
  writeEntry(279, 4, 1, pixels.length * 2);
  buf.writeUInt32LE(0, pos);

  for (let i = 0; i < pixels.length; i += 1) {
    buf.writeUInt16LE(pixels[i]!, pixelOffset + i * 2);
  }
  fs.writeFileSync(filePath, buf);
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('@pixelogy/mcp-server adversarial regression suite (Findings 1, 5, 6, 7, 9)', () => {
  it('Finding 1: decodes real 16-bit TIFF pixels (preserving 65535 saturation for INT-001) and fails cleanly on corrupt files', async () => {
    const dir = makeTempDir();
    const home = makeTempDir();
    const satPath = path.join(dir, 'saturated_blot.tif');

    // 16x16 = 256 pixels, 20 saturated pixels at 65535 (7.8% > 0.5% INT-001 ceiling)
    const pixels = new Uint16Array(16 * 16).fill(1200);
    for (let i = 0; i < 20; i += 1) {
      pixels[i] = 65535;
    }
    writeGrayscale16Tiff(satPath, 16, 16, pixels);

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: dir,
      privacyTier: 'open_local_default',
    });
    const inspectResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'inspect_image', arguments: { filePath: satPath } },
    });
    const inspectRes = inspectResp!.result as {
      isError?: boolean;
      structuredContent: {
        assetId: string;
        dimensions: { X: number; Y: number };
        histograms: Array<{ max: number; min: number; saturatedPixels: number }>;
      };
    };
    expect(inspectRes.isError).toBeUndefined();
    expect(inspectRes.structuredContent.dimensions.X).toBe(16);
    expect(inspectRes.structuredContent.dimensions.Y).toBe(16);
    expect(inspectRes.structuredContent.histograms[0]!.max).toBe(65535);
    expect(inspectRes.structuredContent.histograms[0]!.min).toBe(1200);
    expect(inspectRes.structuredContent.histograms[0]!.saturatedPixels).toBe(20);

    // Run Reviewer #2 audit -> must fire INT-001 for the loaded real saturated TIFF
    const auditResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'run_reviewer2_audit', arguments: { journalProfile: 'jbc' } },
    });
    const findings = (
      auditResp!.result as { structuredContent: { findings: Array<{ rule_id: string; target_id: string }> } }
    ).structuredContent.findings;
    expect(
      findings.some(
        (f) => f.rule_id === 'INT-001' && f.target_id === inspectRes.structuredContent.assetId,
      ),
    ).toBe(true);

    // Corrupt/truncated TIFF must fail cleanly instead of fabricating PRNG noise
    const corruptPath = path.join(dir, 'corrupt.tif');
    const corruptBuf = Buffer.alloc(16);
    corruptBuf.write('II', 0, 'ascii');
    corruptBuf.writeUInt16LE(42, 2);
    corruptBuf.writeUInt32LE(8, 4);
    fs.writeFileSync(corruptPath, corruptBuf);

    const corruptResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'inspect_image', arguments: { filePath: corruptPath } },
    });
    expect((corruptResp!.result as { isError?: boolean }).isError).toBe(true);
  });

  it('Finding 5: hashes basenames, scrubs HPC paths, sanitizes protocol errors, pins Tier-1 OLLAMA_HOST, scrubs cloud prompts, and scrubs spliceOnly reports', async () => {
    // 1. Basename PHI scrubbing in redactFilePath (extension only preserved)
    const redacted = redactFilePath('/scratch/clinical/Patient_JaneDoe_MRN123.tif', true);
    expect(redacted).toMatch(/^redacted:\/\/[0-9a-f]{12}\/file_[0-9a-f]{12}\.tif$/);
    expect(redacted).not.toContain('JaneDoe');
    expect(redacted).not.toContain('MRN123');
    expect(redacted).not.toContain('/scratch/');

    // 2. Broadened HPC/POSIX path redaction in sanitizeErrorMessage
    for (const root of ['/scratch', '/work', '/projects', '/gpfs', '/lustre', '/nfs', '/storage']) {
      const msg = sanitizeErrorMessage(`Failed reading ${root}/lab/Patient_Secret.tif now`, true);
      expect(msg).not.toContain(root);
      expect(msg).not.toContain('Patient_Secret');
      expect(msg).toContain('redacted://');
    }

    // 3. protocol.ts catch sanitizes error message under metrics_only_redaction
    const home = makeTempDir();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'metrics_only_redaction',
    });
    const badRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'resources/read',
      params: { uri: 'bioimg://unknown/scratch/patient_smith/secret.tif' },
    });
    expect(badRes!.error).toBeDefined();
    expect(badRes!.error!.message).not.toContain('/scratch/patient_smith');
    expect(badRes!.error!.message).not.toContain('secret.tif');

    // 4. getAiCliBridgeStatus redacts binaryPath when scrubPhiMetadata is true
    const policyTier1 = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: home,
      overrideTier: 'metrics_only_redaction',
      env: {},
    });
    const status = getAiCliBridgeStatus(
      policyTier1,
      (cli) => ({ installed: true, binaryPath: `/home/drsmith/.local/bin/${cli}`, version: '1.0' }),
      () => 'likely_signed_in',
    );
    for (const entry of status.clis) {
      expect(entry.binaryPath).toMatch(/^redacted:\/\//);
      expect(entry.binaryPath).not.toContain('drsmith');
    }

    // 5. executeAiCliBridgeRequest pins OLLAMA_HOST under Tier 1 AND scrubs prompt/systemPrompt/metrics_json for cloud CLIs
    const captured: CliCommandRunParams[] = [];
    const probe = (cli: string) => ({
      installed: true,
      binaryPath: `/usr/local/bin/${cli}`,
      version: '1.0',
    });
    const runner = async (params: CliCommandRunParams) => {
      captured.push(params);
      return { exitCode: 0, stdout: '{"ok":true}', stderr: '' };
    };

    const ollamaRes = await executeAiCliBridgeRequest(
      { cli: 'ollama', prompt: 'Summarize counts' },
      { policy: policyTier1, audit: server.audit, probe, runner },
    );
    expect(ollamaRes.ok).toBe(true);
    expect(captured[0]!.env?.OLLAMA_HOST).toBe('http://127.0.0.1:11434');

    const claudeRes = await executeAiCliBridgeRequest(
      {
        cli: 'claude',
        systemPrompt: 'Analyze file /gpfs/lab/Patient_JohnDoe.tif',
        prompt: 'Check bands in /scratch/clinic/MRN999_blot.tif',
        attachments: [
          {
            type: 'metrics_json',
            filename: '/scratch/clinic/Patient_JohnDoe_metrics.json',
            data: JSON.stringify({
              PatientName: 'John Doe',
              MRN: '999888',
              sourcePath: '/work/clinic/JohnDoe.tif',
              foldChange: 2.3,
            }),
          },
        ],
      },
      { policy: policyTier1, audit: server.audit, probe, runner },
    );
    expect(claudeRes.ok).toBe(true);
    const sentStdin = captured[1]!.stdin;
    expect(sentStdin).not.toContain('JohnDoe');
    expect(sentStdin).not.toContain('John Doe');
    expect(sentStdin).not.toContain('999888');
    expect(sentStdin).not.toContain('/gpfs/lab');
    expect(sentStdin).not.toContain('/scratch/clinic');
    expect(sentStdin).not.toContain('/work/clinic');
    expect(sentStdin).toContain('[REDACTED_PHI]');
    expect(sentStdin).toContain('"foldChange":2.3');

    // 6. pixelogy_scan_manuscript spliceOnly: true scrubs metadata/paths
    const panel = new Array<number>(32 * 32).fill(500);
    const spliceResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'pixelogy_scan_manuscript',
        arguments: {
          spliceOnly: true,
          panels: [
            {
              panel_id: '/scratch/patient/JaneDoe_blot.tif',
              width: 32,
              height: 32,
              pixels: panel,
            },
          ],
        },
      },
    });
    const spliceText = JSON.stringify(spliceResp!.result);
    expect(spliceText).not.toContain('JaneDoe');
    expect(spliceText).not.toContain('/scratch/patient');
  });

  it('Finding 6: enforces workspaceRoot containment (including symlinks) and rejects /dev/zero device nodes', async () => {
    const rootDir = makeTempDir('pixelogy-ws-root-');
    const outsideDir = makeTempDir('pixelogy-ws-out-');
    const home = makeTempDir('pixelogy-ws-home-');

    const insideTiff = path.join(rootDir, 'inside.tif');
    const outsideTiff = path.join(outsideDir, 'secret.tif');
    const pixels = new Uint16Array(8 * 8).fill(500);
    writeGrayscale16Tiff(insideTiff, 8, 8, pixels);
    writeGrayscale16Tiff(outsideTiff, 8, 8, pixels);

    const escapeLink = path.join(rootDir, 'escape.tif');
    fs.symlinkSync(outsideTiff, escapeLink);

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: rootDir,
    });

    // Inside workspaceRoot -> allowed
    const okSniff = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'sniff_format', arguments: { filePath: insideTiff } },
    });
    expect((okSniff!.result as { isError?: boolean }).isError).toBeUndefined();

    // Outside workspaceRoot -> blocked
    const outsideSniff = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'sniff_format', arguments: { filePath: outsideTiff } },
    });
    expect((outsideSniff!.result as { isError?: boolean }).isError).toBe(true);
    expect(JSON.stringify(outsideSniff!.result)).toContain('WORKSPACE_BOUNDARY_VIOLATION');

    // Symlink inside workspaceRoot pointing outside -> blocked on inspect_image and V2 filePath tools
    const symInspect = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'inspect_image', arguments: { filePath: escapeLink } },
    });
    expect((symInspect!.result as { isError?: boolean }).isError).toBe(true);
    expect(JSON.stringify(symInspect!.result)).toContain('WORKSPACE_BOUNDARY_VIOLATION');

    const symV2 = await server.handleMessage({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'pixelogy_deconvolve', arguments: { filePath: escapeLink } },
    });
    expect((symV2!.result as { isError?: boolean }).isError).toBe(true);
    expect(JSON.stringify(symV2!.result)).toContain('WORKSPACE_BOUNDARY_VIOLATION');

    // /dev/zero must be rejected immediately (stat.isFile() check when inside root, OR WORKSPACE_ROOT_REQUIRED when unconfined!)
    if (fs.existsSync('/dev/zero')) {
      expect(() => sniffFormatPath('/dev/zero', '/dev')).toThrow(/non-regular/i);
      const unconfined = new PixelogyMcpServer({ pixelogyHomeDir: home });
      const devZeroInspect = await unconfined.handleMessage({
        jsonrpc: '2.0',
        id: 5,
        method: 'tools/call',
        params: { name: 'inspect_image', arguments: { filePath: '/dev/zero' } },
      });
      expect((devZeroInspect!.result as { isError?: boolean }).isError).toBe(true);
      expect(JSON.stringify(devZeroInspect!.result)).toMatch(/WORKSPACE_ROOT_REQUIRED|non-regular/i);

      const devZeroV2 = await unconfined.handleMessage({
        jsonrpc: '2.0',
        id: 6,
        method: 'tools/call',
        params: { name: 'pixelogy_deconvolve', arguments: { filePath: '/dev/zero' } },
      });
      expect((devZeroV2!.result as { isError?: boolean }).isError).toBe(true);
      expect(JSON.stringify(devZeroV2!.result)).toMatch(/WORKSPACE_ROOT_REQUIRED|non-regular/i);
    }
  });

  it('Finding 7: validates rawArgs, rejects fake/invalid assays, enforces locked-group & LUT enum, and fixes V2 assetId/filePath dispatch + schemas', async () => {
    const home = makeTempDir();
    const singleDir = makeTempDir('pixelogy-1ch-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: singleDir,
      privacyTier: 'open_local_default',
    });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    const assayFx = await callTool('load_fixture', { fixtureId: 'assays_colony_wound_v1' });
    const assayAssetId = String(assayFx.structuredContent.assetId);

    // 1. Missing/wrong-type args return structured INVALID_TOOL_ARGUMENTS errors (not uncaught TypeErrors)
    const badMw = await callTool('calibrate_mw', { ladderPositionsPx: 'not-array' });
    expect(badMw.isError).toBe(true);
    expect(badMw.structuredContent.error).toBe('INVALID_TOOL_ARGUMENTS');

    const badNorm = await callTool('normalize_blot', {});
    expect(badNorm.isError).toBe(true);
    expect(badNorm.structuredContent.error).toBe('INVALID_TOOL_ARGUMENTS');

    const badSig = await callTool('handoff_sigcurve', {
      studyTitle: 'S',
      yTitle: 'Y',
      replicates: 'bad',
    });
    expect(badSig.isError).toBe(true);
    expect(badSig.structuredContent.error).toBe('INVALID_TOOL_ARGUMENTS');

    // 2. quantify_assay rejects invalid/missing assayType & computes real plane-based wound_healing / spheroid metrics
    const badAssay = await callTool('quantify_assay', { assetId: assayAssetId, assayType: 'bogus_assay' });
    expect(badAssay.isError).toBe(true);

    const wound = await callTool('quantify_assay', { assetId: assayAssetId, assayType: 'wound_healing' });
    expect(wound.isError).toBeUndefined();
    expect(wound.structuredContent.woundClosurePct).not.toEqual([0, 24.5, 49.8, 72.1]);
    expect(typeof wound.structuredContent.woundAreaUm2).toBe('number');

    const spheroid = await callTool('quantify_assay', { assetId: assayAssetId, assayType: 'spheroid' });
    expect(spheroid.isError).toBeUndefined();
    expect(spheroid.structuredContent.circularity).not.toBe(0.89);

    // 3. set_display_lut rejects jet/rainbow AND enforces locked_contrast on ANY group
    const jetRes = await callTool('set_display_lut', {
      displayGroupId: 'interactive_preview_group',
      lut: 'jet',
    });
    expect(jetRes.isError).toBe(true);

    server.state.displayGroups.set('custom_locked_group', {
      group_id: 'custom_locked_group',
      name: 'Custom Locked Experiment Group',
      locked_contrast: true,
      channel_settings: {
        Ch0: { min: 0, max: 65535, gamma: 1.0, invert: false, lut: 'grayscale', visible: true },
      },
    });
    const customLocked = await callTool('set_display_lut', {
      displayGroupId: 'custom_locked_group',
      lut: 'viridis',
    });
    expect(customLocked.isError).toBeUndefined();
    expect(customLocked.structuredContent.status).toBe('proposed');
    expect(customLocked.structuredContent.requiresHumanSignOff).toBe(true);

    // 4. V2 handlers decode assetId cleanly without failing with `Expected positive integer for "width"`
    await callTool('load_fixture', { fixtureId: 'confocal_4ch_3d_v1' });
    const confocalId = server.state.activeAssetId!;

    for (const [tool, assay] of [
      ['pixelogy_cellbio_analyze', 'fish'],
      ['pixelogy_molbio_analyze', 'dige'],
      ['pixelogy_microbio_analyze', 'colony_gfp'],
      ['pixelogy_microbio_analyze', 'elispot'],
      ['pixelogy_microbio_analyze', 'organoid'],
      ['pixelogy_em_analyze', 'mitochondria'],
      ['pixelogy_em_analyze', 'myelin_gratio'],
    ] as const) {
      const res = await callTool(tool, { assay, assetId: confocalId });
      expect(res.isError, `${tool} (${assay}) failed: ${JSON.stringify(res.structuredContent)}`).toBeUndefined();
    }

    // Multi-frame V2 tools succeed on >=4-plane assets and give clear domain errors on 1-plane TIFFs
    const flim4ch = await callTool('pixelogy_biophysics_analyze', {
      assay: 'flim_phasor',
      assetId: confocalId,
    });
    expect(flim4ch.isError).toBeUndefined();

    const beat3ch = await callTool('pixelogy_physiology_analyze', {
      assay: 'beat_kinetics',
      assetId: confocalId,
    });
    expect(beat3ch.isError).toBeUndefined();

    const singleTiff = path.join(singleDir, 'single.tif');
    writeGrayscale16Tiff(singleTiff, 16, 16, new Uint16Array(16 * 16).fill(500));

    const flimSingle = await callTool('pixelogy_biophysics_analyze', {
      assay: 'flim_phasor',
      filePath: singleTiff,
    });
    expect(flimSingle.isError).toBe(true);
    expect(String(flimSingle.structuredContent.message)).toContain('time-bin');
    expect(String(flimSingle.structuredContent.message)).not.toContain('Expected positive integer');

    const beatSingle = await callTool('pixelogy_physiology_analyze', {
      assay: 'beat_kinetics',
      filePath: singleTiff,
    });
    expect(beatSingle.isError).toBe(true);
    expect(String(beatSingle.structuredContent.message)).toContain('multi-frame');

    const frapSingle = await callTool('pixelogy_cellbio_analyze', {
      assay: 'frap_traces',
      filePath: singleTiff,
    });
    expect(frapSingle.isError).toBe(true);
    expect(String(frapSingle.structuredContent.message)).toContain('frames');

    // 5. All 28 V2+V3 pixelogy_* tools declare includePreviewPng & includeRawPixels and hard-block includeRawPixels under Tier 1
    const v2Tools = server.listTools().filter((t) => t.name.startsWith('pixelogy_'));
    expect(v2Tools.length).toBe(28);
    for (const t of v2Tools) {
      expect(t.inputSchema.properties).toHaveProperty('includePreviewPng');
      expect(t.inputSchema.properties).toHaveProperty('includeRawPixels');
    }

    const metricsServer = new PixelogyMcpServer({
      pixelogyHomeDir: makeTempDir(),
      privacyTier: 'metrics_only_redaction',
    });
    const blockedRaw = await metricsServer.handleMessage({
      jsonrpc: '2.0',
      id: 99,
      method: 'tools/call',
      params: {
        name: 'pixelogy_vesselness',
        arguments: { includeRawPixels: true },
      },
    });
    const blockedRes = blockedRaw!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    expect(blockedRes.isError).toBe(true);
    expect(blockedRes.structuredContent.code).toBe(PRIVACY_PIXEL_REDACTED);
  });

  it('Finding 9: bin.ts supports --help/-h and --flag=value with contract exit codes, and ensureMcpToken rejects symlinks', () => {
    const binPath = path.resolve(import.meta.dirname, '../src/bin.ts');
    const tsxBin = path.resolve(import.meta.dirname, '../../../node_modules/.bin/tsx');

    const helpRes = spawnSync(tsxBin, [binPath, '--help'], { encoding: 'utf8', timeout: 10_000 });
    expect(helpRes.status).toBe(0);
    expect(helpRes.stdout).toContain('Usage:');
    expect(helpRes.stdout).toContain('--privacy');

    const shortHelp = spawnSync(tsxBin, [binPath, '-h'], { encoding: 'utf8', timeout: 10_000 });
    expect(shortHelp.status).toBe(0);

    const eqBadPrivacy = spawnSync(tsxBin, [binPath, 'stdio', '--privacy=bogus_value'], {
      encoding: 'utf8',
      timeout: 10_000,
    });
    expect(eqBadPrivacy.status).toBe(2);
    expect(eqBadPrivacy.stderr).toContain('Invalid or missing --privacy');

    const eqBadPort = spawnSync(tsxBin, [binPath, 'http', '--port=99999'], {
      encoding: 'utf8',
      timeout: 10_000,
    });
    expect(eqBadPort.status).toBe(2);

    // ensureMcpToken rejects symlinks
    const home = makeTempDir();
    const targetFile = path.join(home, 'target-secret.txt');
    fs.writeFileSync(targetFile, 'a'.repeat(64));
    fs.symlinkSync(targetFile, path.join(home, 'mcp-token'));
    expect(() => ensureMcpToken(home)).toThrow(/symlink/i);
  });
});
