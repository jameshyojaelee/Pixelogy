import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PixelogyMcpServer,
  computeChannelHistogram,
  executeAiCliBridgeRequest,
  loadEffectivePrivacyPolicy,
  writeDesktopRuntimeFile,
  type LoadedImageAsset,
  type MetrologyQc,
} from '../src/index.js';
import { McpAuditLogger } from '../src/audit.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-loop6-mcp-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Loop 6 MCP security, recursive schema validation, numerical rigor, WSI guard & metrologyQc', () => {
  it('enforces recursive closed-schema unknown-key rejection, validates arrays >64 items, and refuses unknown assetId even with starter fixture preloaded', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: wsDir,
      preloadStarterFixture: true,
    });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Nested unknown key in V1 handoff_sigcurve.replicates[0]
    const nestedV1 = await callTool('handoff_sigcurve', {
      studyTitle: 'S',
      yTitle: 'Y',
      replicates: [
        { donor: 'D1', condition: 'Ctrl', value: 1.0, donorIdTypo: 'X' },
        { donor: 'D2', condition: 'Drug', value: 2.0 },
      ],
    });
    expect(nestedV1.isError).toBe(true);
    expect(nestedV1.structuredContent.code).toBe('UNKNOWN_ARGUMENT');
    expect(nestedV1.structuredContent.unknownKeys).toEqual(['replicates[0].donorIdTypo']);

    // 2. Nested unknown key in V2 pixelogy_pathology_analyze.params & pixelogy_scan_manuscript.panels[0]
    const nestedV2 = await callTool('pixelogy_pathology_analyze', {
      assay: 'ihc',
      params: { mode: 'ki67', typoThreshold: 0.2 },
    });
    expect(nestedV2.isError).toBe(true);
    expect(nestedV2.structuredContent.code).toBe('UNKNOWN_ARGUMENT');
    expect(nestedV2.structuredContent.unknownKeys).toEqual(['params.typoThreshold']);

    const nestedScan = await callTool('pixelogy_scan_manuscript', {
      panels: [{ panel_id: 'p1', file_path: 'wrong_snake_case.tif' }],
    });
    expect(nestedScan.isError).toBe(true);
    expect(nestedScan.structuredContent.code).toBe('UNKNOWN_ARGUMENT');

    // 3. Array validation beyond 64 items (invalid item at index 68 of 70-item array)
    const reps70 = Array.from({ length: 70 }, (_, idx) =>
      idx === 68
        ? { donor: `D${idx}`, condition: 'Ctrl', value: 'not-a-number' }
        : { donor: `D${idx}`, condition: idx % 2 === 0 ? 'Ctrl' : 'Drug', value: idx + 1 },
    );
    const over64 = await callTool('handoff_sigcurve', {
      studyTitle: '96-well check',
      yTitle: 'OD',
      replicates: reps70,
    });
    expect(over64.isError).toBe(true);
    expect(over64.structuredContent.code).toBe('INVALID_TOOL_ARGUMENTS');
    expect(JSON.stringify(over64.structuredContent.issues)).toContain('replicates[68].value');

    // 4. Unknown explicit assetId MUST throw ASSET_NOT_FOUND (never falling back to preloaded demo blot!)
    for (const [toolName, extraArgs] of [
      ['quantify_bands', { assetId: 'nonexistent_asset_xyz' }],
      ['pixelogy_vesselness', { assetId: 'nonexistent_asset_xyz' }],
      ['pixelogy_molbio_analyze', { assay: 'hill_fit', assetId: 'nonexistent_asset_xyz', concentrationsNm: [1, 10], boundFractions: [0.2, 0.8] }],
    ] as const) {
      const badAsset = await callTool(toolName, extraArgs);
      expect(badAsset.isError).toBe(true);
      expect(badAsset.structuredContent.code).toBe('ASSET_NOT_FOUND');
    }
  });

  it('refuses symlinks in desktop-runtime.json, privacy-policy.json, and .pixelogy-artifacts, and scrubs secrets in AI CLI bridge', async () => {
    const homeDir = makeTempDir();
    const wsDir = makeTempDir();
    const victimDir = makeTempDir();

    // 1. Symlinked desktop-runtime.json rejected by writeDesktopRuntimeFile
    const victimRuntime = path.join(victimDir, 'victim-runtime.json');
    fs.writeFileSync(victimRuntime, 'ORIGINAL');
    fs.symlinkSync(victimRuntime, path.join(homeDir, 'desktop-runtime.json'));
    expect(() =>
      writeDesktopRuntimeFile({
        pixelogyHomeDir: homeDir,
        port: 47851,
        token: 'a'.repeat(64),
        privacyMode: 'metrics_only_redaction',
      }),
    ).toThrow(/SYMLINK_REFUSED/);
    expect(fs.readFileSync(victimRuntime, 'utf8')).toBe('ORIGINAL');
    fs.unlinkSync(path.join(homeDir, 'desktop-runtime.json'));

    // 2. Symlinked privacy-policy.json rejected by loadEffectivePrivacyPolicy
    const decoyPolicy = path.join(victimDir, 'decoy-policy.json');
    fs.writeFileSync(decoyPolicy, JSON.stringify({ tier: 'open_local_default' }));
    fs.symlinkSync(decoyPolicy, path.join(homeDir, 'privacy-policy.json'));
    expect(() => loadEffectivePrivacyPolicy({ pixelogyHomeDir: homeDir, env: {} })).toThrow(
      /SYMLINK_REFUSED/,
    );
    fs.unlinkSync(path.join(homeDir, 'privacy-policy.json'));

    // 3. Regular desktop-runtime.json created with 0600 mode
    const { runtimePath } = writeDesktopRuntimeFile({
      pixelogyHomeDir: homeDir,
      port: 47851,
      token: 'b'.repeat(64),
      privacyMode: 'metrics_only_redaction',
    });
    if (process.platform !== 'win32') {
      expect(fs.statSync(runtimePath).mode & 0o777).toBe(0o600);
    }

    // 4. Symlinked .pixelogy-artifacts rejected during large table artifact write
    fs.symlinkSync(victimDir, path.join(wsDir, '.pixelogy-artifacts'));
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });
    // Inject a 64x64 synthetic puncta image with >200 bright spots to trigger writeLargeTableArtifact
    const manySpots = new Uint16Array(128 * 128).fill(100);
    for (let gy = 4; gy < 124; gy += 7) {
      for (let gx = 4; gx < 124; gx += 7) {
        manySpots[gy * 128 + gx] = 50000;
      }
    }
    server.state.assets.set('img_many_spots', {
      assetId: 'img_many_spots',
      uri: path.join(wsDir, 'spots.tif'),
      format: 'tiff',
      modality: 'fluorescence_2d',
      sha256: 'd'.repeat(64),
      width: 128,
      height: 128,
      depthZ: 1,
      timepointsT: 1,
      channels: ['GFP'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: 0.25,
      calibrationSource: 'embedded_metadata',
      planes: [manySpots],
      metadata: {},
    });
    const punctaSym = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'detect_puncta',
        arguments: { assetId: 'img_many_spots', channelIndex: 0, snrThreshold: 2.0 },
      },
    });
    const punctaRes = punctaSym!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    expect(punctaRes.isError).toBe(true);
    expect(punctaRes.structuredContent.code).toBe('WORKSPACE_BOUNDARY_VIOLATION');

    // 5. AI CLI bridge scrubs echoed secrets from stdout/stderr/text
    const audit = new McpAuditLogger(path.join(homeDir, 'audit.jsonl'));
    const cliRes = await executeAiCliBridgeRequest(
      {
        cli: 'claude',
        prompt: 'Analyze',
        privacyTier: 'metrics_only_redaction',
      },
      {
        policy: {
          tier: 'metrics_only_redaction',
          telemetryEnabled: false,
          scrubPhiMetadata: true,
          allowPixelBlocksToCloud: false,
          allowExternalHandoffUrls: true,
        },
        audit,
        probe: () => ({ installed: true, binaryPath: '/usr/local/bin/claude', version: '1.0.0' }),
        runner: async () => ({
          exitCode: 0,
          stdout: 'Result ok; token Bearer secret_tok_12345678 and sk-ant-api03-abcdef1234567890',
          stderr: 'WARN GEMINI_API_KEY=AIzaSySecret12345678901234567890',
        }),
      },
    );
    expect(cliRes.text).not.toContain('secret_tok_12345678');
    expect(cliRes.stdout).not.toContain('sk-ant-api03-abcdef1234567890');
    expect(cliRes.stderr).not.toContain('AIzaSySecret12345678901234567890');
    expect(cliRes.stdout).toContain('[REDACTED]');
  });

  it('executes real pixel preprocessing in apply_recipe, guards <=0 blot normalization/ladders/figureId/compose_figure, detects multi-ch & flat-top saturation, enforces WSI guard, and attaches metrologyQc', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: wsDir,
    });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Load Western blot fixture -> apply_recipe with preprocess.subtractBackground alters working digest & band densities while keeping raw pixels immutable
    const loaded = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(loaded.structuredContent.assetId);
    const rawBlotBefore = Uint16Array.from(server.state.getAsset(blotId).planes[0]!);

    const rawBands = await callTool('quantify_bands', { assetId: blotId, expectedLaneCount: 8 });
    expect(rawBands.isError).toBeUndefined();
    const blotQc = rawBands.structuredContent.metrologyQc as MetrologyQc;
    expect(blotQc.bitDepth).toBe(16);
    expect(blotQc.downsampleFactor).toBe(1);
    expect(blotQc.saturatedChannelMaxPct).toBeGreaterThan(0);

    const recipeRes = await callTool('apply_recipe', {
      assetId: blotId,
      recipe: {
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_pre_1',
        name: 'Preprocess & Quantify',
        createdAt: '2026-12-25T00:00:00Z',
        engineVersion: '0.2.0',
        steps: [
          { stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 12 } },
          { stepId: 's2', op: 'blot.quantifyBands', params: { expectedLanes: 8 } },
        ],
      },
    });
    expect(recipeRes.isError).toBeUndefined();
    const steps = recipeRes.structuredContent.executedSteps as Array<Record<string, unknown>>;
    expect(steps[0]!.executedOnDerivedPlane).toBe(true);
    expect(steps[0]!.meanIntensityAfter).not.toBe(steps[0]!.meanIntensityBefore);
    // Immutable raw plane verified byte-for-byte
    expect(Uint16Array.from(server.state.getAsset(blotId).planes[0]!)).toEqual(rawBlotBefore);

    // 2. P1-PX-4: <= 0 blot normalizer/reference, degenerate ladder, and unknown figureId all fail loudly
    const zeroNorm = await callTool('normalize_blot', {
      targetSignals: [1000, 2000],
      normalizerSignals: [500, 0],
    });
    expect(zeroNorm.isError).toBe(true);
    expect(zeroNorm.structuredContent.code).toBe('INVALID_NORMALIZER_SIGNAL');

    const zeroRef = await callTool('normalize_blot', {
      targetSignals: [0, 2000],
      normalizerSignals: [500, 500],
      referenceLaneIndex: 1,
    });
    expect(zeroRef.isError).toBe(true);
    expect(zeroRef.structuredContent.code).toBe('INVALID_REFERENCE_SIGNAL');

    const badLadder = await callTool('calibrate_mw', {
      ladderPositionsPx: [40, 40, 40],
      ladderValues: [100, 50, 25],
    });
    expect(badLadder.isError).toBe(true);
    expect(badLadder.structuredContent.code).toBe('INVALID_LADDER');

    const negWeightLadder = await callTool('calibrate_mw', {
      ladderPositionsPx: [20, 40],
      ladderValues: [100, -10],
    });
    expect(negWeightLadder.isError).toBe(true);
    expect(negWeightLadder.structuredContent.code).toBe('INVALID_LADDER');

    const missingFig = await callTool('export_figure_package', { figureId: 'fig_does_not_exist' });
    expect(missingFig.isError).toBe(true);
    expect(missingFig.structuredContent.code).toBe('FIGURE_NOT_FOUND');

    // 3. P1-PX-1 & P1-PX-3: Uncalibrated 2-channel micrograph where ch0 is unsaturated, ch1 is 100% saturated;
    // plus a second asset with a localized 0.2%-area flat-top clipped band (20 pixels out of 10,000 at 65535).
    server.state.assets.clear();
    const ch0Clean = new Uint16Array(64 * 64).fill(1200);
    const ch1Sat = new Uint16Array(64 * 64).fill(65535);
    server.state.assets.set('img_uncal_2ch', {
      assetId: 'img_uncal_2ch',
      uri: path.join(wsDir, 'uncal_2ch.tif'),
      format: 'tiff',
      modality: 'fluorescence_2d',
      sha256: '1'.repeat(64),
      width: 64,
      height: 64,
      depthZ: 1,
      timepointsT: 1,
      channels: ['DAPI', 'GFP'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [ch0Clean, ch1Sat],
      metadata: {},
    });

    const flatTopPlane = new Uint16Array(100 * 100).fill(800);
    // 24 contiguous flat-top clipped pixels (0.24% < 0.50% global area threshold!)
    for (let x = 20; x < 44; x += 1) {
      flatTopPlane[50 * 100 + x] = 65535;
    }
    server.state.assets.set('img_flattop_blot', {
      assetId: 'img_flattop_blot',
      uri: path.join(wsDir, 'flattop.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: '2'.repeat(64),
      width: 100,
      height: 100,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Chemi'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [flatTopPlane],
      metadata: {},
    });

    // compose_figure omits scaleBar on uncalibrated micrograph, computes true low effectiveDpi, and omits 60/37 kDa ticks on blot
    const figRes = await callTool('compose_figure', {
      title: 'Uncalibrated Check',
      journalPreset: 'nature',
      assetIds: ['img_uncal_2ch', 'img_flattop_blot'],
    });
    expect(figRes.isError).toBeUndefined();
    const panels = figRes.structuredContent.panels as Array<{
      scaleBar?: unknown;
      effectiveDpi: number;
      kdaTicks: unknown[];
    }>;
    expect(panels[0]!.scaleBar).toBeUndefined();
    expect(panels[0]!.effectiveDpi).toBeLessThan(100);
    expect(panels[1]!.kdaTicks).toEqual([]);

    // run_reviewer2_audit catches INT-001 on BOTH ch1 (GFP) of img_uncal_2ch AND <0.5% flat-top band of img_flattop_blot!
    const auditRes = await callTool('run_reviewer2_audit', { journalProfile: 'nature' });
    const findings = auditRes.structuredContent.findings as Array<{
      rule_id: string;
      target_id?: string;
      message: string;
    }>;
    expect(
      findings.some(
        (f) => f.rule_id === 'INT-001' && f.target_id === 'img_uncal_2ch' && f.message.includes('GFP'),
      ),
    ).toBe(true);
    expect(
      findings.some(
        (f) =>
          f.rule_id === 'INT-001' &&
          f.target_id === 'img_flattop_blot' &&
          f.message.includes('flat-top'),
      ),
    ).toBe(true);

    // Negative float32 + NaN histogram safety
    const floatPlane = new Float32Array([-25.5, -10.0, 0.0, Number.NaN, 12.5, 50.0]);
    const floatAsset: LoadedImageAsset = {
      assetId: 'img_f32_nan',
      uri: 'mem://f32',
      format: 'tiff',
      modality: 'fluorescence_2d',
      sha256: '3'.repeat(64),
      width: 3,
      height: 2,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Phase'],
      bitDepth: 32,
      dtype: 'float32',
      detectorCeiling: 1,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [floatPlane],
      metadata: {},
    };
    const histF32 = computeChannelHistogram(floatAsset, 0);
    expect(Number.isFinite(histF32.mean)).toBe(true);
    expect(Number.isFinite(histF32.p999)).toBe(true);
    expect(histF32.min).toBe(-25.5);
    expect(Object.keys(histF32.bins).every((k) => Number(k) >= 0 && Number(k) < 256)).toBe(true);

    // 4. P1-PX-2 & metrologyQc: 8x downsampled WSI asset blocked across V2 pathology/cellbio & V1 detect_puncta unless allowDownsampledWsi: true
    const rgbPlane = new Uint8Array(32 * 32).fill(180);
    server.state.assets.set('img_wsi_8x', {
      assetId: 'img_wsi_8x',
      uri: path.join(wsDir, 'slide.svs'),
      format: 'svs',
      modality: 'brightfield_histology',
      sha256: '4'.repeat(64),
      width: 32,
      height: 32,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Red', 'Green', 'Blue'],
      bitDepth: 8,
      dtype: 'uint8',
      detectorCeiling: 255,
      pixelSizeUm: 0.25,
      calibrationSource: 'embedded_metadata',
      planes: [rgbPlane, rgbPlane, rgbPlane],
      metadata: {
        'svs.downsampled_fallback': 'true',
        'svs.downsample_factor': '8.0',
        'svs.effective_um_per_px': '2.0',
      },
    });

    for (const [tName, tArgs] of [
      ['pixelogy_pathology_analyze', { assay: 'ihc', assetId: 'img_wsi_8x' }],
      ['pixelogy_cellbio_analyze', { assay: 'fish', assetId: 'img_wsi_8x' }],
      ['detect_puncta', { assetId: 'img_wsi_8x', channelIndex: 0 }],
    ] as const) {
      const blockedWsi = await callTool(tName, tArgs);
      expect(blockedWsi.isError).toBe(true);
      expect(blockedWsi.structuredContent.code).toBe('WSI_DOWNSAMPLE_REFUSED');
    }

    // With explicit allowDownsampledWsi: true, succeeds and surfaces downsampleFactor: 8 in metrologyQc!
    const optInWsi = await callTool('pixelogy_pathology_analyze', {
      assay: 'ihc',
      assetId: 'img_wsi_8x',
      allowDownsampledWsi: true,
    });
    expect(optInWsi.isError).toBeUndefined();
    const wsiQc = optInWsi.structuredContent.metrologyQc as MetrologyQc;
    expect(wsiQc.downsampleFactor).toBe(8);
    expect(wsiQc.calibrationStatus).toBe('measured');
    expect(wsiQc.umPerPx).toBe(0.25);
    expect(wsiQc.bitDepth).toBe(8);

    // 5. Uncalibrated pixelogy_objects_3d refuses fabricated 1.0 um/px while reporting metrologyQc
    const sphere3d = new Array<number>(12 * 12 * 12).fill(0);
    for (let z = 3; z <= 8; z += 1) {
      for (let y = 3; y <= 8; y += 1) {
        for (let x = 3; x <= 8; x += 1) {
          sphere3d[(z * 12 + y) * 12 + x] = 25000;
        }
      }
    }
    const uncal3d = await callTool('pixelogy_objects_3d', {
      volume: sphere3d,
      width: 12,
      height: 12,
      depth: 12,
    });
    expect(uncal3d.isError).toBeUndefined();
    expect(uncal3d.structuredContent.calibrated).toBe(false);
    const rep3d = uncal3d.structuredContent.report as {
      voxel_size_um: null;
      physical_metrics: { status: string };
      objects: Array<{ volume_um3: null }>;
    };
    expect(rep3d.voxel_size_um).toBeNull();
    expect(rep3d.physical_metrics.status).toBe('refused');
    expect(rep3d.objects[0]!.volume_um3).toBeNull();
    expect((uncal3d.structuredContent.metrologyQc as MetrologyQc).calibrationStatus).toBe(
      'uncalibrated',
    );
  });
});
