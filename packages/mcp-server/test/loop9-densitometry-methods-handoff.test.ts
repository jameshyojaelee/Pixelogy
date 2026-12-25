import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PixelogyMcpServer,
  quantifyBlotBandsWasm,
  sanitizeOsiSvg,
  validateOsiHandoffV2Envelope,
  type LoadedImageAsset,
  type OsiHandoffV2Envelope,
  type QuantifiedBand,
} from '../src/index.js';
import { canonicalJson } from '@pixelogy/core';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-loop9-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function seededNoise(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Loop 9 Blot Densitometry SNR/Underflow Guardrails, Honest generate_methods_text & osi.panel.svg/1 Handoff', () => {
  it('computes per-band local background noise SD & SNR (flagging LOW_BAND_SNR < 3.0) and preserves 0 false peaks on NTC gel lane', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Healthy Western blot dilution fixture: high-SNR bands pass without LOW_BAND_SNR or BACKGROUND_OVERSUBTRACTION
    const blotLoad = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(blotLoad.structuredContent.assetId);
    const blotQuant = await callTool('quantify_bands', { assetId: blotId, expectedLaneCount: 8 });
    expect(blotQuant.isError).toBeUndefined();
    const blotBands = blotQuant.structuredContent.bands as QuantifiedBand[];
    expect(blotBands.length).toBeGreaterThanOrEqual(8);
    expect(blotBands.every((b) => Number.isFinite(b.snr) && b.snr > 3.0)).toBe(true);
    expect(blotBands.every((b) => Number.isFinite(b.backgroundNoiseSd) && b.backgroundNoiseSd > 0)).toBe(true);
    expect(blotQuant.structuredContent.anyLowSnr).toBe(false);
    expect(blotQuant.structuredContent.anyBackgroundOversubtracted).toBe(false);

    // 2. Synthetic 3-lane blot: Lane 1 strong high-SNR band (SNR >> 3), Lane 2 faint noisy band (SNR < 3.0 -> LOW_BAND_SNR), Lane 3 isolated pure-noise NTC (0 auto-detected peaks)
    const width = 144;
    const height = 96;
    const rng = seededNoise(9001);
    const noisyPlane = new Uint16Array(width * height);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        // Box-Muller Gaussian noise with mean 1200, SD ~220 ADU
        const u1 = Math.max(1e-9, rng());
        const u2 = rng();
        const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        let v = 1200 + z * 220;
        // Lane 1 (center x=24): strong band (+4000 ADU -> SNR ~18) at y=48
        if (Math.abs(x - 24) <= 14) {
          const dy = (y - 48) / 3.5;
          v += 4000 * Math.exp(-0.5 * dy * dy);
        }
        // Lane 2 (center x=72): genuinely faint band (+45 ADU over 29-px width -> row noise ~41 ADU -> peak SNR < 3.0) at y=48
        if (Math.abs(x - 72) <= 14) {
          const dy = (y - 48) / 3.5;
          v += 45 * Math.exp(-0.5 * dy * dy);
        }
        // Lane 3 (center x=120): isolated pure-noise NTC lane (0 signal)
        noisyPlane[y * width + x] = Math.max(0, Math.min(65535, Math.round(v)));
      }
    }

    const noisyAsset: LoadedImageAsset = {
      assetId: 'img_noisy_2lane',
      uri: path.join(wsDir, 'noisy_blot.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: 'a'.repeat(64),
      width,
      height,
      depthZ: 1,
      timepointsT: 1,
      channels: ['pAKT'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [noisyPlane],
      metadata: {},
    };
    server.state.assets.set(noisyAsset.assetId, noisyAsset);

    const autoNtcCheck = await callTool('quantify_bands', {
      assetId: 'img_noisy_2lane',
      expectedLaneCount: 3,
    });
    expect(autoNtcCheck.isError).toBeUndefined();
    expect(
      (autoNtcCheck.structuredContent.bands as QuantifiedBand[]).every((b) => b.laneIndex !== 3),
    ).toBe(true);

    const lowSnrRes = await callTool('quantify_bands', {
      assetId: 'img_noisy_2lane',
      expectedLaneCount: 3,
      bandRois: [
        { laneIndex: 1, yStartPx: 42, yEndPx: 54 },
        { laneIndex: 2, yStartPx: 42, yEndPx: 54 },
      ],
    });
    expect(lowSnrRes.isError).toBeUndefined();
    const qBands = lowSnrRes.structuredContent.bands as QuantifiedBand[];
    expect(qBands).toHaveLength(2);
    expect(qBands[0]!.snr).toBeGreaterThan(10);
    expect(qBands[0]!.lowSnr).toBe(false);
    expect(qBands[0]!.qcFlags).not.toContain('LOW_BAND_SNR');

    expect(qBands[1]!.snr).toBeGreaterThan(0);
    expect(qBands[1]!.snr).toBeLessThan(3.0);
    expect(qBands[1]!.lowSnr).toBe(true);
    expect(qBands[1]!.qcFlags).toContain('LOW_BAND_SNR');
    expect(lowSnrRes.structuredContent.anyLowSnr).toBe(true);
    expect(lowSnrRes.structuredContent.lowSnrBandCount).toBe(1);
    expect(lowSnrRes.structuredContent.qcFlags).toContain('LOW_BAND_SNR');

    // 3. Noiseless constant background (SD = 0) & scattered non-finite Float32 pixels never emit NaN/Infinity
    const zeroSdPlane = new Float32Array(32 * 32).fill(500);
    for (let y = 12; y <= 18; y += 1) {
      for (let x = 2; x < 14; x += 1) {
        zeroSdPlane[y * 32 + x] = 2500;
      }
    }
    zeroSdPlane[0] = Number.NaN;
    zeroSdPlane[1] = Number.POSITIVE_INFINITY;
    server.state.assets.set('img_zero_sd', {
      assetId: 'img_zero_sd',
      uri: path.join(wsDir, 'zero_sd.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: 'b'.repeat(64),
      width: 32,
      height: 32,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Chemi'],
      bitDepth: 32,
      dtype: 'float32',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [zeroSdPlane],
      metadata: {},
    });

    const zeroSdRes = await callTool('quantify_bands', {
      assetId: 'img_zero_sd',
      expectedLaneCount: 2,
      bandRois: [
        { laneIndex: 1, yStartPx: 12, yEndPx: 18 },
        { laneIndex: 2, yStartPx: 12, yEndPx: 18 }, // flat 500 -> net signal 0
      ],
    });
    expect(zeroSdRes.isError).toBeUndefined();
    const zBands = zeroSdRes.structuredContent.bands as QuantifiedBand[];
    expect(zBands[0]!.backgroundNoiseSd).toBe(0);
    expect(Number.isFinite(zBands[0]!.snr)).toBe(true);
    expect(zBands[0]!.snr).toBeGreaterThan(3.0);
    expect(zBands[1]!.snr).toBe(0);
    expect(zBands[1]!.lowSnr).toBe(true);
    expect(zBands[1]!.qcFlags).toContain('LOW_BAND_SNR');
  });

  it('detects and flags BACKGROUND_OVERSUBTRACTION across ROI, lane_median, tiny rolling-ball, and apply_recipe preprocessing', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // Build 2-lane membrane:
    // - Lane 1 (x=0..31): background 800, band at y=36..44 with peak 2400 ADU, plus a bright border artifact patch at y=2..10 (4500 ADU)
    // - Lane 2 (x=32..63): broad high smear (3500 ADU across 70% of lane) and a target band at y=36..44 of 2200 ADU (< lane median!)
    const w = 64;
    const h = 80;
    const plane = new Uint16Array(w * h).fill(800);
    for (let y = 2; y <= 10; y += 1) {
      for (let x = 2; x <= 14; x += 1) {
        plane[y * w + x] = 4500; // bright stain artifact patch
      }
    }
    for (let y = 36; y <= 44; y += 1) {
      const dy = (y - 40) / 2.2;
      for (let x = 6; x < 26; x += 1) {
        plane[y * w + x] = Math.round(800 + 1600 * Math.exp(-0.5 * dy * dy));
      }
    }
    // Lane 2 smear across y=0..54 at 3500 ADU, with dip around y=34..46 where band sits at 2200 ADU
    for (let y = 0; y < 56; y += 1) {
      for (let x = 34; x < 62; x += 1) {
        plane[y * w + x] = y >= 32 && y <= 48 ? 1100 : 3500;
      }
    }
    for (let y = 36; y <= 44; y += 1) {
      const dy = (y - 40) / 2.2;
      for (let x = 38; x < 58; x += 1) {
        plane[y * w + x] = Math.round(1100 + 1100 * Math.exp(-0.5 * dy * dy));
      }
    }

    server.state.assets.set('img_oversub', {
      assetId: 'img_oversub',
      uri: path.join(wsDir, 'oversub.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: 'c'.repeat(64),
      width: w,
      height: h,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Target'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [plane],
      metadata: {},
    });

    // 1. ROI background placed on bright 4500-ADU smudge clips 100% of Lane 1's 2400-ADU band to 0 -> prevents silent false-zero!
    const roiOversub = await callTool('quantify_bands', {
      assetId: 'img_oversub',
      expectedLaneCount: 2,
      backgroundMethod: 'roi',
      backgroundRoi: { x: 2, y: 2, width: 10, height: 8 },
      bandRois: [{ laneIndex: 1, yStartPx: 36, yEndPx: 44 }],
    });
    expect(roiOversub.isError).toBeUndefined();
    const roiBand = (roiOversub.structuredContent.bands as QuantifiedBand[])[0]!;
    expect(roiBand.integratedDensity).toBeGreaterThan(0);
    expect(roiBand.backgroundSubtractedDensity).toBe(0);
    expect(roiBand.backgroundClippedFraction).toBe(1);
    expect(roiBand.backgroundOversubtracted).toBe(true);
    expect(roiBand.qcFlags).toContain('BACKGROUND_OVERSUBTRACTION');
    expect(roiOversub.structuredContent.anyBackgroundOversubtracted).toBe(true);

    // 2. Lane-median background on smeared Lane 2 (median = 3500 > 2200 band peak) clips band to 0 and flags BACKGROUND_OVERSUBTRACTION
    const medianOversub = await callTool('quantify_bands', {
      assetId: 'img_oversub',
      expectedLaneCount: 2,
      backgroundMethod: 'lane_median',
      bandRois: [{ laneIndex: 2, yStartPx: 36, yEndPx: 44 }],
    });
    expect(medianOversub.isError).toBeUndefined();
    const medBand = (medianOversub.structuredContent.bands as QuantifiedBand[])[0]!;
    expect(medBand.backgroundClippedFraction).toBeGreaterThan(0.5);
    expect(medBand.backgroundOversubtracted).toBe(true);
    expect(medBand.qcFlags).toContain('BACKGROUND_OVERSUBTRACTION');

    // 3. Rolling-ball with overly tiny radius (radius=1.2 px on 9-px tall band) rides up inside Lane 1 band & flags BACKGROUND_OVERSUBTRACTION
    const rbOversub = await callTool('quantify_bands', {
      assetId: 'img_oversub',
      expectedLaneCount: 2,
      backgroundMethod: 'rolling_ball',
      backgroundRadiusPx: 1.2,
      bandRois: [{ laneIndex: 1, yStartPx: 36, yEndPx: 44 }],
    });
    expect(rbOversub.isError).toBeUndefined();
    const rbBand = (rbOversub.structuredContent.bands as QuantifiedBand[])[0]!;
    expect(rbBand.backgroundOversubtracted).toBe(true);
    expect(rbBand.qcFlags).toContain('BACKGROUND_OVERSUBTRACTION');

    // 4. Out-of-bounds backgroundRoi rejected cleanly with INVALID_BACKGROUND_ROI
    const badRoi = await callTool('quantify_bands', {
      assetId: 'img_oversub',
      backgroundMethod: 'roi',
      backgroundRoi: { x: 60, y: 70, width: 20, height: 20 },
    });
    expect(badRoi.isError).toBe(true);
    expect(badRoi.structuredContent.code).toBe('INVALID_BACKGROUND_ROI');

    // 5. apply_recipe preprocess.subtractBackground tracks backgroundClippedFraction and propagates oversubtraction to blot.quantifyBands
    const recipeRes = await callTool('apply_recipe', {
      assetId: 'img_oversub',
      recipe: {
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_bg_clip_audit',
        name: 'Oversubtraction Audit',
        createdAt: '2026-12-25T15:00:00Z',
        engineVersion: '0.2.0',
        steps: [
          { stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 4 } },
          { stepId: 's2', op: 'blot.quantifyBands', params: { expectedLanes: 2 } },
        ],
      },
    });
    expect(recipeRes.isError).toBeUndefined();
    const steps = recipeRes.structuredContent.executedSteps as Array<Record<string, unknown>>;
    expect(steps[0]!.backgroundOversubtracted).toBe(true);
    expect(steps[1]!.anyBackgroundOversubtracted).toBe(true);
    expect(steps[1]!.qcFlags).toContain('BACKGROUND_OVERSUBTRACTION');
  });

  it('prevents generate_methods_text from ever claiming Reviewer #2 11-rule screening ran when stale, empty, profile-mismatched, or unaudited', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Running run_reviewer2_audit on an EMPTY workspace must NOT let generate_methods_text claim screening ran!
    await callTool('run_reviewer2_audit', { journalProfile: 'nature' });
    const emptyAfterAudit = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(emptyAfterAudit.structuredContent.reviewer2AuditExecuted).toBe(false);
    expect(String(emptyAfterAudit.structuredContent.methodsText)).not.toContain(
      'Automated 11-rule Reviewer #2 integrity screening (INT-001 through INT-011) was executed',
    );

    // 2. Now load an asset AFTER that empty-workspace audit -> still stale/unaudited!
    const loaded = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(loaded.structuredContent.assetId);
    const afterLoad = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(afterLoad.structuredContent.reviewer2AuditExecuted).toBe(false);
    expect(afterLoad.structuredContent.reviewer2AuditStale).toBe(true);
    expect(String(afterLoad.structuredContent.methodsText)).toContain('has NOT been executed');

    // 3. Rejected waiver attempt on run_reviewer2_audit must NOT mark audit as executed!
    const waiverAttempt = await callTool('run_reviewer2_audit', {
      journalProfile: 'nature',
      waiveRuleIds: ['INT-001'],
    });
    expect(waiverAttempt.isError).toBe(true);
    const afterWaiver = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(afterWaiver.structuredContent.reviewer2AuditExecuted).toBe(false);

    // 4. Valid run_reviewer2_audit on loaded asset -> reviewer2AuditExecuted === true for 'nature', but FALSE for 'plos'!
    const validAudit1 = await callTool('run_reviewer2_audit', { journalProfile: 'nature' });
    expect(validAudit1.isError).toBeUndefined();

    const methodsNatureOk = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(methodsNatureOk.structuredContent.reviewer2AuditExecuted).toBe(true);
    expect(methodsNatureOk.structuredContent.reviewer2AuditStale).toBe(false);
    expect(String(methodsNatureOk.structuredContent.methodsText)).toContain(
      'Automated 11-rule Reviewer #2 integrity screening (INT-001 through INT-011) was executed on the active workspace',
    );

    const methodsPlosMismatch = await callTool('generate_methods_text', { journalProfile: 'plos' });
    expect(methodsPlosMismatch.structuredContent.reviewer2AuditExecuted).toBe(false);
    expect(methodsPlosMismatch.structuredContent.reviewer2AuditStale).toBe(true);

    // 5. Composing a NEW figure AFTER run_reviewer2_audit invalidates audit status until re-audited!
    const figComposed = await callTool('compose_figure', {
      title: 'Blot Figure 1',
      journalPreset: 'nature',
      assetIds: [blotId],
    });
    const figId = String(figComposed.structuredContent.figureId);

    const methodsAfterNewFig = await callTool('generate_methods_text', {
      journalProfile: 'nature',
      figureId: figId,
    });
    expect(methodsAfterNewFig.structuredContent.reviewer2AuditExecuted).toBe(false);
    expect(methodsAfterNewFig.structuredContent.reviewer2AuditStale).toBe(true);
    expect(String(methodsAfterNewFig.structuredContent.methodsText)).toContain('has NOT been executed');

    // Workspace snapshot resource also omits stale integrity_verdict after mutation
    const wsSnapStale = server.state.buildWorkspaceSnapshot(server.policy);
    expect(wsSnapStale.integrity_verdict).toBeUndefined();

    // 6. Re-running run_reviewer2_audit now covers both the asset AND figId!
    const validAudit2 = await callTool('run_reviewer2_audit', { journalProfile: 'nature' });
    const methodsWithFigOk = await callTool('generate_methods_text', {
      journalProfile: 'nature',
      figureId: figId,
    });
    expect(methodsWithFigOk.structuredContent.reviewer2AuditExecuted).toBe(true);
    expect(methodsWithFigOk.structuredContent.activeAuditRunId).toBe(
      validAudit2.structuredContent.runId,
    );
    expect(String(methodsWithFigOk.structuredContent.methodsText)).toContain(figId);

    // 7. Mutating unlocked display group settings, CVD mode, or overlays invalidates the audit again; prototype figureIds fail cleanly
    await callTool('set_display_lut', {
      lut: 'viridis',
      displayGroupId: 'interactive_preview_group',
    });
    const methodsAfterLut = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(methodsAfterLut.structuredContent.reviewer2AuditExecuted).toBe(false);
    expect(methodsAfterLut.structuredContent.reviewer2AuditStale).toBe(true);

    for (const protoId of ['__proto__', 'constructor', 'toString', 'fig_missing']) {
      const missing = await callTool('generate_methods_text', {
        journalProfile: 'nature',
        figureId: protoId,
      });
      expect(missing.isError).toBe(true);
      expect(missing.structuredContent.code).toBe('FIGURE_NOT_FOUND');
    }
  });

  it('exports spec-locked osi.panel.svg/1 + osi-handoff-v2 bundles via export_figure_package with 0600 atomic IO & symlink refusal', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const victimDir = makeTempDir();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Export blot lane_profile vector handoff -> uncalibrated blot honestly reports status: "refused", umPerPx: null
    const blotLoad = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(blotLoad.structuredContent.assetId);
    const outDir = path.join(wsDir, 'handoffs');

    const blotHandoffRes = await callTool('export_figure_package', {
      format: 'osi_panel_svg_v1',
      handoffMode: 'lane_profile',
      assetId: blotId,
      expectedLaneCount: 8,
      toApp: 'figsmith',
      label: 'pAKT / GAPDH Serial Dilution',
      outDir,
    });
    expect(blotHandoffRes.isError).toBeUndefined();
    const h1 = blotHandoffRes.structuredContent.osiHandoffV2 as {
      mode: string;
      envelope: OsiHandoffV2Envelope;
      envelopeCanonicalJson: string;
      svg: string;
      cleanSvg: string;
      rawSha256: string;
      cleanSha256: string;
    };
    expect(h1.mode).toBe('lane_profile');
    expect(h1.rawSha256).toBe(h1.cleanSha256);
    expect(h1.svg).toBe(h1.cleanSvg);
    // Lane-profile SVG viewport is 560 x (40 + 8*104 + 30) = 560 x 902 (NEVER raw asset 256x128!)
    expect(h1.envelope.calibration).toEqual({
      status: 'refused',
      umPerPx: null,
      renderedWidthPx: 560,
      renderedHeightPx: 902,
    });
    const svgBytes1 = new TextEncoder().encode(h1.svg);
    expect(() => validateOsiHandoffV2Envelope(h1.envelope, svgBytes1)).not.toThrow();
    expect(sanitizeOsiSvg(h1.svg).cleanSha256).toBe(h1.cleanSha256);

    // Verify published disk structure <outDir>/<handoffId>/{envelope.json, payload/<fileName>, receipts/}
    const diskDir = path.join(outDir, h1.envelope.handoffId);
    const envOnDisk = fs.readFileSync(path.join(diskDir, 'envelope.json'), 'utf8');
    expect(envOnDisk).toBe(canonicalJson(h1.envelope));
    expect(fs.readFileSync(path.join(diskDir, 'payload', h1.envelope.fileName), 'utf8')).toBe(h1.svg);
    expect(fs.statSync(path.join(diskDir, 'receipts')).isDirectory()).toBe(true);
    if (process.platform !== 'win32') {
      expect(fs.statSync(path.join(diskDir, 'envelope.json')).mode & 0o777).toBe(0o600);
      expect(fs.statSync(path.join(diskDir, 'payload', h1.envelope.fileName)).mode & 0o777).toBe(
        0o600,
      );
    }

    // 2. Calibrated confocal micrograph figure_scene vector handoff -> reports status: "measured", umPerPx: 0.325
    const confLoad = await callTool('load_fixture', { fixtureId: 'confocal_4ch_3d_v1' });
    const confId = String(confLoad.structuredContent.assetId);
    const confFig = await callTool('compose_figure', {
      title: 'Confocal Panel',
      journalPreset: 'nature',
      assetIds: [confId],
    });
    const confFigId = String(confFig.structuredContent.figureId);
    const confHandoffRes = await callTool('export_figure_package', {
      format: 'osi_panel_svg_v1',
      handoffMode: 'figure_scene',
      figureId: confFigId,
    });
    expect(confHandoffRes.isError).toBeUndefined();
    const h2 = confHandoffRes.structuredContent.osiHandoffV2 as {
      envelope: OsiHandoffV2Envelope;
      svg: string;
      cleanSha256: string;
    };
    expect(h2.envelope.calibration).toEqual({
      status: 'measured',
      umPerPx: 0.325,
    });
    expect(sanitizeOsiSvg(h2.svg).cleanSha256).toBe(h2.cleanSha256);

    // 3. Dangling and live symlink outDir inside workspaceRoot are strictly refused
    fs.symlinkSync(path.join(victimDir, 'dangling-target'), path.join(wsDir, 'dangling-link'));
    const symRes = await callTool('export_figure_package', {
      format: 'osi_panel_svg_v1',
      handoffMode: 'figure_scene',
      figureId: confFigId,
      outDir: path.join(wsDir, 'dangling-link'),
    });
    expect(symRes.isError).toBe(true);
    expect(['SYMLINK_REFUSED', 'WORKSPACE_BOUNDARY_VIOLATION']).toContain(
      symRes.structuredContent.code,
    );

    // 4. Gate B regressions: PHI path in label never leaks into SVG <text id="panel-title">,
    // inverted float bandRois fail with INVALID_BAND_ROI, and negative-baseline float32 blots report true negative peakIntensity.
    const phiHandoff = await callTool('export_figure_package', {
      format: 'osi_panel_svg_v1',
      handoffMode: 'lane_profile',
      assetId: blotId,
      expectedLaneCount: 8,
      label: '/hospital/Patient_John_Doe/MRN998877/western_blot.tif',
    });
    expect(phiHandoff.isError).toBeUndefined();
    const phiBundle = phiHandoff.structuredContent.osiHandoffV2 as {
      envelope: OsiHandoffV2Envelope;
      svg: string;
    };
    expect(phiBundle.envelope.label).toBe('western_blot.tif');
    expect(phiBundle.svg).not.toContain('Patient_John_Doe');
    expect(phiBundle.svg).not.toContain('MRN998877');
    expect(phiBundle.svg).not.toContain('/hospital');

    const invBandRoi = await callTool('quantify_bands', {
      assetId: blotId,
      expectedLaneCount: 8,
      bandRois: [{ laneIndex: 1, yStartPx: 10.6, yEndPx: 10.4 }],
    });
    expect(invBandRoi.isError).toBe(true);
    expect(invBandRoi.structuredContent.code).toBe('INVALID_BAND_ROI');

    const negPlane = new Float32Array(16 * 16).fill(-50);
    for (let y = 6; y <= 10; y += 1) {
      for (let x = 0; x < 16; x += 1) {
        negPlane[y * 16 + x] = -10;
      }
    }
    server.state.assets.set('img_neg_f32', {
      assetId: 'img_neg_f32',
      uri: path.join(wsDir, 'neg.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: 'f'.repeat(64),
      width: 16,
      height: 16,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Diff'],
      bitDepth: 32,
      dtype: 'float32',
      detectorCeiling: 1,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [negPlane],
      metadata: {},
    });
    const negRes = await callTool('quantify_bands', {
      assetId: 'img_neg_f32',
      expectedLaneCount: 1,
      bandRois: [{ laneIndex: 1, yStartPx: 6, yEndPx: 10 }],
    });
    expect(negRes.isError).toBeUndefined();
    const negBand = (negRes.structuredContent.bands as QuantifiedBand[])[0]!;
    expect(negBand.peakIntensity).toBe(-10);
  });

  it('Loop 11 P0-PX-11-4 & P0-PX-11-2: eliminates multi-peak double-counting, blank rectification bias, false LOW_BAND_SNR/BACKGROUND_OVERSUBTRACTION, Gaussian-blur clipping, and compose_figure scale-bar errors', async () => {
    const wsDir = makeTempDir();
    const homeDir = makeTempDir();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: homeDir, workspaceRoot: wsDir });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
    };

    // 1. Multi-peak cluster partition: adjacent bands in the same lane NEVER share overlapping rows or duplicate density!
    const blotLoad = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(blotLoad.structuredContent.assetId);
    const autoBlot = await callTool('quantify_bands', { assetId: blotId });
    expect(autoBlot.isError).toBeUndefined();
    const autoBands = autoBlot.structuredContent.bands as QuantifiedBand[];
    const byLane = new Map<number, QuantifiedBand[]>();
    for (const b of autoBands) {
      const list = byLane.get(b.laneIndex) ?? [];
      list.push(b);
      byLane.set(b.laneIndex, list);
    }
    for (const [, laneBands] of byLane) {
      const sorted = laneBands.slice().sort((a, b) => a.yCenterPx - b.yCenterPx);
      for (let i = 0; i < sorted.length - 1; i += 1) {
        expect(sorted[i]!.yEndPx).toBeLessThan(sorted[i + 1]!.yStartPx);
      }
    }

    // 2. Clean western_blot_dilution_v1 under preprocess.subtractBackground (rolling-ball, NOT Gaussian blur!)
    //    must NOT clip 73.7% of pixels, must record workingPlanesSha256, and must invalidate prior Reviewer #2 audit!
    await callTool('run_reviewer2_audit', { journalProfile: 'nature' });
    const cleanPre = await callTool('apply_recipe', {
      assetId: blotId,
      recipe: {
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_clean_rb',
        name: 'Clean Rolling Ball',
        createdAt: '2026-12-25T15:00:00Z',
        engineVersion: '0.2.0',
        steps: [{ stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 25 } }],
      },
    });
    expect(cleanPre.isError).toBeUndefined();
    const preStep = (cleanPre.structuredContent.executedSteps as Array<Record<string, unknown>>)[0]!;
    expect(Number(preStep.backgroundClippedFraction)).toBeLessThan(0.15);
    expect(preStep.backgroundOversubtracted).toBe(false);
    expect(typeof preStep.workingPlanesSha256).toBe('string');
    expect(String(preStep.workingPlanesSha256)).toHaveLength(64);
    // Applying a recipe also invalidates any prior Reviewer #2 audit
    const methodsAfterPre = await callTool('generate_methods_text', { journalProfile: 'nature' });
    expect(methodsAfterPre.structuredContent.reviewer2AuditExecuted).toBe(false);
    // And storing a derived asset with workingPlanesSha256 changes computeWorkspaceAuditFingerprint()
    const rawAsset = server.state.assets.get(blotId)!;
    const fpBefore = server.state.computeWorkspaceAuditFingerprint();
    server.state.assets.set(blotId, {
      ...rawAsset,
      metadata: {
        ...rawAsset.metadata,
        'pixelogy.working_planes_sha256': String(preStep.workingPlanesSha256),
      },
    });
    expect(server.state.computeWorkspaceAuditFingerprint()).not.toBe(fpBefore);
    server.state.assets.set(blotId, rawAsset);

    // 3. Synthetic noisy blot ground-truth:
    //    - Lane 1: pure blank Gaussian noise (mean=1000, sd=100) -> NO +18,039 rectification bias & NO false BACKGROUND_OVERSUBTRACTION
    //    - Lane 2: clean detectable band (amp=220, W=32, sigma_px=100, true row-peak SNR ~ 12.4) -> NO false LOW_BAND_SNR & NO false BACKGROUND_OVERSUBTRACTION
    const w = 64;
    const h = 96;
    const rng = seededNoise(11004);
    const synthPlane = new Uint16Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const u1 = Math.max(1e-9, rng());
        const u2 = rng();
        const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        let v = 1000 + z * 100;
        if (x >= 32) {
          const dy = (y - 48) / 3.0;
          v += 220 * Math.exp(-0.5 * dy * dy);
        }
        synthPlane[y * w + x] = Math.max(0, Math.min(65535, Math.round(v)));
      }
    }
    server.state.assets.set('img_loop11_synth', {
      assetId: 'img_loop11_synth',
      uri: path.join(wsDir, 'loop11_synth.tif'),
      format: 'tiff',
      modality: 'western_blot',
      sha256: 'd'.repeat(64),
      width: w,
      height: h,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Target'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [synthPlane],
      metadata: {},
    });

    const synthQuant = await callTool('quantify_bands', {
      assetId: 'img_loop11_synth',
      expectedLaneCount: 2,
      backgroundMethod: 'local_flanking',
      bandRois: [
        { laneIndex: 1, yStartPx: 42, yEndPx: 54 }, // pure blank noise (13x32 = 416 px)
        { laneIndex: 2, yStartPx: 42, yEndPx: 54 }, // amp=220 band over W=32, sigma=100
      ],
    });
    expect(synthQuant.isError).toBeUndefined();
    const sBands = synthQuant.structuredContent.bands as QuantifiedBand[];
    expect(sBands).toHaveLength(2);
    // Blank noise: unbiased signed density is ~0 (not +18,039!) and NEVER false-fires BACKGROUND_OVERSUBTRACTION
    expect(sBands[0]!.backgroundSubtractedDensity).toBeLessThan(3500);
    expect(sBands[0]!.backgroundOversubtracted).toBe(false);
    expect(sBands[0]!.qcFlags).not.toContain('BACKGROUND_OVERSUBTRACTION');
    // Detectable band: row-peak SNR ~ 12.4 >> 3.0 -> NO false LOW_BAND_SNR & NO false BACKGROUND_OVERSUBTRACTION
    expect(sBands[1]!.snr).toBeGreaterThan(8.0);
    expect(sBands[1]!.lowSnr).toBe(false);
    expect(sBands[1]!.qcFlags).not.toContain('LOW_BAND_SNR');
    expect(sBands[1]!.backgroundOversubtracted).toBe(false);
    expect(sBands[1]!.qcFlags).not.toContain('BACKGROUND_OVERSUBTRACTION');

    // 4. compose_figure populates physicalSizeUmPerPx & fontPt >= 7, and figure_scene SVG uses exact src.width (128 px)
    const confLoad = await callTool('load_fixture', { fixtureId: 'confocal_4ch_3d_v1' });
    const confId = String(confLoad.structuredContent.assetId);
    const confFigRes = await callTool('compose_figure', {
      title: 'Confocal Scale Metrology',
      journalPreset: 'nature',
      assetIds: [confId],
    });
    const figId = String(confFigRes.structuredContent.figureId);
    const fig = server.state.figures.get(figId)!;
    const panel0 = fig.panels[0]!;
    expect(panel0.scaleBar?.physicalSizeUmPerPx).toBe(0.325);
    expect(panel0.scaleBar?.fontPt).toBeGreaterThanOrEqual(7);

    const svgExport = await callTool('export_figure_package', {
      format: 'osi_panel_svg_v1',
      handoffMode: 'figure_scene',
      figureId: figId,
    });
    const svgOut = (svgExport.structuredContent.osiHandoffV2 as { svg: string }).svg;
    // 128 px * 0.325 um/px = 41.6 um FOV across panelW = 81 mm; computeOptimalScaleBar picks 5 um (~12% = 9.7356 mm) or 10 um (19.4712 mm)
    const barUm = panel0.scaleBar!.physicalLength;
    const expectedWidthMm = Number((panel0.boundsMm.widthMm * (barUm / (128 * 0.325))).toFixed(4));
    expect(svgOut).toContain(`width="${String(expectedWidthMm)}"`);
    expect(svgOut).not.toContain('width="2.6051"');
  });

  it('Loop 14 P1-3 & P2-2: auto-detects dark-on-light (Coomassie/HRP film) multi-peak blots with positive net density, high SNR, and strictly disjoint valley splits', async () => {
    const tmp = makeTempDir('pixelogy-loop14-blot-');
    const server = new PixelogyMcpServer({ workspaceRoot: tmp });

    // Clean 16-bit dark-on-light 2-band blot (bg = 50,000, two Gaussian dark bands dipping by
    // -35,000 down to 15,000 at y = 40 and y = 58 inside a single lane)
    const w = 48;
    const h = 110;
    const plane = new Uint16Array(w * h);
    let rng = 20261225 >>> 0;
    const nextRand = () => {
      rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
      return rng / 0x100000000;
    };
    for (let y = 0; y < h; y += 1) {
      const dip1 = 35_000 * Math.exp(-0.5 * ((y - 40) / 3.2) ** 2);
      const dip2 = 35_000 * Math.exp(-0.5 * ((y - 58) / 3.2) ** 2);
      for (let x = 0; x < w; x += 1) {
        const inLane = x >= 10 && x < 38 ? 1 : 0;
        const noise = (nextRand() - 0.5) * 400; // small +/- 200 film grain
        const val = 50_000 - inLane * (dip1 + dip2) + noise;
        plane[y * w + x] = Math.max(100, Math.min(65535, Math.round(val)));
      }
    }

    const asset = {
      assetId: 'img_dark_on_light_coomassie',
      uri: path.join(tmp, 'coomassie_2band.tif'),
      format: 'tiff' as const,
      modality: 'western_blot' as const,
      sha256: 'c'.repeat(64),
      width: w,
      height: h,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Coomassie'],
      bitDepth: 16 as const,
      dtype: 'uint16' as const,
      detectorCeiling: 65535,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated' as const,
      planes: [plane],
      metadata: {},
    };
    server.state.assets.set(asset.assetId, asset);

    for (const backgroundMethod of ['local_flanking', 'rolling_ball'] as const) {
      const res = await quantifyBlotBandsWasm(asset, 0, 1, false, { backgroundMethod });
      expect(res.polarity).toBe('dark_on_light');
      expect(res.bands.length).toBe(2);
      // Strictly disjoint valley partition (zero overlap between adjacent bands)
      expect(res.bands[0]!.yEndPx).toBeLessThan(res.bands[1]!.yStartPx);
      expect(Math.abs(res.bands[0]!.yCenterPx - 40)).toBeLessThan(3);
      expect(Math.abs(res.bands[1]!.yCenterPx - 58)).toBeLessThan(3);
      for (const b of res.bands) {
        expect(b.backgroundSubtractedDensity).toBeGreaterThan(1_000_000);
        expect(b.peakSnr).toBeGreaterThan(10);
        expect(b.lowSnr).toBe(false);
        expect(b.backgroundOversubtracted).toBe(false);
        expect(b.qcFlags).not.toContain('LOW_BAND_SNR');
        expect(b.qcFlags).not.toContain('BACKGROUND_OVERSUBTRACTION');
      }
    }
  });
});
