import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeZ1Handoff } from '@pixelogy/data';
import {
  BroadcastChannelLike,
  PseudoreplicationError,
  buildSigCurveHandoff,
  generatePzfxXml,
  sendToSigCurve,
} from '../src/index.js';

const SAMPLE_OBSERVATIONS = [
  // Donor 1: 3 cells per condition
  { condition: 'Soft (1 kPa)', donor: 'Donor_1', value: 0.80 },
  { condition: 'Soft (1 kPa)', donor: 'Donor_1', value: 0.84 },
  { condition: 'Soft (1 kPa)', donor: 'Donor_1', value: 0.88 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_1', value: 2.30 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_1', value: 2.40 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_1', value: 2.50 },
  // Donor 2
  { condition: 'Soft (1 kPa)', donor: 'Donor_2', value: 0.90 },
  { condition: 'Soft (1 kPa)', donor: 'Donor_2', value: 0.92 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_2', value: 2.60 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_2', value: 2.80 },
  // Donor 3
  { condition: 'Soft (1 kPa)', donor: 'Donor_3', value: 0.78 },
  { condition: 'Stiff (40 kPa)', donor: 'Donor_3', value: 2.15 },
];

describe('SigCurve Bridge (:47841): Anti-Pseudoreplication SuperPlots, .pzfx & 4-Tier Transport', () => {
  it('enforces biological-replicate-first SuperPlot aggregation and blocks naive cell-pooled p-values', () => {
    // 1. Missing donor IDs -> blocked with PseudoreplicationError (exitCode 4)
    expect(() =>
      buildSigCurveHandoff({
        studyTitle: 'Naive Pooled Cells',
        yTitle: 'YAP Ratio',
        observations: [
          { condition: 'Ctrl', value: 1.0 },
          { condition: 'Ctrl', value: 1.1 },
          { condition: 'Drug', value: 2.2 },
          { condition: 'Drug', value: 2.4 },
        ],
      }),
    ).toThrow(PseudoreplicationError);

    // 2. Single donor with multiple cells across conditions -> blocked
    try {
      buildSigCurveHandoff({
        studyTitle: 'Single Donor N=1',
        yTitle: 'YAP Ratio',
        observations: [
          { condition: 'Ctrl', donor: 'Mouse_1', value: 1.0 },
          { condition: 'Ctrl', donor: 'Mouse_1', value: 1.2 },
          { condition: 'Drug', donor: 'Mouse_1', value: 2.3 },
          { condition: 'Drug', donor: 'Mouse_1', value: 2.5 },
        ],
      });
      expect.fail('Expected PseudoreplicationError');
    } catch (err) {
      expect(err).toBeInstanceOf(PseudoreplicationError);
      expect((err as PseudoreplicationError).exitCode).toBe(4);
    }

    // 3. Valid multi-donor SuperPlot emits Donor-Mean primary table + Single-Cell cloud layer + .pzfx XML
    const result = buildSigCurveHandoff({
      studyTitle: 'YAP Nuclear Translocation (N=3 Donors)',
      yTitle: 'Nuclear / Cytoplasmic MFI Ratio',
      yUnits: 'ratio',
      metricChannel: 'YAP-AF488 / DAPI',
      observations: SAMPLE_OBSERVATIONS,
      includeSingleCellLayer: true,
    });

    expect(result.donorCount).toBe(3);
    expect(result.conditionCount).toBe(2);
    expect(result.payload.tables).toHaveLength(2);

    const primary = result.payload.tables[0]!;
    expect(primary.rowTitles).toEqual(['Donor_1', 'Donor_2', 'Donor_3']);
    expect(primary.columns[0]!.values[0]).toBeCloseTo(0.84, 6);
    expect(primary.columns[1]!.values[0]).toBeCloseTo(2.40, 6);
    expect(primary.columns[1]!.values[1]).toBeCloseTo(2.70, 6);

    // Deterministic .pzfx XML includes escaped titles and Prism 5.00 schema
    expect(result.payload.pzfxXml).toContain('<GraphPadPrismFile');
    expect(result.payload.pzfxXml).toContain('PrismXMLVersion="5.00"');
    expect(result.payload.pzfxXml).toContain('<Title>Soft (1 kPa)</Title>');

    // Direct XML escaping check
    const escapedXml = generatePzfxXml(primary ? [primary] : [], 'A & B <Test> "Quoted"');
    expect(escapedXml).toContain('A &amp; B &lt;Test&gt; &quot;Quoted&quot;');
  });

  it('routes cleanly across all 4 transport tiers: WS :47841 -> inbox file -> BroadcastChannel 300ms -> z1. URL / air-gapped local download', async () => {
    const { payload } = buildSigCurveHandoff({
      studyTitle: 'SuperPlot Transport Test',
      yTitle: 'Fold Change',
      observations: SAMPLE_OBSERVATIONS,
    });

    // Tier 1: Live WebSocket ws://127.0.0.1:47841 succeeds
    const wsCalls: string[] = [];
    const tier1 = await sendToSigCurve(payload, {
      adapter: {
        readDesktopRuntime: async () => ({
          version: 1,
          app: 'sigcurve',
          appVersion: '1.0.0',
          pid: process.pid,
          startedAt: '2026-12-18T15:00:00Z',
          wsUrl: 'ws://127.0.0.1:47841',
          handoffToken: 'a'.repeat(64),
          privacyMode: 'open_local_default',
          protocols: ['sigcurve-handoff-v1'],
        }),
        isPidAlive: () => true,
        sendWebSocket: async (url) => {
          wsCalls.push(url);
          return true;
        },
      },
    });
    expect(tier1.tier).toBe('ws_desktop');
    expect(wsCalls).toEqual(['ws://127.0.0.1:47841']);

    // Tier 2: WS unavailable -> atomic 0600 ~/.sigcurve/inbox/ file write in temp dir
    const tmpInbox = await fs.mkdtemp(path.join(os.tmpdir(), 'pixelogy-sigcurve-inbox-'));
    try {
      const tier2 = await sendToSigCurve(payload, {
        adapter: {
          readDesktopRuntime: async () => null,
          inboxDir: tmpInbox,
        },
      });
      expect(tier2.tier).toBe('inbox_file');
      expect(tier2.inboxFilePath).toBeDefined();
      const written = JSON.parse(await fs.readFile(tier2.inboxFilePath!, 'utf8')) as { protocol: string };
      expect(written.protocol).toBe('sigcurve-handoff-v1');
    } finally {
      await fs.rm(tmpInbox, { recursive: true, force: true });
    }

    // Tier 3: Browser mode -> BroadcastChannel('biosuite-handoff-v1') 300ms ACK
    const tier3 = await sendToSigCurve(payload, {
      broadcastTimeoutMs: 300,
      adapter: {
        readDesktopRuntime: async () => null,
        enableInboxFile: false,
        createBroadcastChannel: () => {
          const ch: BroadcastChannelLike = {
            onmessage: null,
            postMessage: (msg: unknown) => {
              const { handoffId } = msg as { handoffId: string };
              setTimeout(() => {
                ch.onmessage?.({ data: { type: 'suite_handoff_ack', handoffId, ok: true } });
              }, 10);
            },
            close: () => {},
          };
          return ch;
        },
      },
    });
    expect(tier3.tier).toBe('broadcast_channel');

    // Tier 4a: Open mode, no BroadcastChannel ACK -> < 60 KB z1. URL hash roundtrip
    const tier4Url = await sendToSigCurve(payload, {
      privacyTier: 'open_local_default',
      broadcastTimeoutMs: 25,
      adapter: {
        readDesktopRuntime: async () => null,
        enableInboxFile: false,
        createBroadcastChannel: () => ({
          onmessage: null,
          postMessage: () => {},
          close: () => {},
        }),
      },
    });
    expect(tier4Url.tier).toBe('url_hash');
    expect(tier4Url.z1Payload?.startsWith('z1.')).toBe(true);
    expect(tier4Url.handoffUrl).toContain('#handoff=z1.');
    expect(tier4Url.z1Bytes!).toBeLessThan(60 * 1024);
    const decoded = decodeZ1Handoff<{ protocol: string; studyTitle: string }>(tier4Url.z1Payload!);
    expect(decoded.protocol).toBe('sigcurve-handoff-v1');
    expect(decoded.studyTitle).toBe('SuperPlot Transport Test');

    // Tier 4b: AIRGAPPED_LOCAL_ONLY blocks external URL hash -> local download (.json + .pzfx)
    const tier4Airgap = await sendToSigCurve(payload, {
      privacyTier: 'airgapped_local_only',
      broadcastTimeoutMs: 25,
      adapter: {
        readDesktopRuntime: async () => null,
        enableInboxFile: false,
        createBroadcastChannel: () => ({
          onmessage: null,
          postMessage: () => {},
          close: () => {},
        }),
      },
    });
    expect(tier4Airgap.tier).toBe('local_download');
    expect(tier4Airgap.handoffUrl).toBeUndefined();
    expect(tier4Airgap.downloadArtifacts?.pzfxFilename).toMatch(/\.pzfx$/);
    expect(tier4Airgap.downloadArtifacts?.pzfxContent).toContain('<GraphPadPrismFile');

    // Tier 4c: Oversized payload (> 60 KB compressed z1.) falls back cleanly to local_download even in open mode
    const hugeObs = [];
    for (let d = 1; d <= 3; d += 1) {
      for (let i = 0; i < 6000; i += 1) {
        // Pseudo-random non-repeating high-entropy numbers so deflate output exceeds 60 KB
        const val = Math.sin(i * 12.9898 + d * 78.233) * 43758.5453;
        hugeObs.push({ condition: 'CondA', donor: `D${d}`, value: val - Math.floor(val) + i * 0.0001 });
        hugeObs.push({ condition: 'CondB', donor: `D${d}`, value: (val * 1.37) % 100 });
      }
    }
    const { payload: hugePayload } = buildSigCurveHandoff({
      studyTitle: 'Oversized Single-Cell Cloud',
      yTitle: 'MFI',
      observations: hugeObs,
      includeSingleCellLayer: true,
    });
    const tier4Oversize = await sendToSigCurve(hugePayload, {
      privacyTier: 'open_local_default',
      broadcastTimeoutMs: 10,
      adapter: {
        readDesktopRuntime: async () => null,
        enableInboxFile: false,
        createBroadcastChannel: () => ({ onmessage: null, postMessage: () => {}, close: () => {} }),
      },
    });
    expect(tier4Oversize.tier).toBe('local_download');
    expect(tier4Oversize.attempts.find((a) => a.tier === 'url_hash')?.status).toBe('failed');
    expect(tier4Oversize.downloadArtifacts?.jsonFilename).toMatch(/\.sigcurve-handoff\.json$/);
  });

  it('handles empty-string replicate fields, blocks N=1 per condition, sets pseudoreplicationOverridden accurately, strips XML control chars, emits XY XColumn, and deduplicates Table 2 IDs', () => {
    // 1. Empty-string optional biologicalReplicateId / technicalReplicateId do not crash Zod
    const validWithEmptyOpt = buildSigCurveHandoff({
      studyTitle: 'Empty Optional Fields',
      yTitle: 'Intensity',
      observations: [
        { condition: 'Ctrl', donor: 'D1', biologicalReplicateId: '', technicalReplicateId: '', value: 10 },
        { condition: 'Ctrl', donor: 'D2', biologicalReplicateId: '', value: 12 },
        { condition: 'Drug', donor: 'D1', biologicalReplicateId: '', value: 20 },
        { condition: 'Drug', donor: 'D2', biologicalReplicateId: '', value: 22 },
      ],
    });
    expect(validWithEmptyOpt.donorCount).toBe(2);

    // Empty donor & biologicalReplicateId with override falls back cleanly to UNGROUPED_SINGLE_POOL
    const emptyDonorOverride = buildSigCurveHandoff({
      studyTitle: 'Empty Donor Override',
      yTitle: 'Intensity',
      allowPseudoreplicationOverride: true,
      observations: [
        { condition: 'Ctrl', donor: '', biologicalReplicateId: '', value: 10 },
        { condition: 'Drug', donor: '', biologicalReplicateId: '', value: 20 },
      ],
    });
    expect(emptyDonorOverride.pseudoreplicationOverridden).toBe(true);

    // 2. N=1 cell per condition across distinct donors is BLOCKED without override
    expect(() =>
      buildSigCurveHandoff({
        studyTitle: 'N=1 Per Condition',
        yTitle: 'MFI',
        observations: [
          { condition: 'Ctrl', donor: 'D1', value: 100 },
          { condition: 'Drug', donor: 'D2', value: 200 },
        ],
      }),
    ).toThrow(PseudoreplicationError);

    // Per-condition override reports pseudoreplicationOverridden: true
    const perCondOverride = buildSigCurveHandoff({
      studyTitle: 'Per-Condition Override',
      yTitle: 'MFI',
      allowPseudoreplicationOverride: true,
      observations: [
        { condition: 'Ctrl', donor: 'D1', value: 100 },
        { condition: 'Ctrl', donor: 'D1', value: 105 },
        { condition: 'Drug', donor: 'D2', value: 200 },
        { condition: 'Drug', donor: 'D2', value: 210 },
      ],
    });
    expect(perCondOverride.pseudoreplicationOverridden).toBe(true);

    // 3. Table 2 single-cell column IDs never collide across ("A_B","C") vs ("A","B_C") or ("DMSO+","D1") vs ("DMSO-","D1")
    const collisionCheck = buildSigCurveHandoff({
      studyTitle: 'Col ID Uniqueness',
      yTitle: 'MFI',
      includeSingleCellLayer: true,
      observations: [
        { condition: 'A_B', donor: 'C', value: 1 },
        { condition: 'A_B', donor: 'C', value: 2 },
        { condition: 'A_B', donor: 'D', value: 3 },
        { condition: 'A', donor: 'B_C', value: 4 },
        { condition: 'A', donor: 'B_C', value: 5 },
        { condition: 'A', donor: 'D', value: 6 },
        { condition: 'DMSO+', donor: 'D1', value: 7 },
        { condition: 'DMSO+', donor: 'D1', value: 8 },
        { condition: 'DMSO+', donor: 'D2', value: 9 },
        { condition: 'DMSO-', donor: 'D1', value: 10 },
        { condition: 'DMSO-', donor: 'D1', value: 11 },
        { condition: 'DMSO-', donor: 'D2', value: 12 },
      ],
    });
    const scIds = collisionCheck.payload.tables[1]!.columns.map((c) => c.id);
    expect(new Set(scIds).size).toBe(scIds.length);

    // 4. generatePzfxXml strips illegal XML 1.0 control chars and emits XFormat="numbers" + <XColumn> for XY tables
    const xml = generatePzfxXml(
      [
        {
          id: 'tbl_xy',
          title: 'Dose\x00Response\x07Curve',
          yTitle: 'Viability',
          kind: 'xy',
          rowTitles: ['0', '10', '100'],
          columns: [{ id: 'c1', name: 'Drug\x01A', values: [100, 62.5, 12.1] }],
        },
      ],
      'Study\x00Title',
    );
    expect(xml).not.toMatch(/[\x00-\x08\x0B\x0C\x0E-\x1F]/);
    expect(xml).toContain('XFormat="numbers" TableType="XY"');
    expect(xml).toContain('<XColumn');
    expect(xml).toContain('<d>100</d>');

    // 5. XY table with non-numeric rowTitles falls back to columns[0] as <XColumn> and remaining columns as <YColumn>
    const xyFallbackXml = generatePzfxXml(
      [
        {
          id: 'tbl_xy_cols',
          title: 'Time Course',
          yTitle: 'Signal',
          yUnits: null,
          kind: 'xy',
          rowTitles: ['T0', 'T1', 'T2'],
          columns: [
            { id: 'c_x', name: 'Time (min)', values: [0, 15, 30] },
            { id: 'c_y', name: 'Fluorescence', values: [120, 480, 910] },
          ],
        },
      ],
      'XY Fallback Study',
    );
    expect(xyFallbackXml).toContain('<Title>Time (min)</Title>');
    expect(xyFallbackXml).toContain('<d>15</d>');
    expect(xyFallbackXml).toContain('<YColumn Width="100" Decimals="4" Subcolumns="1">\n      <Title>Fluorescence</Title>');

    // 6. yUnits: null is normalized to omitted/undefined so SigCurve's strict SuiteHandoffPayloadSchema parses cleanly (P0-XS-5)
    const nullUnits = buildSigCurveHandoff({
      studyTitle: 'Null Units Check',
      yTitle: 'Ratio',
      yUnits: null,
      observations: SAMPLE_OBSERVATIONS,
    });
    expect(nullUnits.payload.tables[0]!.yUnits).toBeUndefined();
    expect(
      nullUnits.payload.conditionAssignments.every(
        (ca) => !Object.hasOwn(ca, 'technicalReplicateId'),
      ),
    ).toBe(true);

    // 7. Single-column XY table with non-numeric rowTitles does NOT duplicate columns[0] as both XColumn and YColumn
    const singleColXy = generatePzfxXml(
      [
        {
          id: 'tbl_xy_1col',
          title: 'Single Series XY',
          yTitle: 'Signal',
          kind: 'xy',
          rowTitles: ['A', 'B', 'C'],
          columns: [{ id: 'c_only', name: 'Fluorescence', values: [120, 480, 910] }],
        },
      ],
      'Single Col XY',
      '0.9.5',
    );
    expect(singleColXy).toContain('CreatedByVersion="0.9.5"');
    expect(singleColXy).toContain('<XColumn Width="100" Decimals="4" Subcolumns="1">\n      <Title>X</Title>');
    expect(singleColXy).toContain('<YColumn Width="100" Decimals="4" Subcolumns="1">\n      <Title>Fluorescence</Title>');
    expect(singleColXy.match(/<Title>Fluorescence<\/Title>/g)?.length).toBe(1);

    // sourceVersion propagates through buildSigCurveHandoff into pzfxXml
    const customVer = buildSigCurveHandoff({
      studyTitle: 'Version Propagation',
      yTitle: 'Ratio',
      sourceVersion: '0.3.1',
      observations: SAMPLE_OBSERVATIONS,
    });
    expect(customVer.payload.pzfxXml).toContain('CreatedByVersion="0.3.1"');
  });

  it('rejects unsafe webBaseUrl and non-loopback desktop runtime wsUrl in sendToSigCurve', async () => {
    const { payload } = buildSigCurveHandoff({
      studyTitle: 'URL Safety',
      yTitle: 'Fold Change',
      observations: SAMPLE_OBSERVATIONS,
    });

    await expect(
      sendToSigCurve(payload, { webBaseUrl: 'javascript:alert(1)' }),
    ).rejects.toThrow(/Invalid SigCurve webBaseUrl/i);

    await expect(
      sendToSigCurve(payload, { webBaseUrl: 'http://evil.example.com/sigcurve' }),
    ).rejects.toThrow(/Invalid SigCurve webBaseUrl/i);

    let wsCalled = false;
    const res = await sendToSigCurve(payload, {
      privacyTier: 'airgapped_local_only',
      broadcastTimeoutMs: 10,
      adapter: {
        enableInboxFile: false,
        readDesktopRuntime: async () => ({
          version: 1,
          app: 'sigcurve',
          appVersion: '1.0.0',
          pid: process.pid,
          startedAt: '2026-12-18T15:00:00Z',
          wsUrl: 'ws://evil.example.com:47841',
          handoffToken: 'a'.repeat(64),
          privacyMode: 'open_local_default',
          protocols: ['sigcurve-handoff-v1'],
        }),
        isPidAlive: () => true,
        sendWebSocket: async () => {
          wsCalled = true;
          return true;
        },
        createBroadcastChannel: () => ({ onmessage: null, postMessage: () => {}, close: () => {} }),
      },
    });
    expect(wsCalled).toBe(false);
    expect(res.attempts[0]!.status).toBe('failed');
    expect(res.attempts[0]!.reason).toMatch(/non-loopback/i);
  });
});
