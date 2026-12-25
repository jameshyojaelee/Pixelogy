import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PixelogyAiClient,
  buildOsiHandoffV2TableBundle,
  buildSigCurveHandoff,
  buildSpatialFcsTable,
  escapeCsvCellFormulaSafe,
  redactAiSecrets,
  sendToFlowCyto,
  sendToSigCurve,
  sha256Hex,
  validateDirectApiEndpointUrl,
  writeFcsBinary,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-loop6-core-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Loop 6 PixelogyAiClient secret redaction/SSRF & BioSuite bridge hardening (P0-PX-3, P0-XS-5, P1-XS-1, P1-XS-4)', () => {
  it('redacts API keys/tokens in HTTP error bodies, truncates oversized bodies, and blocks cleartext HTTP & SSRF direct_api baseUrls', async () => {
    const secretKey = 'sk-proj-superSecretKey1234567890ABCDEF';
    const googleKey = ['AIza', 'SyDummySecretKey1234567890123456789'].join('');
    const noisyTail = 'X'.repeat(600);

    const client = new PixelogyAiClient({
      provider: {
        mode: 'direct_api',
        provider: 'openai',
        model: 'gpt-4o',
        privacyTier: 'open_local_default',
        maxVisionDimPx: 512,
      },
      apiKey: secretKey,
      privacyTier: 'open_local_default',
      fetchImpl: async () =>
        new Response(
          `Invalid key ${secretKey} (${encodeURIComponent(secretKey)}) and ${googleKey} Authorization: Bearer tok_987654321 ${noisyTail}`,
          { status: 401 },
        ),
    });

    let caught = '';
    try {
      await client.complete({ prompt: 'Summarize lane intensities' });
    } catch (err) {
      caught = err instanceof Error ? err.message : String(err);
    }
    expect(caught).toContain('HTTP 401');
    expect(caught).toContain('[REDACTED]');
    expect(caught).not.toContain(secretKey);
    expect(caught).not.toContain(googleKey);
    expect(caught).not.toContain('tok_987654321');
    expect(caught.length).toBeLessThanOrEqual(360);

    expect(
      redactAiSecrets('OPENAI_API_KEY=sk-12345678901234567890 x-api-key: my_raw_secret'),
    ).not.toContain('sk-12345678901234567890');

    // SSRF & cleartext HTTP rejection before fetch
    for (const badUrl of [
      'http://api.example.com/v1/chat/completions',
      'http://169.254.169.254/latest/meta-data/',
      'https://169.254.169.254/latest/meta-data/',
      'https://10.0.0.8/v1/messages',
      'https://192.168.1.10/v1/messages',
      'https://0.0.0.0/v1/messages',
      'https://user:pass@api.openai.com/v1/chat/completions',
    ]) {
      expect(() => validateDirectApiEndpointUrl(badUrl)).toThrow();
    }
    expect(validateDirectApiEndpointUrl('http://127.0.0.1:8080/v1/chat/completions')).toContain(
      'http://127.0.0.1:8080',
    );
  });

  it('refuses symlinked BioSuite inbox directories and emits SigCurve-strict & osi-handoff-v2 osi.table/1 bundles with leading-space CSV formula escaping', async () => {
    const dir = makeTempDir();
    const victimDir = makeTempDir();
    const symInbox = path.join(dir, 'sym-inbox');
    fs.symlinkSync(victimDir, symInbox);

    const agg = buildSigCurveHandoff({
      studyTitle: 'Symlink & Formula Hardening',
      yTitle: 'Band Density',
      yUnits: null,
      observations: [
        { condition: ' =CMD()', donor: 'D1', technicalReplicateId: 'T1', value: 10.5 },
        { condition: ' =CMD()', donor: 'D2', technicalReplicateId: 'T1', value: 12.0 },
        { condition: 'Vehicle', donor: 'D1', technicalReplicateId: 'T1', value: -1.25 },
        { condition: 'Vehicle', donor: 'D2', technicalReplicateId: 'T1', value: 1.5 },
      ],
    });

    // SigCurve strict wire compatibility: no null yUnits and no technicalReplicateId in conditionAssignments
    expect(Object.hasOwn(agg.payload.tables[0]!, 'yUnits')).toBe(false);
    expect(
      agg.payload.conditionAssignments.every((ca) => !Object.hasOwn(ca, 'technicalReplicateId')),
    ).toBe(true);

    // Tier 2 symlinked SigCurve inbox fails without writing to victimDir
    const sigTransport = await sendToSigCurve(agg.payload, {
      privacyTier: 'airgapped_local_only',
      adapter: {
        readDesktopRuntime: async () => null,
        inboxDir: symInbox,
      },
    });
    expect(sigTransport.attempts.find((a) => a.tier === 'inbox_file')?.status).toBe('failed');
    expect(fs.readdirSync(victimDir)).toEqual([]);

    // Symlinked FlowCyto inbox fails with SYMLINK_REFUSED without writing to victimDir
    const { parameters, events } = buildSpatialFcsTable(
      [
        {
          cellId: 1,
          roiId: 1,
          xUm: 5,
          yUm: 6,
          areaUm2: 20,
          circularity: 0.9,
          perimeterUm: 16,
          nucAreaUm2: 10,
          channels: [{ nucMean: 1200, cytoMean: 400, cellMean: 800 }],
        },
      ],
      ['DAPI'],
    );
    const fcs = writeFcsBinary({
      fcsVersion: '3.1',
      parameters,
      events,
      provenance: {
        imageId: 'img_1',
        imageSha256: 'a'.repeat(64),
        pixelSizeUm: 0.325,
        widthUm: 100,
        heightUm: 100,
      },
    });
    await expect(
      sendToFlowCyto(
        {
          studyTitle: 'Spatial IF',
          imageId: 'img_1',
          imageSha256: 'a'.repeat(64),
          fcsResult: fcs,
          spatialMeta: {
            xParam: 'X_um',
            yParam: 'Y_um',
            cellIdParam: 'CellID',
            yOrigin: 'top-left',
            widthUm: 100,
            heightUm: 100,
            roiLabels: {},
          },
        },
        { adapter: { inboxDir: symInbox, readDesktopRuntime: async () => null } },
      ),
    ).rejects.toThrow(/SYMLINK_REFUSED/);
    expect(fs.readdirSync(victimDir)).toEqual([]);

    // Leading-space CSV formula injection neutralized while negative numbers stay intact
    expect(escapeCsvCellFormulaSafe(' =HYPERLINK("http://evil","x")')).toBe(
      '"\' =HYPERLINK(""http://evil"",""x"")"',
    );
    expect(escapeCsvCellFormulaSafe('  @SUM(A1:A2)')).toBe('"\'  @SUM(A1:A2)"');
    expect(escapeCsvCellFormulaSafe('-1.25e-3')).toBe('-1.25e-3');

    // Canonical osi-handoff-v2 osi.table/1 bundle
    const bundle = buildOsiHandoffV2TableBundle({
      aggregation: {
        ...agg,
        payload: {
          ...agg.payload,
          tables: [
            {
              ...agg.payload.tables[0]!,
              rowTitles: [' =DONOR_1', 'D2'],
            },
          ],
        },
      },
      sourceSha256: 'b'.repeat(64),
      rawInputSha256s: ['c'.repeat(64)],
      umPerPx: 0.325,
    });
    expect(bundle.envelope.schemaVersion).toBe('osi-handoff-v2');
    expect(bundle.envelope.payloadContract).toBe('osi.table/1');
    expect(bundle.envelope.rawSha256).toBe(sha256Hex(bundle.csv));
    expect(bundle.envelope.calibration).toEqual({ status: 'measured', umPerPx: 0.325 });
    expect(bundle.csv).toContain('"\'=CMD()"');
    expect(bundle.csv).toContain('"\' =DONOR_1"');
  });
});
