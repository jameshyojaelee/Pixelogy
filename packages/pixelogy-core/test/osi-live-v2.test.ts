import crypto from 'node:crypto';
import { describe, expect, it } from 'vitest';
import {
  FigSmithPanelLinkRegistry,
  FlowCytoBackGatingSessionV2,
  IOS_PENCIL_TOOLS_V2,
  IosPencilStreamSessionV2,
  OSI_LIVE_V2_APPS,
  OSI_LIVE_V2_PORTS,
  OSI_LIVE_V2_PROTOCOL,
  OsiLiveAppIdSchema,
  OsiLiveError,
  OsiReplayGuard,
  applyFlowCytoGateSelectionV2,
  assertLoopbackOsiUrl,
  assertOsiAirGappedTransportAllowed,
  buildSigCurveDoseResponseSyncV2,
  buildSigCurveSuperPlotSyncV2,
  canonicalJson,
  constantTimeEqualBytes,
  createFigSmithLinkedPanelV2,
  createIosQrPairingChallengeV2,
  decodeIosPairingQrUri,
  decodeIosPencilStrokeV2,
  encodeIosPairingQrUri,
  isLoopbackOsiUrl,
  sha256Hex,
  signOsiEnvelope,
  verifyGelAgainstPStashDigestV2,
  verifyIosQrPairingAckV2,
  verifyOsiEnvelope,
  type FigSmithLinkedPanelV2,
  type FlowCytoGateSelectionV2,
  type FlowCytoPushCellsV2,
  type IosPencilStrokeV2,
  type PStashExpectedDigestV2,
} from '../src/index.js';

const TEST_SECRET = 'osi-live-v2-loopback-hmac-secret-key-0123456789abcdef';
const IMG_SHA256 = 'a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0';
const RAW_GEL_SHA256 = '11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff';
const QUANT_DAG_SHA256 = '99887766554433221100ffeeddccbbaa99887766554433221100ffeeddccbbaa';
const RECIPE_SHA_V1 = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
const RECIPE_SHA_V2 = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
const RECIPE_SHA_V3 = 'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc';

describe('osi-live-v2: Security Invariants (Loopback-Only, Air-Gapped, Peer Allowlist, HMAC & Replay)', () => {
  it('enforces strict loopback-only URL validation and hard-rejects all external/obfuscated hosts', () => {
    expect(isLoopbackOsiUrl('ws://127.0.0.1:47831/osi-live-v2')).toBe(true);
    expect(isLoopbackOsiUrl('http://127.0.0.1:47851/health')).toBe(true);
    expect(isLoopbackOsiUrl('ws://[::1]:47881/stream')).toBe(true);
    expect(isLoopbackOsiUrl('https://localhost:47871/panel')).toBe(true);
    expect(isLoopbackOsiUrl('wss://localhost:47861')).toBe(true);

    const parsedIpv6 = assertLoopbackOsiUrl('ws://[::1]:47881/osi-live-v2', { requirePort: true });
    expect(parsedIpv6.host).toBe('::1');
    expect(parsedIpv6.port).toBe(47881);

    // Non-loopback, LAN, obfuscated IPv4, IPv4-mapped IPv6, credentials, port 0, non-HTTP/WS schemes
    const rejectedUrls = [
      'https://api.example.com/osi-live-v2',
      'ws://192.168.1.25:47831',
      'http://10.0.0.5:47851',
      'http://0.0.0.0:47851',
      'http://127.0.0.2:47851',
      'http://127.1:47851',
      'http://0177.0.0.1:47851',
      'http://2130706433:47851',
      'http://[::ffff:127.0.0.1]:47851',
      'http://localhost.attacker.com:47851',
      'http://localhost.:47851',
      'http://127.0.0.1@attacker.com:47851',
      'http://user:pass@127.0.0.1:47851',
      'ws://127.0.0.1:0/osi',
      'ws://127.0.0.1:70000/osi',
      'file:///etc/passwd',
      'ftp://127.0.0.1:21',
      'javascript:alert(1)',
      ' http://127.0.0.1:47851',
    ];
    for (const bad of rejectedUrls) {
      expect(isLoopbackOsiUrl(bad), `expected rejection for ${bad}`).toBe(false);
      expect(() => assertLoopbackOsiUrl(bad)).toThrowError(OsiLiveError);
    }
  });

  it('permits loopback IPC in open/metrics tiers, hard-refuses Air-Gapped mode, and blocks external hosts across every tier', () => {
    const decision = assertOsiAirGappedTransportAllowed(
      `ws://127.0.0.1:${OSI_LIVE_V2_PORTS.flowcyto}/osi-live-v2`,
      'open_local_default',
    );
    expect(decision.allowed).toBe(true);
    expect(decision.externalHostsPermitted).toBe(false);
    expect(decision.host).toBe('127.0.0.1');

    const metricsDecision = assertOsiAirGappedTransportAllowed(
      `ws://127.0.0.1:${OSI_LIVE_V2_PORTS.flowcyto}/osi-live-v2`,
      'metrics_only_redaction',
    );
    expect(metricsDecision.allowed).toBe(true);

    expect(() =>
      assertOsiAirGappedTransportAllowed(
        `ws://127.0.0.1:${OSI_LIVE_V2_PORTS.flowcyto}/osi-live-v2`,
        'airgapped_local_only',
      ),
    ).toThrowError(/airgapped_local_only/i);

    expect(() =>
      assertOsiAirGappedTransportAllowed('https://cloud.openscience.org/sync', 'open_local_default'),
    ).toThrowError(OsiLiveError);
    expect(() =>
      assertOsiAirGappedTransportAllowed('wss://192.168.0.10:47831', 'airgapped_local_only'),
    ).toThrowError(OsiLiveError);
  });

  it('strictly bounds OSI peer apps and excludes OmniSpatial and scPerturb-CMap', () => {
    expect(OSI_LIVE_V2_APPS).toEqual([
      'pixelogy',
      'flowcyto',
      'pstash',
      'figsmith',
      'sigcurve',
      'openscienceinfra-ios',
    ]);
    for (const excluded of ['omnispatial', 'OmniSpatial', 'scperturb-cmap', 'scPerturb-CMap', 'external-cloud']) {
      expect(OsiLiveAppIdSchema.safeParse(excluded).success).toBe(false);
    }
  });

  it('signs and verifies HMAC-SHA256 envelopes matching Node crypto, rejecting tampering, replays, and stale clocks', async () => {
    const nowMs = Date.parse('2027-01-01T18:00:00.000Z');
    const payload: FlowCytoGateSelectionV2 = {
      kind: 'flowcyto.gate_selection.v2',
      imageId: 'img_tonsil_01',
      imageSha256: IMG_SHA256,
      gateId: 'gate_cd8_pd1',
      gatePath: ['CD45+', 'CD8+', 'PD1+'],
      selectedCellIds: [101, 105],
      colorHex: '#E69F00',
      opacity: 0.85,
      seq: 1,
      interactionState: 'committed',
      stats: {
        totalEvents: 4,
        gatedEvents: 2,
        pctOfTotal: 50,
        pctOfParent: 66.7,
        medianByChannel: { PD1: 1420 },
      },
    };

    const signed = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload,
        sentAtIso: new Date(nowMs).toISOString(),
        seq: 1,
      },
      TEST_SECRET,
    );

    expect(signed.protocol).toBe(OSI_LIVE_V2_PROTOCOL);
    expect(signed.hmacAlg).toBe('HMAC-SHA256');
    expect(signed.hmacSha256).toMatch(/^[0-9a-f]{64}$/);

    // Cross-verify exact bit-for-bit parity against Node `node:crypto` HMAC-SHA256
    const unsigned = {
      protocol: signed.protocol,
      envelopeId: signed.envelopeId,
      sourceApp: signed.sourceApp,
      targetApp: signed.targetApp,
      messageType: signed.messageType,
      sentAtIso: signed.sentAtIso,
      nonce: signed.nonce,
      seq: signed.seq,
      payload: signed.payload,
    };
    const expectedNodeHmac = crypto
      .createHmac('sha256', TEST_SECRET)
      .update(`${OSI_LIVE_V2_PROTOCOL}\n${canonicalJson(unsigned)}`)
      .digest('hex');
    expect(signed.hmacSha256).toBe(expectedNodeHmac);

    // Constant-time byte comparator sanity checks
    expect(constantTimeEqualBytes(new Uint8Array([1, 2, 3]), new Uint8Array([1, 2, 3]))).toBe(true);
    expect(constantTimeEqualBytes(new Uint8Array([1, 2, 3]), new Uint8Array([1, 2, 4]))).toBe(false);
    expect(constantTimeEqualBytes(new Uint8Array([1, 2]), new Uint8Array([1, 2, 3]))).toBe(false);

    const replayGuard = new OsiReplayGuard({ maxAgeMs: 60_000 });

    // 1. Tampered payload must fail BEFORE recording nonce in replayGuard
    const tamperedPayload = {
      ...signed,
      payload: { ...signed.payload, selectedCellIds: [101, 105, 999] },
    };
    await expect(
      verifyOsiEnvelope(tamperedPayload, TEST_SECRET, { replayGuard, nowMs: nowMs + 1000 }),
    ).rejects.toMatchObject({ code: 'OSI_INVALID_SIGNATURE' });
    expect(replayGuard.size).toBe(0);

    // 2. Tampered MAC must fail
    const flippedLastChar = signed.hmacSha256.endsWith('0') ? '1' : '0';
    const tamperedMac = {
      ...signed,
      hmacSha256: signed.hmacSha256.slice(0, 63) + flippedLastChar,
    };
    await expect(
      verifyOsiEnvelope(tamperedMac, TEST_SECRET, { replayGuard, nowMs: nowMs + 1000 }),
    ).rejects.toMatchObject({ code: 'OSI_INVALID_SIGNATURE' });

    // 3. Wrong secret must fail
    await expect(
      verifyOsiEnvelope(signed, 'wrong-secret-key-0123456789abcdef', { replayGuard, nowMs: nowMs + 1000 }),
    ).rejects.toMatchObject({ code: 'OSI_INVALID_SIGNATURE' });

    // 4. Non-loopback originUrl must fail even for a validly signed envelope
    await expect(
      verifyOsiEnvelope(signed, TEST_SECRET, {
        replayGuard,
        nowMs: nowMs + 1000,
        originUrl: 'https://evil.example.com/hook',
      }),
    ).rejects.toMatchObject({ code: 'OSI_NON_LOOPBACK_HOST' });

    // 5a. Air-gapped tier unconditionally refuses osi-live-v2 envelope verification
    await expect(
      verifyOsiEnvelope<FlowCytoGateSelectionV2>(signed, TEST_SECRET, {
        replayGuard,
        nowMs: nowMs + 1000,
        expectedSourceApp: 'flowcyto',
        expectedTargetApp: 'pixelogy',
        originUrl: 'ws://127.0.0.1:47831',
        privacyTier: 'airgapped_local_only',
      }),
    ).rejects.toMatchObject({ code: 'OSI_AIRGAPPED_REFUSED' });
    expect(replayGuard.size).toBe(0);

    // 5b. Genuine envelope verifies cleanly on loopback origin in open_local_default
    const verified = await verifyOsiEnvelope<FlowCytoGateSelectionV2>(signed, TEST_SECRET, {
      replayGuard,
      nowMs: nowMs + 1000,
      expectedSourceApp: 'flowcyto',
      expectedTargetApp: 'pixelogy',
      originUrl: 'ws://127.0.0.1:47831',
      privacyTier: 'open_local_default',
    });
    expect(verified.valid).toBe(true);
    expect(verified.envelope.payload.gatePath).toEqual(['CD45+', 'CD8+', 'PD1+']);
    expect(replayGuard.size).toBe(1);

    // 6. Replaying the exact same envelope is hard-rejected
    await expect(
      verifyOsiEnvelope(signed, TEST_SECRET, { replayGuard, nowMs: nowMs + 2000 }),
    ).rejects.toMatchObject({ code: 'OSI_REPLAY_DETECTED' });

    // 7. Expired and future timestamps are rejected
    await expect(
      verifyOsiEnvelope(signed, TEST_SECRET, { nowMs: nowMs + 10 * 60 * 1000, maxAgeMs: 60_000 }),
    ).rejects.toMatchObject({ code: 'OSI_EXPIRED_ENVELOPE' });
    await expect(
      verifyOsiEnvelope(signed, TEST_SECRET, { nowMs: nowMs - 60_000, maxFutureSkewMs: 10_000 }),
    ).rejects.toMatchObject({ code: 'OSI_FUTURE_TIMESTAMP' });

    // 8. Weak secret rejected
    await expect(
      signOsiEnvelope({ sourceApp: 'flowcyto', targetApp: 'pixelogy', payload }, 'short'),
    ).rejects.toMatchObject({ code: 'OSI_WEAK_SECRET' });

    // 9. Self-reflection (sourceApp === targetApp) rejected
    await expect(
      signOsiEnvelope({ sourceApp: 'pixelogy', targetApp: 'pixelogy', payload }, TEST_SECRET),
    ).rejects.toMatchObject({ code: 'OSI_APP_MISMATCH' });
  });
});

describe('osi-live-v2 Workflow 1: Pixelogy <-> FlowCyto Spatial Back-Gating', () => {
  it('round-trips FlowCytoPushCellsV2 and inbound FlowCytoGateSelectionV2 into live viewport masks & spatial statistics', async () => {
    const pushCells: FlowCytoPushCellsV2 = {
      kind: 'flowcyto.push_cells.v2',
      studyId: 'study_melanoma_01',
      imageId: 'img_fov_04',
      imageSha256: IMG_SHA256,
      pixelSizeUm: 0.5, // 1 px = 0.5 um
      imageWidthPx: 4,
      imageHeightPx: 4,
      channelNames: ['DAPI', 'CD45', 'CD8', 'PD1'],
      featureNames: ['CD45_mean', 'CD8_mean', 'PD1_mean'],
      cellIds: [10, 20, 30, 40],
      centroidsPx: [
        [0, 0], // (0.0, 0.0) um
        [2, 0], // (1.0, 0.0) um
        [0, 2], // (0.0, 1.0) um
        [3, 3], // (1.5, 1.5) um
      ],
      matrix: [
        [5200, 4100, 2900], // CD45+ CD8+ PD1+
        [4800, 3900, 2500], // CD45+ CD8+ PD1+
        [5100, 4300, 120], // CD45+ CD8+ PD1-
        [110, 80, 50], // Tumor cell
      ],
      chunkIndex: 0,
      totalChunks: 1,
    };

    const outboundEnv = await signOsiEnvelope(
      { sourceApp: 'pixelogy', targetApp: 'flowcyto', payload: pushCells },
      TEST_SECRET,
    );
    const verifiedPush = await verifyOsiEnvelope<FlowCytoPushCellsV2>(outboundEnv, TEST_SECRET, {
      expectedSourceApp: 'pixelogy',
      expectedTargetApp: 'flowcyto',
    });

    // Inbound hierarchical gate selection from FlowCyto
    const inboundGate: FlowCytoGateSelectionV2 = {
      kind: 'flowcyto.gate_selection.v2',
      imageId: 'img_fov_04',
      imageSha256: IMG_SHA256,
      gateId: 'gate_exhausted_ctl',
      gatePath: ['CD45+', 'CD8+', 'PD1+'],
      selectedCellIds: [10, 20, 999], // 999 intentionally absent to verify unmatched reporting
      colorHex: '#009E73',
      opacity: 1.0,
      seq: 5,
      interactionState: 'committed',
      stats: {
        totalEvents: 4,
        gatedEvents: 2,
        pctOfTotal: 50,
        pctOfParent: 66.67,
        medianByChannel: { CD45: 5000, CD8: 4000, PD1: 2700 },
      },
    };
    const inboundEnv = await signOsiEnvelope(
      { sourceApp: 'flowcyto', targetApp: 'pixelogy', payload: inboundGate, seq: 5 },
      TEST_SECRET,
    );
    const verifiedGate = await verifyOsiEnvelope<FlowCytoGateSelectionV2>(inboundEnv, TEST_SECRET, {
      expectedSourceApp: 'flowcyto',
      expectedTargetApp: 'pixelogy',
    });

    // 4x4 label map where cells 10, 20, 30, 40 occupy distinct pixels
    const labelMap = new Uint32Array([
      10, 10, 20, 20,
      10, 0, 20, 0,
      30, 30, 0, 40,
      30, 0, 40, 40,
    ]);

    const session = new FlowCytoBackGatingSessionV2(verifiedPush.envelope.payload);
    const applied = session.applyGateSelection(verifiedGate.envelope.payload, { labelMap });
    expect(applied.applied).toBe(true);
    expect(applied.droppedStale).toBe(false);
    const overlay = applied.overlay!;

    expect(Array.from(overlay.cellHighlightLut)).toEqual([1, 1, 0, 0]);
    expect(overlay.selectedCellIds).toEqual([10, 20]);
    expect(overlay.rgbaColor).toEqual([0, 158, 115, 255]);

    // Verify rasterized pixel-level mask: 3 pixels of cell 10 + 3 pixels of cell 20 = 6 lit pixels
    expect(overlay.viewportMaskBinary).toBeDefined();
    const litPixels = overlay.viewportMaskBinary!.reduce((acc, v) => acc + v, 0);
    expect(litPixels).toBe(6);
    expect(overlay.viewportMaskRgba!.slice(0, 4)).toEqual(new Uint8Array([0, 158, 115, 255]));
    // Pixel index 8 belongs to ungated cell 30 -> transparent
    expect(overlay.viewportMaskRgba!.slice(8 * 4, 8 * 4 + 4)).toEqual(new Uint8Array([0, 0, 0, 0]));

    // Verify physical spatial statistics
    expect(overlay.spatialSummary.matchedCells).toBe(2);
    expect(overlay.spatialSummary.unmatchedCellIds).toEqual([999]);
    expect(overlay.spatialSummary.selectedPercent).toBeCloseTo(50, 6);
    expect(overlay.spatialSummary.centroidMeanUm).toEqual([0.5, 0]);
    expect(overlay.spatialSummary.boundingBoxUm).toEqual({
      minX: 0,
      minY: 0,
      maxX: 1,
      maxY: 0,
      widthUm: 1,
      heightUm: 0,
    });
    expect(overlay.spatialSummary.meanNearestNeighborUm).toBeCloseTo(1.0, 6);
    // 2 cells in (2um * 2um = 4 um^2 = 4e-6 mm^2) -> 500,000 cells/mm^2
    expect(overlay.spatialSummary.densityPerMm2).toBeCloseTo(500_000, 1);
    expect(overlay.spatialSummary.featureMeans['PD1_mean']).toBeCloseTo(2700, 6);

    // Out-of-order stale seq frame during rapid drag must be dropped
    const staleRes = session.applyGateSelection({ ...inboundGate, seq: 3 });
    expect(staleRes.applied).toBe(false);
    expect(staleRes.droppedStale).toBe(true);

    // Image SHA-256 mismatch must throw OSI_IMAGE_MISMATCH
    expect(() =>
      applyFlowCytoGateSelectionV2(pushCells, {
        ...inboundGate,
        imageSha256: 'ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
      }),
    ).toThrowError(OsiLiveError);
  });
});

describe('osi-live-v2 Workflow 2: Pixelogy <-> pStash Cloning-to-Gel Verification Loop', () => {
  it('classifies PASS, PARTIAL_DIGEST, uncut control, NTC contamination, and FAIL lanes accurately with verified thumbnail digest', async () => {
    const expectedDigest: PStashExpectedDigestV2 = {
      kind: 'pstash.expected_digest.v2',
      assayId: 'clone_verify_2027_01',
      studyTitle: 'pLenti-GFP EcoRI/NotI Digest & Colony PCR',
      gelPercentAgarose: 1.0,
      tolerancePct: 6.0,
      minPeakSnr: 3.5,
      lanes: [
        {
          laneIndex: 1,
          constructId: 'ladder_1kb_plus',
          constructName: '1 kb Plus Ladder',
          assayKind: 'ladder',
          expectedFragmentsBp: [10000, 5000, 3000, 1000, 500],
          isUncutControl: false,
        },
        {
          laneIndex: 2,
          constructId: 'pLenti-GFP-clone1',
          constructName: 'Clone 1 (EcoRI/NotI)',
          assayKind: 'restriction_digest',
          enzymes: ['EcoRI', 'NotI'],
          expectedFragmentsBp: [4680, 720],
          expectedTotalSizeBp: 5400,
          isUncutControl: false,
        },
        {
          laneIndex: 3,
          constructId: 'pLenti-GFP-clone2',
          constructName: 'Clone 2 (Partial Digest)',
          assayKind: 'restriction_digest',
          enzymes: ['EcoRI', 'NotI'],
          expectedFragmentsBp: [4680, 720],
          expectedTotalSizeBp: 5400,
          isUncutControl: false,
        },
        {
          laneIndex: 4,
          constructId: 'pLenti-GFP-uncut',
          constructName: 'Uncut Plasmid Control',
          assayKind: 'uncut_control',
          expectedFragmentsBp: [],
          expectedTotalSizeBp: 5400,
          isUncutControl: true,
        },
        {
          laneIndex: 5,
          constructId: 'pLenti-GFP-pcr-clone3',
          constructName: 'Colony PCR Clone 3',
          assayKind: 'colony_pcr',
          expectedFragmentsBp: [1150],
          isUncutControl: false,
        },
        {
          laneIndex: 6,
          constructId: 'pLenti-GFP-clone4-wrong',
          constructName: 'Clone 4 (Wrong Construct)',
          assayKind: 'restriction_digest',
          enzymes: ['EcoRI', 'NotI'],
          expectedFragmentsBp: [4680, 720],
          expectedTotalSizeBp: 5400,
          isUncutControl: false,
        },
        {
          laneIndex: 7,
          constructId: 'ntc_water',
          constructName: 'Water NTC',
          assayKind: 'negative_control',
          expectedFragmentsBp: [],
          isUncutControl: false,
        },
      ],
    };

    const fakePngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
    const thumbBase64 = Buffer.from(fakePngBytes).toString('base64');
    const thumbSha256 = sha256Hex(fakePngBytes);

    const verification = verifyGelAgainstPStashDigestV2({
      expectedDigest,
      rawGelSha256: RAW_GEL_SHA256,
      calibrationR2: 0.9987,
      thumbnail: {
        mimeType: 'image/png',
        widthPx: 320,
        heightPx: 180,
        sha256: thumbSha256,
        dataBase64: thumbBase64,
      },
      observedLanes: [
        { laneIndex: 1, bands: [{ sizeBp: 10020, snr: 20 }, { sizeBp: 5010, snr: 25 }, { sizeBp: 3005, snr: 30 }, { sizeBp: 1002, snr: 22 }] },
        // Lane 2: exact match within tolerance (+12 bp, -8 bp)
        { laneIndex: 2, bands: [{ sizeBp: 4692, snr: 18 }, { sizeBp: 712, snr: 14 }, { sizeBp: 180, snr: 1.2 }] }, // snr 1.2 noise ignored
        // Lane 3: partial digest (expected 4680 + 720 PLUS uncut linearized 5415 bp)
        { laneIndex: 3, bands: [{ sizeBp: 5415, snr: 12 }, { sizeBp: 4670, snr: 16 }, { sizeBp: 724, snr: 11 }] },
        // Lane 4: supercoiled uncut plasmid running fast (~3650 bp apparent for 5400 bp plasmid)
        { laneIndex: 4, bands: [{ sizeBp: 3650, snr: 24 }] },
        // Lane 5: colony PCR PASS
        { laneIndex: 5, bands: [{ sizeBp: 1142, snr: 19 }] },
        // Lane 6: wrong plasmid bands -> FAIL
        { laneIndex: 6, bands: [{ sizeBp: 3200, snr: 15 }, { sizeBp: 1850, snr: 13 }] },
        // Lane 7: clean NTC -> PASS
        { laneIndex: 7, bands: [] },
      ],
    });

    expect(verification.rawGelSha256).toBe(RAW_GEL_SHA256);
    expect(verification.overallVerdict).toBe('FAIL'); // Because lane 6 failed

    const byLane = new Map(verification.lanes.map((l) => [l.laneIndex, l]));
    expect(byLane.get(1)!.verdict).toBe('PASS');
    expect(byLane.get(2)!.verdict).toBe('PASS');
    expect(byLane.get(2)!.maxAbsResidualBp).toBeCloseTo(12, 2);
    expect(byLane.get(2)!.meanAbsResidualBp).toBeCloseTo(10, 2);

    expect(byLane.get(3)!.verdict).toBe('PARTIAL_DIGEST');
    expect(byLane.get(3)!.partialDigestBands).toHaveLength(1);
    expect(byLane.get(3)!.partialDigestBands[0]!.constituentFragmentsBp).toEqual([4680, 720]);
    expect(byLane.get(3)!.partialDigestBands[0]!.residualBp).toBeCloseTo(15, 2);
    expect(byLane.get(3)!.uncutControlDetected).toBe(true);

    expect(byLane.get(4)!.verdict).toBe('PASS');
    expect(byLane.get(4)!.uncutControlDetected).toBe(true);

    expect(byLane.get(5)!.verdict).toBe('PASS');
    expect(byLane.get(5)!.matchedBands[0]!.residualBp).toBeCloseTo(-8, 2);

    expect(byLane.get(6)!.verdict).toBe('FAIL');
    expect(byLane.get(6)!.missingFragmentsBp).toEqual([4680, 720]);
    expect(byLane.get(6)!.unexpectedFragmentsBp).toEqual([3200, 1850]);

    expect(byLane.get(7)!.verdict).toBe('PASS');

    // Verify signed outbound envelope round-trip back to pStash
    const env = await signOsiEnvelope(
      { sourceApp: 'pixelogy', targetApp: 'pstash', payload: verification },
      TEST_SECRET,
    );
    const checked = await verifyOsiEnvelope(env, TEST_SECRET, {
      expectedSourceApp: 'pixelogy',
      expectedTargetApp: 'pstash',
    });
    expect(checked.valid).toBe(true);

    // Tampered thumbnail SHA-256 must fail with OSI_THUMBNAIL_DIGEST_MISMATCH
    expect(() =>
      verifyGelAgainstPStashDigestV2({
        expectedDigest,
        rawGelSha256: RAW_GEL_SHA256,
        calibrationR2: 0.99,
        thumbnail: {
          mimeType: 'image/png',
          widthPx: 320,
          heightPx: 180,
          sha256: '0000000000000000000000000000000000000000000000000000000000000000',
          dataBase64: thumbBase64,
        },
        observedLanes: [],
      }),
    ).toThrowError(OsiLiveError);
  });
});

describe('osi-live-v2 Workflow 3: Pixelogy <-> FigSmith Live Recipe-Linked Figure Panels', () => {
  it('binds a panel to a .pixelogy-study recipe, emits LUT/Okabe-Ito/replicate refreshes, and enforces Display != Quantification', async () => {
    const receiptV1 = JSON.stringify({
      sourceSha256: IMG_SHA256,
      quantDagSha256: QUANT_DAG_SHA256,
      recipeSha256: RECIPE_SHA_V1,
    });
    const receiptV2 = JSON.stringify({
      sourceSha256: IMG_SHA256,
      quantDagSha256: QUANT_DAG_SHA256,
      recipeSha256: RECIPE_SHA_V2,
    });
    const receiptTamperedQuant = JSON.stringify({
      sourceSha256: IMG_SHA256,
      quantDagSha256: 'dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd',
      recipeSha256: RECIPE_SHA_V3,
    });

    const linkedPanel = createFigSmithLinkedPanelV2({
      figureId: 'fig_2',
      panelId: 'panel_2b',
      panelLabel: 'b',
      studyPath: 'studies/liver_fibrosis.pixelogy-study',
      sourceSha256: IMG_SHA256,
      quantDagSha256: QUANT_DAG_SHA256,
      recipeSha256: RECIPE_SHA_V1,
      displayLutSpec: {
        paletteId: 'okabe-ito',
        channels: [
          { channelIndex: 0, name: 'DAPI', colorHex: '#56B4E9', minVal: 120, maxVal: 4200, gamma: 1, visible: true },
          { channelIndex: 1, name: 'COL1A1', colorHex: '#E69F00', minVal: 200, maxVal: 8500, gamma: 1, visible: true },
        ],
      },
      scaleBarSpec: {
        physicalLength: 50,
        unit: 'um',
        umPerPx: 0.325,
        calibrationStatus: 'measured',
        position: 'bottom_right',
        colorHex: '#FFFFFF',
        showLabel: true,
      },
      verifiedReceiptJson: receiptV1,
    });

    expect(linkedPanel.displayLutSpec.okabeItoCompliant).toBe(true);
    expect(linkedPanel.revision).toBe(1);

    const registry = new FigSmithPanelLinkRegistry();
    registry.bindPanel(linkedPanel);

    // 1. LUT / Okabe-Ito update preserves quantDagSha256 (Display != Quantification!)
    const { event: lutEvent, updatedPanel } = registry.emitRefreshEvent({
      figureId: 'fig_2',
      panelId: 'panel_2b',
      trigger: 'okabe_ito_palette_updated',
      updatedRecipeSha256: RECIPE_SHA_V2,
      displayLutSpec: {
        paletteId: 'okabe-ito',
        channels: [
          { channelIndex: 0, name: 'DAPI', colorHex: '#0072B2', minVal: 100, maxVal: 4000, gamma: 1, visible: true },
          { channelIndex: 1, name: 'COL1A1', colorHex: '#D55E00', minVal: 180, maxVal: 8200, gamma: 1, visible: true },
        ],
      },
      verifiedReceiptJson: receiptV2,
    });

    expect(lutEvent.revision).toBe(2);
    expect(lutEvent.quantDagUnchanged).toBe(true);
    expect(lutEvent.previousRecipeSha256).toBe(RECIPE_SHA_V1);
    expect(lutEvent.updatedRecipeSha256).toBe(RECIPE_SHA_V2);
    expect(updatedPanel.revision).toBe(2);

    // 2. Display-only trigger attempting to mutate quantDagSha256 MUST fail
    expect(() =>
      registry.emitRefreshEvent({
        figureId: 'fig_2',
        panelId: 'panel_2b',
        trigger: 'lut_updated',
        updatedRecipeSha256: RECIPE_SHA_V3,
        quantDagSha256: 'dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd',
        verifiedReceiptJson: receiptTamperedQuant,
      }),
    ).toThrowError(OsiLiveError);

    // 3. Replicate update legitimately updates replicateCount and signed envelope round-trips
    const { event: repEvent } = registry.emitRefreshEvent({
      figureId: 'fig_2',
      panelId: 'panel_2b',
      trigger: 'replicates_updated',
      updatedRecipeSha256: RECIPE_SHA_V3,
      quantDagSha256: 'dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd',
      replicateCount: 6,
      verifiedReceiptJson: receiptTamperedQuant,
    });
    expect(repEvent.revision).toBe(3);
    expect(repEvent.replicateCount).toBe(6);

    const signedBind = await signOsiEnvelope<FigSmithLinkedPanelV2>(
      { sourceApp: 'pixelogy', targetApp: 'figsmith', payload: linkedPanel },
      TEST_SECRET,
    );
    const verifiedBind = await verifyOsiEnvelope<FigSmithLinkedPanelV2>(signedBind, TEST_SECRET);
    expect(verifiedBind.envelope.payload.panelId).toBe('panel_2b');

    // 4. Reject unsafe path traversal on studyPath
    expect(() =>
      createFigSmithLinkedPanelV2({
        ...linkedPanel,
        studyPath: '../../etc/secret.pixelogy-study',
      }),
    ).toThrow();
  });
});

describe('osi-live-v2 Workflow 4: Pixelogy <-> SigCurve SuperPlots & Cell Painting Morphological EC50', () => {
  it('builds SuperPlot sync with nested biological-replicate LME p-value and blocks pseudoreplication', async () => {
    const superPlot = buildSigCurveSuperPlotSyncV2({
      studyId: 'study_autophagy_01',
      studyTitle: 'LC3B Puncta per Cell (Vehicle vs Rapamycin)',
      metricName: 'lc3b_puncta_per_cell',
      metricUnits: 'puncta/cell',
      sourceSha256: IMG_SHA256,
      referenceCondition: 'Vehicle',
      fixedEffectCondition: 'Rapamycin',
      observations: [
        // Donor 1
        { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.1 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.5 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 14.2 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 15.0 },
        // Donor 2
        { condition: 'Vehicle', biologicalReplicateId: 'Donor2', value: 5.0 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor2', value: 5.4 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor2', value: 15.5 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor2', value: 16.1 },
        // Donor 3
        { condition: 'Vehicle', biologicalReplicateId: 'Donor3', value: 3.8 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor3', value: 4.2 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor3', value: 13.8 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor3', value: 14.6 },
      ],
    });

    expect(superPlot.replicateSummaries).toHaveLength(6);
    expect(superPlot.nestedLme.nBiologicalReplicates).toBe(3);
    expect(superPlot.nestedLme.nTotalObjects).toBe(12);
    expect(superPlot.nestedLme.estimate).toBeCloseTo(10.366667, 4);
    expect(superPlot.nestedLme.df).toBe(2);
    expect(superPlot.nestedLme.pValue).toBeGreaterThan(0);
    expect(superPlot.nestedLme.pValue).toBeLessThan(0.01);
    expect(superPlot.nestedLme.multipleTestingMethod).toBe('BH');

    const signed = await signOsiEnvelope(
      { sourceApp: 'pixelogy', targetApp: 'sigcurve', payload: superPlot },
      TEST_SECRET,
    );
    const verified = await verifyOsiEnvelope(signed, TEST_SECRET);
    expect(verified.valid).toBe(true);

    // Pseudoreplication (only 1 biological replicate with many cells) MUST be blocked
    expect(() =>
      buildSigCurveSuperPlotSyncV2({
        studyId: 'study_pseudo',
        studyTitle: 'Single Donor Cells',
        metricName: 'puncta',
        sourceSha256: IMG_SHA256,
        observations: [
          { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.0 },
          { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.2 },
          { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 14.0 },
          { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 14.5 },
        ],
      }),
    ).toThrowError(OsiLiveError);
  });

  it('builds Cell Painting morphological EC50 dose-response sync and flags cytotoxicity', async () => {
    const { payload, summary } = buildSigCurveDoseResponseSyncV2({
      studyId: 'cp_screen_01',
      compoundId: 'BRD-K12345678',
      compoundName: 'Staurosporine',
      concentrationUnit: 'nM',
      distanceMetric: 'mahalanobis',
      sourceSha256: IMG_SHA256,
      points: [
        { concentration: 0.1, biologicalReplicateId: 'Plate1', phenotypicDistance: 0.4, viabilityPct: 99, cellCount: 1200, qcPass: true },
        { concentration: 1.0, biologicalReplicateId: 'Plate1', phenotypicDistance: 1.8, viabilityPct: 95, cellCount: 1140, qcPass: true },
        { concentration: 10.0, biologicalReplicateId: 'Plate1', phenotypicDistance: 6.5, viabilityPct: 82, cellCount: 980, qcPass: true },
        { concentration: 100.0, biologicalReplicateId: 'Plate1', phenotypicDistance: 14.2, viabilityPct: 41, cellCount: 490, qcPass: true },
        { concentration: 1000.0, biologicalReplicateId: 'Plate1', phenotypicDistance: 15.1, viabilityPct: 18, cellCount: 210, qcPass: true },
      ],
      fourPlFit: {
        ec50: 14.8,
        ec50Ci95: [11.2, 19.6],
        hillSlope: 1.35,
        bottom: 0.35,
        top: 15.3,
        rSquared: 0.994,
        converged: true,
        cytotoxicityFlagged: true,
        viabilityIc50: 68.5,
      },
    });

    expect(summary.distinctConcentrations).toBe(5);
    expect(summary.cytotoxicityFlagged).toBe(true);
    expect(summary.minViabilityPct).toBe(18);
    expect(payload.fourPlFit?.ec50).toBeCloseTo(14.8, 4);

    // Fewer than 4 distinct QC-passed concentrations must be rejected for 4PL EC50
    expect(() =>
      buildSigCurveDoseResponseSyncV2({
        studyId: 'cp_too_few',
        compoundId: 'CMP-1',
        compoundName: 'TooFewDoses',
        concentrationUnit: 'uM',
        distanceMetric: 'grit',
        sourceSha256: IMG_SHA256,
        points: [
          { concentration: 1, biologicalReplicateId: 'P1', phenotypicDistance: 0.5, viabilityPct: 100, cellCount: 500, qcPass: true },
          { concentration: 1, biologicalReplicateId: 'P2', phenotypicDistance: 0.6, viabilityPct: 99, cellCount: 510, qcPass: true },
          { concentration: 10, biologicalReplicateId: 'P1', phenotypicDistance: 2.1, viabilityPct: 97, cellCount: 480, qcPass: true },
          { concentration: 100, biologicalReplicateId: 'P1', phenotypicDistance: 8.4, viabilityPct: 91, cellCount: 450, qcPass: true },
        ],
      }),
    ).toThrowError(OsiLiveError);
  });
});

describe('osi-live-v2 Workflow 5: Pixelogy <-> OpenScienceInfra-iOS Apple Pencil Stream & QR Pairing', () => {
  it('completes QR pairing handshake on loopback and decodes all 6 Apple Pencil tools with monotonic seq', async () => {
    const issuedAtMs = Date.parse('2027-01-01T18:30:00.000Z');
    const { challenge, qrUri, hmacSecret } = createIosQrPairingChallengeV2({
      wsUrl: 'ws://127.0.0.1:47881/osi-live-v2',
      nowMs: issuedAtMs,
      ttlMs: 120_000,
    });

    // Reject non-loopback wsUrl in QR pairing challenge
    expect(() =>
      createIosQrPairingChallengeV2({ wsUrl: 'wss://192.168.1.50:47881/osi-live-v2' }),
    ).toThrowError(OsiLiveError);

    const decodedQr = decodeIosPairingQrUri(qrUri);
    expect(decodedQr).toEqual(challenge);
    expect(encodeIosPairingQrUri(decodedQr)).toBe(qrUri);

    const ack = {
      kind: 'ios.qr_pairing_ack.v2' as const,
      sessionId: challenge.sessionId,
      deviceName: 'James iPad Pro 13-inch',
      iosAppVersion: '2.1.0',
      pencilGeneration: 'apple_pencil_pro' as const,
      pairingCodeSha256: sha256Hex(challenge.pairingCode),
      acceptedAtIso: new Date(issuedAtMs + 5_000).toISOString(),
    };

    // Wrong pairing code hash rejected
    expect(() =>
      verifyIosQrPairingAckV2(
        challenge,
        { ...ack, pairingCodeSha256: '0000000000000000000000000000000000000000000000000000000000000000' },
        issuedAtMs + 5_000,
      ),
    ).toThrowError(OsiLiveError);

    // Expired challenge rejected
    expect(() => verifyIosQrPairingAckV2(challenge, ack, issuedAtMs + 180_000)).toThrowError(
      OsiLiveError,
    );

    // Valid pairing handshake succeeds
    const pairedSession = verifyIosQrPairingAckV2(challenge, ack, issuedAtMs + 5_000);
    expect(pairedSession.hmacSecret).toBe(hmacSecret);
    expect(pairedSession.allowedTools).toEqual([...IOS_PENCIL_TOOLS_V2]);

    const stream = new IosPencilStreamSessionV2({
      pairing: pairedSession,
      imageId: 'img_neuron_07',
      imageSha256: IMG_SHA256,
      canvasWidthPx: 1000,
      canvasHeightPx: 500,
    });

    // Decode a `roi_polygon` closed rectangle (0.1..0.5 x, 0.2..0.6 y => 400px x 200px = 80,000 px^2)
    const roiStroke: IosPencilStrokeV2 = {
      kind: 'ios.pencil_stroke.v2',
      sessionId: pairedSession.sessionId,
      imageId: 'img_neuron_07',
      imageSha256: IMG_SHA256,
      strokeId: 'strk_01',
      seq: 1,
      phase: 'ended',
      tool: 'roi_polygon',
      points: [
        { xNorm: 0.1, yNorm: 0.2, pressure: 0.6, altitudeRad: Math.PI / 3, azimuthRad: 0.5, timestampMs: 100 },
        { xNorm: 0.5, yNorm: 0.2, pressure: 0.7, altitudeRad: Math.PI / 3, azimuthRad: 0.5, timestampMs: 120 },
        { xNorm: 0.5, yNorm: 0.6, pressure: 0.8, altitudeRad: Math.PI / 3, azimuthRad: 0.5, timestampMs: 140 },
        { xNorm: 0.1, yNorm: 0.6, pressure: 0.7, altitudeRad: Math.PI / 3, azimuthRad: 0.5, timestampMs: 160 },
      ],
    };

    const signedStrokeEnv = await signOsiEnvelope(
      {
        sourceApp: 'openscienceinfra-ios',
        targetApp: 'pixelogy',
        payload: roiStroke,
        sentAtIso: new Date(issuedAtMs + 10_000).toISOString(),
        seq: 1,
      },
      pairedSession.hmacSecret,
    );
    const verifiedStrokeEnv = await verifyOsiEnvelope<IosPencilStrokeV2>(
      signedStrokeEnv,
      pairedSession.hmacSecret,
      {
        nowMs: issuedAtMs + 10_500,
        expectedSourceApp: 'openscienceinfra-ios',
        expectedTargetApp: 'pixelogy',
        originUrl: pairedSession.wsUrl,
      },
    );

    const ingested = stream.ingestStroke(verifiedStrokeEnv.envelope.payload);
    expect(ingested.accepted).toBe(true);
    expect(ingested.decoded!.boundingBoxPx).toEqual({
      minX: 100,
      minY: 100,
      maxX: 500,
      maxY: 300,
      width: 400,
      height: 200,
    });
    expect(ingested.decoded!.polygonAreaPx2).toBeCloseTo(80_000, 2);
    expect(ingested.decoded!.pathLengthPx).toBeCloseTo(1000, 2);
    expect(ingested.decoded!.meanPressure).toBeCloseTo(0.7, 4);
    expect(ingested.decoded!.meanTiltDeg).toBeCloseTo(30, 1);

    // Out-of-order / duplicate seq dropped
    const duplicate = stream.ingestStroke({ ...roiStroke, seq: 1 });
    expect(duplicate.accepted).toBe(false);
    expect(duplicate.droppedStale).toBe(true);

    // Verify all 6 required tools decode cleanly (`sam2_box`, `sam2_point`, `split_knife`, `merge_lasso`, `neurite_trace`, `roi_polygon`)
    let seq = 2;
    for (const tool of IOS_PENCIL_TOOLS_V2) {
      const s: IosPencilStrokeV2 = {
        kind: 'ios.pencil_stroke.v2',
        sessionId: pairedSession.sessionId,
        imageId: 'img_neuron_07',
        imageSha256: IMG_SHA256,
        strokeId: `strk_${tool}`,
        seq,
        phase: 'ended',
        tool,
        labelClassId: tool === 'sam2_point' ? 1 : undefined,
        points:
          tool === 'sam2_point'
            ? [{ xNorm: 0.25, yNorm: 0.5, pressure: 0.9, altitudeRad: Math.PI / 2, azimuthRad: 0, timestampMs: 200 }]
            : [
                { xNorm: 0.2, yNorm: 0.2, pressure: 0.5, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 200 },
                { xNorm: 0.4, yNorm: 0.2, pressure: 0.8, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 220 },
                { xNorm: 0.4, yNorm: 0.4, pressure: 0.6, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 240 },
              ],
      };
      const direct = decodeIosPencilStrokeV2(s, 1000, 500);
      expect(direct.tool).toBe(tool);
      const res = stream.ingestStroke(s);
      expect(res.accepted).toBe(true);
      seq += 1;
    }
    expect(stream.getLastSeq()).toBe(7);

    // Mismatched sessionId or imageSha256 must throw
    expect(() =>
      stream.ingestStroke({
        ...roiStroke,
        sessionId: 'ios_wrong_session_id',
        seq: 8,
      }),
    ).toThrowError(OsiLiveError);
    expect(() =>
      stream.ingestStroke({
        ...roiStroke,
        imageSha256: 'ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
        seq: 8,
      }),
    ).toThrowError(OsiLiveError);
  });
});

describe('osi-live-v2: Edge Cases & Invariant Hardening', () => {
  it('handles empty FlowCyto gate selection, pStash PASS/PARTIAL overall verdicts + NTC fail, and unpaired SigCurve LME + receipt validation', async () => {
    // 1. Empty FlowCyto gate selection
    const emptyOverlay = applyFlowCytoGateSelectionV2(
      {
        kind: 'flowcyto.push_cells.v2',
        studyId: 's1',
        imageId: 'img1',
        imageSha256: IMG_SHA256,
        pixelSizeUm: 0.5,
        imageWidthPx: 10,
        imageHeightPx: 10,
        channelNames: ['DAPI'],
        featureNames: ['DAPI_mean'],
        cellIds: [1, 2],
        centroidsPx: [
          [1, 1],
          [8, 8],
        ],
        matrix: [[100], [200]],
        chunkIndex: 0,
        totalChunks: 1,
      },
      {
        kind: 'flowcyto.gate_selection.v2',
        imageId: 'img1',
        imageSha256: IMG_SHA256,
        gateId: 'g_empty',
        gatePath: ['CD45+', 'Rare+'],
        selectedCellIds: [],
        colorHex: '#CC79A7',
        opacity: 0.7,
        seq: 1,
        interactionState: 'dragging',
        stats: { totalEvents: 2, gatedEvents: 0, pctOfTotal: 0, medianByChannel: {} },
      },
    );
    expect(emptyOverlay.spatialSummary.matchedCells).toBe(0);
    expect(emptyOverlay.spatialSummary.centroidMeanUm).toBeNull();
    expect(emptyOverlay.spatialSummary.boundingBoxUm).toBeNull();
    expect(emptyOverlay.spatialSummary.meanNearestNeighborUm).toBeNull();
    expect(emptyOverlay.spatialSummary.clarkEvansR).toBeNull();

    // 2. pStash 3-fragment partial digest overall PARTIAL_DIGEST verdict & NTC contamination FAIL
    const pngBytes = new Uint8Array([1, 2, 3, 4, 5, 6]);
    const thumb = {
      mimeType: 'image/png' as const,
      widthPx: 100,
      heightPx: 80,
      sha256: sha256Hex(pngBytes),
      dataBase64: Buffer.from(pngBytes).toString('base64'),
    };
    const partialRes = verifyGelAgainstPStashDigestV2({
      expectedDigest: {
        kind: 'pstash.expected_digest.v2',
        assayId: 'triple_cut_01',
        studyTitle: 'Triple Digest Partial',
        tolerancePct: 5,
        minPeakSnr: 3.5,
        lanes: [
          {
            laneIndex: 1,
            constructId: 'c_triple',
            constructName: 'Triple Cut Construct',
            assayKind: 'restriction_digest',
            expectedFragmentsBp: [3000, 1500, 700],
            expectedTotalSizeBp: 5200,
            isUncutControl: false,
          },
        ],
      },
      rawGelSha256: RAW_GEL_SHA256,
      calibrationR2: 0.999,
      thumbnail: thumb,
      observedLanes: [{ laneIndex: 1, bands: [{ sizeBp: 4510, snr: 14 }, { sizeBp: 704, snr: 16 }] }],
    });
    expect(partialRes.overallVerdict).toBe('PARTIAL_DIGEST');
    expect(partialRes.lanes[0]!.partialDigestBands[0]!.constituentFragmentsBp).toEqual([3000, 1500]);

    const ntcFail = verifyGelAgainstPStashDigestV2({
      expectedDigest: {
        kind: 'pstash.expected_digest.v2',
        assayId: 'ntc_check',
        studyTitle: 'NTC Contamination Test',
        tolerancePct: 5,
        minPeakSnr: 3.5,
        lanes: [
          {
            laneIndex: 1,
            constructId: 'ntc',
            constructName: 'Water NTC',
            assayKind: 'negative_control',
            expectedFragmentsBp: [],
            isUncutControl: false,
          },
        ],
      },
      rawGelSha256: RAW_GEL_SHA256,
      calibrationR2: 0.999,
      thumbnail: thumb,
      observedLanes: [{ laneIndex: 1, bands: [{ sizeBp: 1150, snr: 11 }] }],
    });
    expect(ntcFail.overallVerdict).toBe('FAIL');
    expect(ntcFail.lanes[0]!.verdict).toBe('FAIL');

    // 3. Unpaired biological replicates in SigCurve SuperPlot sync (Welch path)
    const unpaired = buildSigCurveSuperPlotSyncV2({
      studyId: 'unpaired_01',
      studyTitle: 'Unpaired Cohort',
      metricName: 'area_um2',
      sourceSha256: IMG_SHA256,
      observations: [
        { condition: 'Control', biologicalReplicateId: 'Ctrl_1', value: 100 },
        { condition: 'Control', biologicalReplicateId: 'Ctrl_1', value: 104 },
        { condition: 'Control', biologicalReplicateId: 'Ctrl_2', value: 98 },
        { condition: 'Control', biologicalReplicateId: 'Ctrl_2', value: 102 },
        { condition: 'Drug', biologicalReplicateId: 'Drug_1', value: 145 },
        { condition: 'Drug', biologicalReplicateId: 'Drug_1', value: 151 },
        { condition: 'Drug', biologicalReplicateId: 'Drug_2', value: 148 },
        { condition: 'Drug', biologicalReplicateId: 'Drug_2', value: 152 },
      ],
    });
    expect(unpaired.nestedLme.nBiologicalReplicates).toBe(4);
    expect(unpaired.nestedLme.estimate).toBeCloseTo(48, 4);
    expect(unpaired.nestedLme.pValue).toBeLessThan(0.01);

    // 4. FigSmith rejects tampered receipt sourceSha256
    expect(() =>
      createFigSmithLinkedPanelV2({
        figureId: 'fig_1',
        panelId: 'p1',
        panelLabel: 'a',
        studyPath: 'demo.pixelogy-study',
        sourceSha256: IMG_SHA256,
        quantDagSha256: QUANT_DAG_SHA256,
        recipeSha256: RECIPE_SHA_V1,
        displayLutSpec: {
          paletteId: 'okabe-ito',
          channels: [{ channelIndex: 0, name: 'DAPI', colorHex: '#56B4E9', minVal: 0, maxVal: 1000, gamma: 1, visible: true }],
        },
        scaleBarSpec: {
          physicalLength: 20,
          unit: 'um',
          umPerPx: null,
          calibrationStatus: 'refused',
          position: 'bottom_right',
          colorHex: '#FFFFFF',
          showLabel: true,
        },
        verifiedReceiptJson: JSON.stringify({
          sourceSha256: '0000000000000000000000000000000000000000000000000000000000000000',
          quantDagSha256: QUANT_DAG_SHA256,
        }),
      }),
    ).toThrowError(OsiLiveError);
  });
});
