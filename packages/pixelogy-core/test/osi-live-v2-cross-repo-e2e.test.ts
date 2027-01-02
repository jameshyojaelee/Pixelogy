import crypto from 'node:crypto';
import { afterEach, describe, expect, it } from 'vitest';
import {
  CaptureCalibrationReferenceV2Schema,
  FigSmithPanelLinkRegistry,
  FlowCytoBackGatingSessionV2,
  IOS_PENCIL_GENERATIONS_V2,
  IosPencilGenerationV2Schema,
  IosPencilStreamSessionV2,
  OSI_LIVE_V2_APPS,
  OSI_LIVE_V2_BIOSUITE_HTTP_PATH,
  OSI_LIVE_V2_PORTS,
  OSI_LIVE_V2_PROTOCOL,
  OsiLiveError,
  OsiLiveV2LoopbackClient,
  OsiLiveV2LoopbackServer,
  OsiReplayGuard,
  PLATE_96_SPAN_AXES_V2,
  Plate96SpanAxisV2Schema,
  buildSigCurveDoseResponseSyncV2,
  buildSigCurveSuperPlotSyncV2,
  canonicalJson,
  createFigSmithLinkedPanelV2,
  createIosQrPairingChallengeV2,
  decodeIosPairingQrUri,
  sha256Hex,
  signOsiEnvelope,
  signOsiHttpHeaders,
  verifyGelAgainstPStashDigestV2,
  verifyIosQrPairingAckV2,
  verifyOsiEnvelope,
  verifyOsiHttpHeaders,
  type FigSmithLinkedPanelV2,
  type FigSmithPanelRefreshEventV2,
  type FlowCytoGateSelectionV2,
  type FlowCytoPushCellsV2,
  type IosPencilStrokeV2,
  type IosQrPairingAckV2,
  type OsiLiveV2Ack,
  type OsiSignedEnvelopeV2,
  type PStashExpectedDigestV2,
  type PixelogyGelVerificationV2,
  type SigCurveDoseResponseSyncV2,
  type SigCurveSuperPlotSyncV2,
} from '../src/index.js';

const TEST_SECRET = 'osi-live-v2-loopback-hmac-secret-key-0123456789abcdef';
const IMG_SHA256 = 'a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0';
const RAW_GEL_SHA256 = '11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff';
const QUANT_DAG_SHA256 = '99887766554433221100ffeeddccbbaa99887766554433221100ffeeddccbbaa';
const RECIPE_SHA_V1 = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
const RECIPE_SHA_V2 = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
const RECIPE_SHA_V3 = 'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc';

const activeServers: OsiLiveV2LoopbackServer[] = [];

async function startServer(
  opts: ConstructorParameters<typeof OsiLiveV2LoopbackServer>[0],
): Promise<OsiLiveV2LoopbackServer> {
  const srv = new OsiLiveV2LoopbackServer(opts);
  await srv.start();
  activeServers.push(srv);
  return srv;
}

afterEach(async () => {
  while (activeServers.length > 0) {
    const srv = activeServers.pop()!;
    await srv.close();
  }
});

describe('osi-live-v2 Cross-Repo Parity & Canonical Constants', () => {
  it('matches canonical OSI suite port assignments across all 5 merged sibling repos + Pixelogy', () => {
    expect(OSI_LIVE_V2_PORTS).toEqual({
      pstash: 47821,
      flowcyto: 47831,
      sigcurve: 47841,
      pixelogy: 47851,
      figsmith: 47861,
      'openscienceinfra-ios': 47881,
    });
    expect(OSI_LIVE_V2_APPS).toEqual([
      'pixelogy',
      'flowcyto',
      'pstash',
      'figsmith',
      'sigcurve',
      'openscienceinfra-ios',
    ]);
  });

  it('matches Rust osi_live_v2.rs bit-for-bit on canonical JSON, 663899b snake_case enums, and HMAC-SHA256', async () => {
    // Verify all 6 exact OpenScienceInfra-iOS 663899b snake_case wire enum literals
    expect(IOS_PENCIL_GENERATIONS_V2).toContain('apple_pencil_1');
    expect(IOS_PENCIL_GENERATIONS_V2).toContain('apple_pencil_2');
    expect(PLATE_96_SPAN_AXES_V2).toContain('well_span_12_cols');
    expect(PLATE_96_SPAN_AXES_V2).toContain('well_span_8_rows');
    expect(IosPencilGenerationV2Schema.parse('apple_pencil_1')).toBe('apple_pencil_1');
    expect(IosPencilGenerationV2Schema.parse('apple_pencil_2')).toBe('apple_pencil_2');
    expect(IosPencilGenerationV2Schema.safeParse('apple_pencil1').success).toBe(false);
    expect(Plate96SpanAxisV2Schema.parse('well_span_12_cols')).toBe('well_span_12_cols');
    expect(Plate96SpanAxisV2Schema.parse('well_span_8_rows')).toBe('well_span_8_rows');
    expect(Plate96SpanAxisV2Schema.safeParse('well_span12_cols').success).toBe(false);

    const petriRef = CaptureCalibrationReferenceV2Schema.parse({
      kind: 'petri_dish_90mm',
      measuredDiameterPx: 1800,
      diameterMm: 90,
    });
    expect(petriRef.kind).toBe('petri_dish_90mm');

    const plateRef = CaptureCalibrationReferenceV2Schema.parse({
      kind: 'plate_96_well',
      measuredSpanPx: 1980,
      spanAxis: 'well_span_12_cols',
    });
    expect(plateRef.kind).toBe('plate_96_well');

    // Exact frozen envelope matching Rust test `cross_language_canonical_json_and_hmac_vector_matches_typescript`
    const payload: IosQrPairingAckV2 = {
      kind: 'ios.qr_pairing_ack.v2',
      sessionId: 'ios_cross_lang_session_001',
      deviceName: 'Lab iPad Pro',
      iosAppVersion: '2.1.0',
      pencilGeneration: 'apple_pencil_2',
      pairingCodeSha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      acceptedAtIso: '2027-01-01T18:00:00.000Z',
      calibrationReference: {
        kind: 'plate_96_well',
        measuredSpanPx: 1980.0,
        spanAxis: 'well_span_12_cols',
      },
    };

    const signed = await signOsiEnvelope(
      {
        sourceApp: 'openscienceinfra-ios',
        targetApp: 'pixelogy',
        payload,
        envelopeId: 'osi_cross_vec_001',
        sentAtIso: '2027-01-01T18:00:00.000Z',
        nonce: 'crossLangTestNonce_0123456789ab',
        seq: 1,
      },
      TEST_SECRET,
    );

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
    const canon = canonicalJson(unsigned);
    expect(canon).toContain('"measuredSpanPx":1980');
    expect(canon).toContain('"pencilGeneration":"apple_pencil_2"');
    expect(canon).toContain('"kind":"plate_96_well"');
    expect(canon).toContain('"spanAxis":"well_span_12_cols"');

    const nodeDigest = crypto
      .createHmac('sha256', TEST_SECRET)
      .update(`${OSI_LIVE_V2_PROTOCOL}\n${canon}`)
      .digest('hex');
    expect(signed.hmacSha256).toBe(nodeDigest);
    // Bit-identical to Rust `osi_live_v2.rs::tests::cross_language_canonical_json_and_hmac_vector_matches_typescript`
    expect(signed.hmacSha256).toBe(
      'a7cf97a3ecacf0432a8970103ad0dbe49d4d60a1c67a2687a79c8319e9310fe0',
    );
  });
});

describe('osi-live-v2 Cross-Repo Live Loopback E2E (All 5 Approved Sibling Loops)', () => {
  it('Loop 1 — Pixelogy <-> FlowCyto (:47831 contract): bidirectional spatial back-gating over real 127.0.0.1 HTTP & WS', async () => {
    const flowcytoServer = await startServer({
      app: 'flowcyto',
      secret: TEST_SECRET,
      onEnvelope: async (verified) => {
        if (verified.envelope.payload.kind !== 'flowcyto.push_cells.v2') return;
        const pushed = verified.envelope.payload;
        // Gate CD45 > 4000 && PD1 > 2000 (cells 10 & 20)
        const selectedCellIds = pushed.cellIds.filter((_, idx) => {
          const row = pushed.matrix[idx]!;
          return row[0]! > 4000 && row[2]! > 2000;
        });
        const gatePayload: FlowCytoGateSelectionV2 = {
          kind: 'flowcyto.gate_selection.v2',
          imageId: pushed.imageId,
          imageSha256: pushed.imageSha256,
          gateId: 'gate_cd8_pd1_live',
          gatePath: ['CD45+', 'CD8+', 'PD1+'],
          selectedCellIds,
          colorHex: '#009E73',
          opacity: 0.9,
          seq: (verified.envelope.seq ?? 0) + 1,
          interactionState: 'committed',
          stats: {
            totalEvents: pushed.cellIds.length,
            gatedEvents: selectedCellIds.length,
            pctOfTotal: (selectedCellIds.length / pushed.cellIds.length) * 100,
            pctOfParent: 66.67,
            medianByChannel: { CD45: 5000, CD8: 4000, PD1: 2700 },
          },
        };
        return signOsiEnvelope(
          {
            sourceApp: 'flowcyto',
            targetApp: 'pixelogy',
            payload: gatePayload,
            seq: gatePayload.seq,
          },
          TEST_SECRET,
        );
      },
    });

    const pushCells: FlowCytoPushCellsV2 = {
      kind: 'flowcyto.push_cells.v2',
      studyId: 'study_melanoma_e2e',
      imageId: 'img_fov_04',
      imageSha256: IMG_SHA256,
      pixelSizeUm: 0.5,
      imageWidthPx: 4,
      imageHeightPx: 4,
      channelNames: ['DAPI', 'CD45', 'CD8', 'PD1'],
      featureNames: ['CD45_mean', 'CD8_mean', 'PD1_mean'],
      cellIds: [10, 20, 30, 40],
      centroidsPx: [
        [0, 0],
        [2, 0],
        [0, 2],
        [3, 3],
      ],
      matrix: [
        [5200, 4100, 2900],
        [4800, 3900, 2500],
        [5100, 4300, 120],
        [110, 80, 50],
      ],
      chunkIndex: 0,
      totalChunks: 1,
    };

    const pixelogyClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'pixelogy',
      secret: TEST_SECRET,
    });

    // 1A. Real 127.0.0.1 HTTP round-trip
    const httpRes = await pixelogyClient.signAndSendHttp<
      FlowCytoPushCellsV2,
      FlowCytoGateSelectionV2
    >(flowcytoServer.httpUrl, {
      targetApp: 'flowcyto',
      payload: pushCells,
      seq: 1,
    });
    expect(httpRes.statusCode).toBe(200);
    expect(httpRes.ack.ok).toBe(true);
    expect(httpRes.verifiedReply?.valid).toBe(true);

    const labelMap = new Uint32Array([
      10, 10, 20, 20,
      10, 0, 20, 0,
      30, 30, 0, 40,
      30, 0, 40, 40,
    ]);
    const session = new FlowCytoBackGatingSessionV2(pushCells);
    const applied = session.applyGateSelection(httpRes.verifiedReply!.envelope.payload, {
      labelMap,
    });
    expect(applied.applied).toBe(true);
    expect(applied.overlay!.selectedCellIds).toEqual([10, 20]);
    expect(applied.overlay!.viewportMaskBinary!.reduce((a, b) => a + b, 0)).toBe(6);

    // 1B. Real 127.0.0.1 RFC 6455 WebSocket bidirectional round-trip
    const ws = await pixelogyClient.connectWebSocket(flowcytoServer.wsUrl);
    try {
      const wsEnv = await signOsiEnvelope(
        { sourceApp: 'pixelogy', targetApp: 'flowcyto', payload: pushCells, seq: 10 },
        TEST_SECRET,
      );
      ws.sendEnvelope(wsEnv);
      const wsAck = await ws.nextJson<OsiLiveV2Ack>();
      expect(wsAck.ok).toBe(true);
      expect(wsAck.envelopeId).toBe(wsEnv.envelopeId);

      const wsReplyRaw = await ws.nextJson<OsiSignedEnvelopeV2<FlowCytoGateSelectionV2>>();
      const verifiedWsReply = await verifyOsiEnvelope<FlowCytoGateSelectionV2>(
        wsReplyRaw,
        TEST_SECRET,
        { expectedSourceApp: 'flowcyto', expectedTargetApp: 'pixelogy' },
      );
      expect(verifiedWsReply.envelope.payload.seq).toBe(11);
      expect(verifiedWsReply.envelope.payload.selectedCellIds).toEqual([10, 20]);
    } finally {
      await ws.close();
    }
  });

  it('Loop 2 — Pixelogy <-> pStash (:47821 contract): cloning-to-gel verification over real 127.0.0.1 HTTP & WS', async () => {
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 7, 8, 9, 10]);
    const thumbBase64 = Buffer.from(fakePng).toString('base64');
    const thumbSha = sha256Hex(fakePng);

    const pixelogyServer = await startServer({
      app: 'pixelogy',
      secret: TEST_SECRET,
      onEnvelope: async (verified) => {
        if (verified.envelope.payload.kind !== 'pstash.expected_digest.v2') return;
        const verdict = verifyGelAgainstPStashDigestV2({
          expectedDigest: verified.envelope.payload,
          rawGelSha256: RAW_GEL_SHA256,
          calibrationR2: 0.9991,
          thumbnail: {
            mimeType: 'image/png',
            widthPx: 320,
            heightPx: 180,
            sha256: thumbSha,
            dataBase64: thumbBase64,
          },
          observedLanes: [
            { laneIndex: 1, bands: [{ sizeBp: 4688, snr: 19 }, { sizeBp: 716, snr: 14 }] },
            { laneIndex: 2, bands: [{ sizeBp: 5412, snr: 13 }, { sizeBp: 4675, snr: 17 }, { sizeBp: 722, snr: 12 }] },
            { laneIndex: 3, bands: [] },
          ],
        });
        return signOsiEnvelope(
          { sourceApp: 'pixelogy', targetApp: 'pstash', payload: verdict },
          TEST_SECRET,
        );
      },
    });

    const expectedDigest: PStashExpectedDigestV2 = {
      kind: 'pstash.expected_digest.v2',
      assayId: 'pstash_clone_loop_01',
      studyTitle: 'pLenti-GFP EcoRI/NotI Live Verification',
      gelPercentAgarose: 1.0,
      tolerancePct: 6.0,
      minPeakSnr: 3.5,
      lanes: [
        {
          laneIndex: 1,
          constructId: 'clone_pass',
          constructName: 'Clone 1',
          assayKind: 'restriction_digest',
          enzymes: ['EcoRI', 'NotI'],
          expectedFragmentsBp: [4680, 720],
          expectedTotalSizeBp: 5400,
          isUncutControl: false,
        },
        {
          laneIndex: 2,
          constructId: 'clone_partial',
          constructName: 'Clone 2',
          assayKind: 'restriction_digest',
          enzymes: ['EcoRI', 'NotI'],
          expectedFragmentsBp: [4680, 720],
          expectedTotalSizeBp: 5400,
          isUncutControl: false,
        },
        {
          laneIndex: 3,
          constructId: 'ntc',
          constructName: 'Water NTC',
          assayKind: 'negative_control',
          expectedFragmentsBp: [],
          isUncutControl: false,
        },
      ],
    };

    const pstashClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'pstash',
      secret: TEST_SECRET,
    });

    const res = await pstashClient.signAndSendHttp<
      PStashExpectedDigestV2,
      PixelogyGelVerificationV2
    >(pixelogyServer.httpUrl, {
      targetApp: 'pixelogy',
      payload: expectedDigest,
    });

    expect(res.statusCode).toBe(200);
    expect(res.ack.ok).toBe(true);
    const verification = res.verifiedReply!.envelope.payload;
    expect(verification.overallVerdict).toBe('PARTIAL_DIGEST');
    expect(verification.lanes.find((l) => l.laneIndex === 1)!.verdict).toBe('PASS');
    expect(verification.lanes.find((l) => l.laneIndex === 2)!.verdict).toBe('PARTIAL_DIGEST');
    expect(verification.lanes.find((l) => l.laneIndex === 3)!.verdict).toBe('PASS');
    expect(verification.thumbnail.sha256).toBe(thumbSha);
  });

  it('Loop 3 — Pixelogy <-> FigSmith (:47861 contract): recipe-linked panel bind + live refresh + X-OSI-* header auth + Display != Quantification', async () => {
    const boundPanels = new Map<string, FigSmithLinkedPanelV2>();
    const refreshEvents: FigSmithPanelRefreshEventV2[] = [];

    const figsmithServer = await startServer({
      app: 'figsmith',
      secret: TEST_SECRET,
      onEnvelope: async (verified) => {
        if (verified.envelope.payload.kind === 'figsmith.linked_panel.v2') {
          boundPanels.set(verified.envelope.payload.panelId, verified.envelope.payload);
        } else if (verified.envelope.payload.kind === 'figsmith.panel_refresh.v2') {
          refreshEvents.push(verified.envelope.payload);
        }
      },
    });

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

    const panelImgBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);
    const linkedPanel: FigSmithLinkedPanelV2 = {
      ...createFigSmithLinkedPanelV2({
        figureId: 'fig_3',
        panelId: 'panel_3a',
        panelLabel: 'a',
        studyPath: 'studies/masld_fibrosis.pixelogy-study',
        sourceSha256: IMG_SHA256,
        quantDagSha256: QUANT_DAG_SHA256,
        recipeSha256: RECIPE_SHA_V1,
        displayLutSpec: {
          paletteId: 'okabe-ito',
          channels: [
            { channelIndex: 0, name: 'DAPI', colorHex: '#56B4E9', minVal: 100, maxVal: 4000, gamma: 1, visible: true },
            { channelIndex: 1, name: 'COL1A1', colorHex: '#E69F00', minVal: 150, maxVal: 8000, gamma: 1, visible: true },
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
      }),
      replicateCount: 4,
      imagePayload: {
        mimeType: 'image/png',
        widthPx: 512,
        heightPx: 512,
        sha256: sha256Hex(panelImgBytes),
        dataBase64: Buffer.from(panelImgBytes).toString('base64'),
      },
    };

    const registry = new FigSmithPanelLinkRegistry();
    registry.bindPanel(linkedPanel);

    const pixelogyClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'pixelogy',
      secret: TEST_SECRET,
    });

    // POST to FigSmith's `/api/biosuite/osi-live-v2` with BOTH header-based & envelope-body HMAC-SHA256 auth
    const bindRes = await pixelogyClient.signAndSendHttp(
      figsmithServer.biosuiteHttpUrl,
      { targetApp: 'figsmith', payload: linkedPanel },
      { includeHeaderAuth: true },
    );
    expect(bindRes.statusCode).toBe(200);
    expect(bindRes.ack.ok).toBe(true);
    expect(boundPanels.get('panel_3a')?.imagePayload?.sha256).toBe(sha256Hex(panelImgBytes));
    expect(boundPanels.get('panel_3a')?.replicateCount).toBe(4);

    // Emit Okabe-Ito display refresh preserving quantDagSha256
    const { event: refreshEvent } = registry.emitRefreshEvent({
      figureId: 'fig_3',
      panelId: 'panel_3a',
      trigger: 'okabe_ito_palette_updated',
      updatedRecipeSha256: RECIPE_SHA_V2,
      displayLutSpec: {
        paletteId: 'okabe-ito',
        channels: [
          { channelIndex: 0, name: 'DAPI', colorHex: '#0072B2', minVal: 100, maxVal: 4000, gamma: 1, visible: true },
          { channelIndex: 1, name: 'COL1A1', colorHex: '#D55E00', minVal: 150, maxVal: 8000, gamma: 1, visible: true },
        ],
      },
      verifiedReceiptJson: receiptV2,
    });

    const refreshRes = await pixelogyClient.signAndSendHttp(
      figsmithServer.biosuiteHttpUrl,
      { targetApp: 'figsmith', payload: refreshEvent },
      { includeHeaderAuth: true },
    );
    expect(refreshRes.statusCode).toBe(200);
    expect(refreshEvents).toHaveLength(1);
    expect(refreshEvents[0]!.quantDagUnchanged).toBe(true);

    // Verify header auth helper directly
    const hdrs = await signOsiHttpHeaders({
      method: 'POST',
      path: OSI_LIVE_V2_BIOSUITE_HTTP_PATH,
      sourceApp: 'pixelogy',
      secret: TEST_SECRET,
    });
    const hdrCheck = await verifyOsiHttpHeaders({
      method: 'POST',
      path: OSI_LIVE_V2_BIOSUITE_HTTP_PATH,
      headers: hdrs,
      secret: TEST_SECRET,
      selfApp: 'figsmith',
      replayGuard: new OsiReplayGuard(),
    });
    expect(hdrCheck.sourceApp).toBe('pixelogy');
  });

  it('Loop 4 — Pixelogy <-> SigCurve (:47841 contract): SuperPlots nested LME + 4PL EC50 round-trip over 127.0.0.1', async () => {
    const sigcurveServer = await startServer({
      app: 'sigcurve',
      secret: TEST_SECRET,
      onEnvelope: async (verified) => {
        if (verified.envelope.payload.kind === 'sigcurve.dose_response_sync.v2') {
          const inbound = verified.envelope.payload;
          const fittedReply: SigCurveDoseResponseSyncV2 = {
            ...inbound,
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
          };
          return signOsiEnvelope(
            { sourceApp: 'sigcurve', targetApp: 'pixelogy', payload: fittedReply },
            TEST_SECRET,
          );
        }
        return undefined;
      },
    });

    const pixelogyClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'pixelogy',
      secret: TEST_SECRET,
    });

    const superPlot: SigCurveSuperPlotSyncV2 = buildSigCurveSuperPlotSyncV2({
      studyId: 'study_autophagy_e2e',
      studyTitle: 'LC3B Puncta SuperPlot',
      metricName: 'lc3b_puncta_per_cell',
      metricUnits: 'puncta/cell',
      sourceSha256: IMG_SHA256,
      referenceCondition: 'Vehicle',
      fixedEffectCondition: 'Rapamycin',
      observations: [
        { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.1 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor1', value: 4.5 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 14.2 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor1', value: 15.0 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor2', value: 5.0 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor2', value: 5.4 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor2', value: 15.5 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor2', value: 16.1 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor3', value: 3.8 },
        { condition: 'Vehicle', biologicalReplicateId: 'Donor3', value: 4.2 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor3', value: 13.8 },
        { condition: 'Rapamycin', biologicalReplicateId: 'Donor3', value: 14.6 },
      ],
    });

    const spRes = await pixelogyClient.signAndSendHttp(sigcurveServer.httpUrl, {
      targetApp: 'sigcurve',
      payload: superPlot,
    });
    expect(spRes.statusCode).toBe(200);
    expect(spRes.ack.ok).toBe(true);

    const { payload: drPayload } = buildSigCurveDoseResponseSyncV2({
      studyId: 'cp_screen_e2e',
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
    });

    const drRes = await pixelogyClient.signAndSendHttp<
      SigCurveDoseResponseSyncV2,
      SigCurveDoseResponseSyncV2
    >(sigcurveServer.httpUrl, {
      targetApp: 'sigcurve',
      payload: drPayload,
    });
    expect(drRes.statusCode).toBe(200);
    expect(drRes.verifiedReply!.envelope.payload.fourPlFit?.ec50).toBeCloseTo(14.8, 4);
    expect(drRes.verifiedReply!.envelope.payload.fourPlFit?.cytotoxicityFlagged).toBe(true);
  });

  it('Loop 5 — Pixelogy <-> OpenScienceInfra-iOS (:47881 contract): QR pairing + 663899b enums + Apple Pencil strokes over real 127.0.0.1 WS', async () => {
    const nowMs = Date.now();
    let pairedSession: ReturnType<typeof verifyIosQrPairingAckV2> | null = null;
    let strokeSession: IosPencilStreamSessionV2 | null = null;
    const decodedTools: string[] = [];

    // Start Pixelogy loopback server first so QR challenge carries the live ephemeral loopback wsUrl
    const challengeHolder: { challenge?: ReturnType<typeof createIosQrPairingChallengeV2>['challenge'] } = {};

    const pixelogyServer = await startServer({
      app: 'pixelogy',
      secret: TEST_SECRET,
      onEnvelope: async (verified) => {
        if (verified.envelope.payload.kind === 'ios.qr_pairing_ack.v2') {
          pairedSession = verifyIosQrPairingAckV2(
            challengeHolder.challenge!,
            verified.envelope.payload,
            Date.now(),
          );
          strokeSession = new IosPencilStreamSessionV2({
            pairing: pairedSession,
            imageId: 'img_brain_slice_01',
            imageSha256: IMG_SHA256,
            canvasWidthPx: 2048,
            canvasHeightPx: 1536,
          });
        } else if (verified.envelope.payload.kind === 'ios.pencil_stroke.v2' && strokeSession) {
          const ingested = strokeSession.ingestStroke(verified.envelope.payload);
          if (ingested.accepted && ingested.decoded) {
            decodedTools.push(ingested.decoded.tool);
          }
        }
      },
    });

    const { challenge, qrUri } = createIosQrPairingChallengeV2({
      wsUrl: pixelogyServer.wsUrl,
      nowMs,
      ttlMs: 120_000,
    });
    challengeHolder.challenge = challenge;

    // iOS companion scans QR URI & extracts pairing session
    const scanned = decodeIosPairingQrUri(qrUri);
    expect(scanned.wsUrl).toBe(pixelogyServer.wsUrl);

    const iosClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'openscienceinfra-ios',
      secret: TEST_SECRET,
    });

    // Test both apple_pencil_1 + petri_dish_90mm AND apple_pencil_2 + plate_96_well (well_span_8_rows / well_span_12_cols)
    const ack1: IosQrPairingAckV2 = {
      kind: 'ios.qr_pairing_ack.v2',
      sessionId: scanned.sessionId,
      deviceName: 'Bench iPad Air (Gen 1 Pencil)',
      iosAppVersion: '2.1.0',
      pencilGeneration: 'apple_pencil_1',
      pairingCodeSha256: sha256Hex(scanned.pairingCode),
      acceptedAtIso: new Date().toISOString(),
      calibrationReference: {
        kind: 'petri_dish_90mm',
        measuredDiameterPx: 1800,
        diameterMm: 90,
      },
    };
    const ackHttpRes = await iosClient.signAndSendHttp(pixelogyServer.httpUrl, {
      targetApp: 'pixelogy',
      payload: ack1,
    });
    expect(ackHttpRes.statusCode).toBe(200);
    expect(pairedSession!.pencilGeneration).toBe('apple_pencil_1');

    // Now stream Apple Pencil strokes over real RFC 6455 loopback WebSocket
    const ws = await iosClient.connectWebSocket(scanned.wsUrl);
    try {
      const ack2: IosQrPairingAckV2 = {
        kind: 'ios.qr_pairing_ack.v2',
        sessionId: scanned.sessionId,
        deviceName: 'Bench iPad Pro (Gen 2 Pencil)',
        iosAppVersion: '2.1.0',
        pencilGeneration: 'apple_pencil_2',
        pairingCodeSha256: sha256Hex(scanned.pairingCode),
        acceptedAtIso: new Date().toISOString(),
        calibrationReference: {
          kind: 'plate_96_well',
          measuredSpanPx: 1260,
          spanAxis: 'well_span_8_rows',
        },
      };
      ws.sendEnvelope(
        await signOsiEnvelope(
          { sourceApp: 'openscienceinfra-ios', targetApp: 'pixelogy', payload: ack2, seq: 1 },
          TEST_SECRET,
        ),
      );
      expect((await ws.nextJson<OsiLiveV2Ack>()).ok).toBe(true);
      expect(pairedSession!.pencilGeneration).toBe('apple_pencil_2');

      const strokes: IosPencilStrokeV2[] = [
        {
          kind: 'ios.pencil_stroke.v2',
          sessionId: scanned.sessionId,
          imageId: 'img_brain_slice_01',
          imageSha256: IMG_SHA256,
          strokeId: 'stroke_box',
          seq: 1,
          phase: 'ended',
          tool: 'sam2_box',
          points: [
            { xNorm: 0.1, yNorm: 0.2, pressure: 0.5, altitudeRad: 1.1, azimuthRad: 0.3, timestampMs: 10 },
            { xNorm: 0.4, yNorm: 0.6, pressure: 0.7, altitudeRad: 1.1, azimuthRad: 0.3, timestampMs: 40 },
          ],
        },
        {
          kind: 'ios.pencil_stroke.v2',
          sessionId: scanned.sessionId,
          imageId: 'img_brain_slice_01',
          imageSha256: IMG_SHA256,
          strokeId: 'stroke_lasso',
          seq: 2,
          phase: 'ended',
          tool: 'merge_lasso',
          points: [
            { xNorm: 0.2, yNorm: 0.2, pressure: 0.8, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 60 },
            { xNorm: 0.5, yNorm: 0.2, pressure: 0.8, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 80 },
            { xNorm: 0.5, yNorm: 0.5, pressure: 0.8, altitudeRad: 1.0, azimuthRad: 0.2, timestampMs: 100 },
          ],
        },
      ];

      for (const stroke of strokes) {
        const env = await signOsiEnvelope(
          { sourceApp: 'openscienceinfra-ios', targetApp: 'pixelogy', payload: stroke, seq: stroke.seq },
          TEST_SECRET,
        );
        ws.sendEnvelope(env);
        const ack = await ws.nextJson<OsiLiveV2Ack>();
        expect(ack.ok).toBe(true);
      }

      expect(decodedTools).toEqual(['sam2_box', 'merge_lasso']);
      expect(strokeSession!.getLastSeq()).toBe(2);
    } finally {
      await ws.close();
    }
  });
});

describe('osi-live-v2 Negative Security Tests (Live Loopback HTTP & WebSocket)', () => {
  it('rejects invalid HMAC, expired/future timestamps, replayed nonces, non-loopback URLs, air-gapped traffic, and excluded peers', async () => {
    const fixedNowMs = Date.parse('2027-01-01T19:00:00.000Z');
    const replayGuard = new OsiReplayGuard({ maxAgeMs: 5 * 60 * 1000 });
    const server = await startServer({
      app: 'pixelogy',
      secret: TEST_SECRET,
      replayGuard,
      nowMs: () => fixedNowMs,
    });

    const client = new OsiLiveV2LoopbackClient({
      sourceApp: 'flowcyto',
      secret: TEST_SECRET,
    });

    const basePayload: FlowCytoGateSelectionV2 = {
      kind: 'flowcyto.gate_selection.v2',
      imageId: 'img_sec_01',
      imageSha256: IMG_SHA256,
      gateId: 'g_sec',
      gatePath: ['All'],
      selectedCellIds: [1, 2],
      colorHex: '#56B4E9',
      opacity: 0.8,
      seq: 1,
      interactionState: 'committed',
      stats: { totalEvents: 2, gatedEvents: 2, pctOfTotal: 100, medianByChannel: {} },
    };

    const validEnv = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload: basePayload,
        sentAtIso: new Date(fixedNowMs).toISOString(),
        seq: 1,
      },
      TEST_SECRET,
    );

    // 1. Invalid HMAC signature (payload tampered) -> HTTP 401 & replay cache NOT poisoned
    const tamperedPayload = {
      ...validEnv,
      payload: { ...validEnv.payload, selectedCellIds: [1, 2, 999] },
    };
    const rTampered = await client.sendHttpEnvelope(server.httpUrl, tamperedPayload);
    expect(rTampered.statusCode).toBe(401);
    expect(rTampered.ack.ok).toBe(false);
    expect(rTampered.ack.code).toBe('OSI_INVALID_SIGNATURE');
    expect(replayGuard.size).toBe(0);

    // 2. Invalid HMAC signature (wrong secret) -> HTTP 401
    const wrongSecretEnv = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload: basePayload,
        sentAtIso: new Date(fixedNowMs).toISOString(),
      },
      'wrong-secret-key-0123456789abcdef',
    );
    const rWrongSecret = await client.sendHttpEnvelope(server.httpUrl, wrongSecretEnv);
    expect(rWrongSecret.statusCode).toBe(401);
    expect(rWrongSecret.ack.code).toBe('OSI_INVALID_SIGNATURE');

    // 3. Expired timestamp (> 5 min old) -> HTTP 401 OSI_EXPIRED_ENVELOPE
    const expiredEnv = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload: basePayload,
        sentAtIso: new Date(fixedNowMs - 6 * 60 * 1000).toISOString(),
      },
      TEST_SECRET,
    );
    const rExpired = await client.sendHttpEnvelope(server.httpUrl, expiredEnv);
    expect(rExpired.statusCode).toBe(401);
    expect(rExpired.ack.code).toBe('OSI_EXPIRED_ENVELOPE');

    // 4. Future-skewed timestamp (> 30s ahead) -> HTTP 401 OSI_FUTURE_TIMESTAMP
    const futureEnv = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload: basePayload,
        sentAtIso: new Date(fixedNowMs + 60 * 1000).toISOString(),
      },
      TEST_SECRET,
    );
    const rFuture = await client.sendHttpEnvelope(server.httpUrl, futureEnv);
    expect(rFuture.statusCode).toBe(401);
    expect(rFuture.ack.code).toBe('OSI_FUTURE_TIMESTAMP');

    // 5. Genuine envelope succeeds (200) & exact replay fails (409 OSI_REPLAY_DETECTED)
    const rOk = await client.sendHttpEnvelope(server.httpUrl, validEnv);
    expect(rOk.statusCode).toBe(200);
    expect(rOk.ack.ok).toBe(true);
    expect(replayGuard.size).toBe(1);

    const rReplay = await client.sendHttpEnvelope(server.httpUrl, validEnv);
    expect(rReplay.statusCode).toBe(409);
    expect(rReplay.ack.ok).toBe(false);
    expect(rReplay.ack.code).toBe('OSI_REPLAY_DETECTED');

    // 5b. Replay also rejected over WebSocket
    const ws = await client.connectWebSocket(server.wsUrl);
    try {
      ws.sendEnvelope(validEnv);
      const wsReplayAck = await ws.nextJson<OsiLiveV2Ack>();
      expect(wsReplayAck.ok).toBe(false);
      expect(wsReplayAck.code).toBe('OSI_REPLAY_DETECTED');
    } finally {
      await ws.close();
    }

    // 6. Non-loopback URL rejection on both HTTP and WS clients (refused BEFORE opening socket)
    for (const badUrl of [
      'http://192.168.1.50:47851/osi-live-v2',
      'https://cloud.attacker.example:47851/osi-live-v2',
      'http://0177.0.0.1:47851/osi-live-v2',
      'http://[::ffff:127.0.0.1]:47851/osi-live-v2',
      'http://user:pass@127.0.0.1:47851/osi-live-v2',
    ]) {
      await expect(client.sendHttpEnvelope(badUrl, validEnv)).rejects.toMatchObject({
        code: 'OSI_NON_LOOPBACK_HOST',
      });
    }
    await expect(client.connectWebSocket('ws://10.0.0.2:47851/osi-live-v2')).rejects.toMatchObject({
      code: 'OSI_NON_LOOPBACK_HOST',
    });

    // 7. Excluded peers (OmniSpatial, scPerturb-CMap) & unknown peer rejected
    for (const badPeer of ['omnispatial', 'OmniSpatial', 'scperturb-cmap', 'scPerturb-CMap', 'unknown-app']) {
      const badPeerEnv = { ...validEnv, sourceApp: badPeer };
      const rBadPeer = await client.sendHttpEnvelope(server.httpUrl, badPeerEnv);
      expect(rBadPeer.statusCode).toBe(422);
      expect(rBadPeer.ack.ok).toBe(false);
    }

    // 8. Hard Air-Gapped refusal (server-side HTTP 403 + WS 403 + client-side refusal)
    server.setPrivacyTier('airgapped_local_only');
    const freshEnv = await signOsiEnvelope(
      {
        sourceApp: 'flowcyto',
        targetApp: 'pixelogy',
        payload: basePayload,
        sentAtIso: new Date(fixedNowMs).toISOString(),
      },
      TEST_SECRET,
    );
    const rAirGapServer = await client.sendHttpEnvelope(server.httpUrl, freshEnv);
    expect(rAirGapServer.statusCode).toBe(403);
    expect(rAirGapServer.ack.ok).toBe(false);
    expect(rAirGapServer.ack.code).toBe('OSI_AIRGAPPED_REFUSED');

    await expect(client.connectWebSocket(server.wsUrl)).rejects.toMatchObject({
      code: 'OSI_AIRGAPPED_REFUSED',
    });

    server.setPrivacyTier('open_local_default');
    const airGappedClient = new OsiLiveV2LoopbackClient({
      sourceApp: 'flowcyto',
      secret: TEST_SECRET,
      privacyTier: 'airgapped_local_only',
    });
    await expect(airGappedClient.sendHttpEnvelope(server.httpUrl, freshEnv)).rejects.toMatchObject({
      code: 'OSI_AIRGAPPED_REFUSED',
    });
    await expect(airGappedClient.connectWebSocket(server.wsUrl)).rejects.toMatchObject({
      code: 'OSI_AIRGAPPED_REFUSED',
    });
  });
});
