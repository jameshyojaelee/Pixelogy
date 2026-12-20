import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  FCS_FLOAT32_EXACT_INT_MAX,
  GateBacksyncController,
  buildSpatialFcsTable,
  createGateBacksyncMessage,
  decodeGateBacksync,
  formatFcsHeader,
  parseFcsBinary,
  sendToFlowCyto,
  writeFcsBinary,
} from '../src/index.js';

const IMG_SHA256 = 'b1c2d3e4f5a60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0';

describe('FlowCyto Bridge (:47831): Lossless FCS 3.1/3.2 float32 & Reverse Gate Back-Sync', () => {
  it('writes and roundtrips lossless ISAC FCS 3.1 & 3.2 float32 binaries with exact keywords & delimiter escaping', () => {
    const { parameters, events } = buildSpatialFcsTable(
      [
        {
          cellId: 1,
          roiId: 2,
          xUm: 124.5,
          yUm: 318.25,
          areaUm2: 88.4,
          circularity: 0.91,
          perimeterUm: 34.2,
          nucAreaUm2: 41.5,
          channels: [
            { nucMean: 4200.5, cytoMean: -12.25, cellMean: 2100.0 },
            { nucMean: 150.0, cytoMean: 18940.75, cellMean: 9800.25 },
          ],
        },
        {
          cellId: 2,
          roiId: 2,
          xUm: 540.75,
          yUm: 912.0,
          areaUm2: 112.0,
          circularity: 0.84,
          perimeterUm: 41.0,
          nucAreaUm2: 52.0,
          channels: [
            { nucMean: 180.0, cytoMean: 42.5, cellMean: 105.0 },
            { nucMean: 12000.0, cytoMean: 22450.5, cellMean: 17100.0 },
          ],
        },
      ],
      ['CD3/T-Cell', 'CD20/B-Cell'], // contains literal `/` to test FCS delimiter escaping!
    );

    const written = writeFcsBinary({
      fcsVersion: '3.1',
      parameters,
      events,
      provenance: {
        imageId: 'img_tonsil_01',
        imageSha256: IMG_SHA256,
        pixelSizeUm: 0.325,
        widthUm: 4200,
        heightUm: 3150,
      },
    });

    expect(written.cellCount).toBe(2);
    expect(written.paramCount).toBe(14);
    expect(written.cellIdEncoding).toBe('u24-exact-f32');
    expect(written.headerOverflowed).toBe(false);

    const parsed = parseFcsBinary(written.bytes);
    expect(parsed.version).toBe('3.1');
    expect(parsed.keywords['$DATATYPE']).toBe('F');
    expect(parsed.keywords['$BYTEORD']).toBe('1,2,3,4');
    expect(parsed.keywords['$P1B']).toBe('32');
    expect(parsed.keywords['$P1E']).toBe('0,0');
    expect(parsed.keywords['BIOIMG_CELLID_ENCODING']).toBe('u24-exact-f32');
    expect(parsed.keywords['BIOIMG_BACKSYNC_PORT']).toBe('47851');
    // Delimiter escaping preserved literal '/' inside stain label!
    expect(parsed.parameters[8]!.displayName).toBe('CD3/T-Cell - Nuclear Mean');

    // Exact bit-for-bit float32 recovery including negative background-subtracted values
    expect(parsed.data.length).toBe(events.length);
    for (let i = 0; i < events.length; i += 1) {
      expect(parsed.data[i]).toBe(events[i]);
    }

    // FCS 3.2 emits `$PnDATATYPE/F/`
    const fcs32 = writeFcsBinary({ fcsVersion: '3.2', parameters, events });
    const parsed32 = parseFcsBinary(fcs32.bytes);
    expect(parsed32.version).toBe('3.2');
    expect(parsed32.parameters[0]!.dataType).toBe('F');
  });

  it('enforces ISAC 99,999,999 header overflow rule and >16.7M cell 0-based row-index fallback', () => {
    // Direct 99,999,999 overflow header check
    const overflowHeader = formatFcsHeader({
      version: '3.1',
      textStart: 256,
      textEnd: 2048,
      dataStart: 2049,
      dataEnd: 120_000_000, // > 99,999,999
    });
    expect(overflowHeader.overflowed).toBe(true);
    expect(overflowHeader.headerAscii.length).toBe(58);
    expect(overflowHeader.headerAscii.slice(26, 34)).toBe('       0');
    expect(overflowHeader.headerAscii.slice(34, 42)).toBe('       0');

    // Full write + parse roundtrip exercising overflow path + >16.7M cell row-index fallback
    const written = writeFcsBinary({
      parameters: [
        { shortName: 'CellID', displayName: 'Cell ID' },
        { shortName: 'X_um', displayName: 'X' },
      ],
      events: new Float32Array([1, 10.5, 2, 20.25]),
      totalLogicalCells: FCS_FLOAT32_EXACT_INT_MAX + 500, // > 16,777,216 cells
      headerOverflowLimit: 500, // trigger overflow path deterministically on small buffer
    });

    expect(written.headerOverflowed).toBe(true);
    expect(written.cellIdEncoding).toBe('row-index-0based');
    expect(written.keywords['BIOIMG_CELLID_ENCODING']).toBe('row-index-0based');

    const parsed = parseFcsBinary(written.bytes);
    expect(parsed.headerOverflowed).toBe(true);
    expect(parsed.headerOffsets.dataStart).toBe(0);
    expect(parsed.headerOffsets.dataEnd).toBe(0);
    expect(parsed.resolvedOffsets.dataStart).toBe(written.dataStart);
    expect(Array.from(parsed.data)).toEqual([1, 10.5, 2, 20.25]);
  });

  it('pushes compact <4KB WS pointer (never base64-encoding FCS) to :47831 with atomic inbox file', async () => {
    const fcsResult = writeFcsBinary({
      parameters: [{ shortName: 'CellID' }, { shortName: 'Ch1_Cell_Mean' }],
      events: new Float32Array([1, 500, 2, 1200]),
    });

    const tmpInbox = await fs.mkdtemp(path.join(os.tmpdir(), 'pixelogy-flowcyto-inbox-'));
    try {
      const wsSent: Array<{ wsUrl: string; bytes: number }> = [];
      const res = await sendToFlowCyto(
        {
          studyTitle: 'Tonsil CODEX 24-plex',
          imageId: 'img_tonsil_04',
          imageSha256: IMG_SHA256,
          fcsResult,
          spatialMeta: {
            xParam: 'X_um',
            yParam: 'Y_um',
            cellIdParam: 'CellID',
            yOrigin: 'top-left',
            widthUm: 4200,
            heightUm: 3150,
            roiLabels: { '1': 'Germinal_Center' },
          },
        },
        {
          adapter: {
            inboxDir: tmpInbox,
            readDesktopRuntime: async () => ({
              version: 1,
              app: 'flowcyto',
              appVersion: '1.0.0',
              pid: process.pid,
              startedAt: '2026-12-18T15:00:00Z',
              wsUrl: 'ws://127.0.0.1:47831',
              handoffToken: 'b'.repeat(64),
              privacyMode: 'open_local_default',
              protocols: ['flowcyto-handoff-v1'],
            }),
            isPidAlive: () => true,
            sendWebSocket: async (wsUrl, _token, payload) => {
              wsSent.push({ wsUrl, bytes: JSON.stringify(payload).length });
              return true;
            },
          },
        },
      );

      expect(res.tier).toBe('ws_desktop');
      expect(res.envelopeBytes).toBeLessThan(4096);
      expect(wsSent[0]!.wsUrl).toBe('ws://127.0.0.1:47831');

      const diskBytes = await fs.readFile(res.fcsPath);
      expect(parseFcsBinary(new Uint8Array(diskBytes)).cellCount).toBe(2);
    } finally {
      await fs.rm(tmpInbox, { recursive: true, force: true });
    }
  });

  it('decodes all 4 flowcyto-gate-backsync-v1 adaptive encodings into GPU-ready Uint8Array LUTs + RGBA8 palette with latest-wins seq coalescing', () => {
    const totalCells = 1000;
    const populations = [
      { popId: 1, name: 'CD3+ CD8+ T', parentPopId: 0, colorHex: '#E63946', opacity: 0.85, cellCount: 15 },
      { popId: 2, name: 'CD20+ B', parentPopId: 0, colorHex: '#457B9D', opacity: 0.75, cellCount: 25 },
    ];

    // 1. Sparse u32 (<5% gated, single pop)
    const sparseExpected = new Uint8Array(totalCells);
    for (const idx of [3, 42, 128, 777, 999]) sparseExpected[idx] = 1;
    const sparseMsg = createGateBacksyncMessage({
      imageId: 'img_01',
      handoffId: 'fch_01',
      seq: 1,
      interactionState: 'dragging',
      populations: [populations[0]!],
      gateLut: sparseExpected,
      encoding: 'sparse_u32',
    });
    const sparseDecoded = decodeGateBacksync(sparseMsg.message, sparseMsg.binaryFrame);
    expect(sparseDecoded.gateLut).toEqual(sparseExpected);
    expect(sparseDecoded.gatedCellCount).toBe(5);
    expect(sparseDecoded.paletteRgba[4]).toBe(0xe6);
    expect(sparseDecoded.paletteRgba[5]).toBe(0x39);
    expect(sparseDecoded.paletteRgba[6]).toBe(0x46);

    // 2. Dense 1-bit bitset
    const bitsetExpected = new Uint8Array(totalCells);
    for (let i = 0; i < totalCells; i += 3) bitsetExpected[i] = 1;
    const bitsetMsg = createGateBacksyncMessage({
      imageId: 'img_01',
      handoffId: 'fch_01',
      seq: 2,
      interactionState: 'dragging',
      populations: [populations[0]!],
      gateLut: bitsetExpected,
      encoding: 'bitset_1bit',
    });
    expect(bitsetMsg.binaryFrame.byteLength).toBe(Math.ceil(totalCells / 8));
    expect(decodeGateBacksync(bitsetMsg.message, bitsetMsg.binaryFrame).gateLut).toEqual(bitsetExpected);

    // 3. Multi-population RLE 255-cluster LUT (`u8_pop_lut_rle_b64`, base64-embedded)
    const multiExpected = new Uint8Array(totalCells);
    multiExpected.fill(1, 0, 310); // > 255 contiguous run tests chunk splitting!
    multiExpected.fill(2, 400, 620);
    multiExpected[999] = 255;
    const rleMsg = createGateBacksyncMessage({
      imageId: 'img_01',
      handoffId: 'fch_01',
      seq: 10,
      interactionState: 'committed',
      populations,
      gateLut: multiExpected,
      encoding: 'u8_pop_lut_rle_b64',
    });
    expect(rleMsg.binaryFrame.byteLength).toBeLessThan(30); // huge RLE compression!
    expect(decodeGateBacksync(rleMsg.message).gateLut).toEqual(multiExpected);

    // 4. Dense raw u8_pop_lut + latest-wins seq coalescing controller
    const controller = new GateBacksyncController();
    const applied10 = controller.applyFrame(rleMsg.message);
    expect(applied10.applied).toBe(true);
    expect(controller.getLastSeq()).toBe(10);

    // Out-of-order stale frame seq=5 is dropped cleanly without overwriting seq=10
    const stale5 = controller.applyFrame({ ...sparseMsg.message, seq: 5 }, sparseMsg.binaryFrame);
    expect(stale5.applied).toBe(false);
    expect(stale5.droppedStale).toBe(true);
    expect(controller.getLastSeq()).toBe(10);
    expect(controller.getLatest()!.gateLut).toEqual(multiExpected);

    // Session switch (new handoffId) resets lastAppliedSeq so seq=0 is NOT dropped as stale
    const newSessionMsg = createGateBacksyncMessage({
      imageId: 'img_02',
      handoffId: 'fch_02',
      seq: 0,
      interactionState: 'dragging',
      populations: [populations[0]!],
      gateLut: sparseExpected,
      encoding: 'sparse_u32',
    });
    const appliedNewSession = controller.applyFrame(newSessionMsg.message, newSessionMsg.binaryFrame);
    expect(appliedNewSession.applied).toBe(true);
    expect(appliedNewSession.droppedStale).toBe(false);
    expect(controller.getLastSeq()).toBe(0);
  });

  it('hardens FCS writer/parser & backsync decoder against OOM DoS, NaN offsets, delimiter desync, 2^24 CellID round-down, lowercase/$BYTEORD, and 0-event offsets', async () => {
    // 1. decodeGateBacksync rejects unbounded totalCells OOM DoS and custom maxTotalCells/expectedTotalCells before allocating
    expect(() =>
      decodeGateBacksync({
        type: 'biosuite_selection_sync',
        protocol: 'flowcyto-gate-backsync-v1',
        imageId: 'img_oom',
        handoffId: 'h_oom',
        seq: 1,
        interactionState: 'committed',
        totalCells: 2_147_483_647,
        populations: [{ popId: 1, name: 'G1', parentPopId: 0, colorHex: '#FF0000', opacity: 0.8, cellCount: 1 }],
        encoding: 'sparse_u32',
        binaryPayload: '',
      }),
    ).toThrow();
    expect(() =>
      decodeGateBacksync(
        {
          type: 'biosuite_selection_sync',
          protocol: 'flowcyto-gate-backsync-v1',
          imageId: 'img_oom',
          handoffId: 'h_oom',
          seq: 1,
          interactionState: 'committed',
          totalCells: 5000,
          populations: [{ popId: 1, name: 'G1', parentPopId: 0, colorHex: '#FF0000', opacity: 0.8, cellCount: 1 }],
          encoding: 'sparse_u32',
          binaryPayload: '',
        },
        undefined,
        { maxTotalCells: 1000 },
      ),
    ).toThrow(RangeError);
    expect(() =>
      decodeGateBacksync(
        {
          type: 'biosuite_selection_sync',
          protocol: 'flowcyto-gate-backsync-v1',
          imageId: 'img_oom',
          handoffId: 'h_oom',
          seq: 1,
          interactionState: 'committed',
          totalCells: 500,
          populations: [{ popId: 1, name: 'G1', parentPopId: 0, colorHex: '#FF0000', opacity: 0.8, cellCount: 1 }],
          encoding: 'sparse_u32',
          binaryPayload: '',
        },
        undefined,
        { expectedTotalCells: 400 },
      ),
    ).toThrow(RangeError);

    // 2. parseFcsBinary rejects NaN HEADER offsets and truncated huge $TOT BEFORE Float32Array alloc
    const badHeader = new TextEncoder().encode(
      'FCS3.1    abcdefghabcdefgh       0       0       0       0'.padEnd(260, ' '),
    );
    expect(() => parseFcsBinary(badHeader)).toThrow(/Invalid numeric FCS field/);

    const oomText = '/$PAR/1/$TOT/1000000000/$DATATYPE/F/$BYTEORD/1,2,3,4/$BEGINDATA/400/$ENDDATA/500/';
    const oomBuf = new Uint8Array(560).fill(0x20);
    const oomHdr = formatFcsHeader({
      version: '3.1',
      textStart: 256,
      textEnd: 256 + oomText.length - 1,
      dataStart: 400,
      dataEnd: 500,
    }).headerAscii;
    oomBuf.set(new TextEncoder().encode(oomHdr), 0);
    oomBuf.set(new TextEncoder().encode(oomText), 256);
    expect(() => parseFcsBinary(oomBuf)).toThrow(RangeError);

    // 3. FCS TEXT delimiter edge cases: empty provenance.imageId, displayName='/' and '/leading/slash'
    const edgeFcs = writeFcsBinary({
      parameters: [
        { shortName: 'P1', displayName: '/' },
        { shortName: 'P2', displayName: '/leading/slash' },
      ],
      events: [[1.5, 2.5]],
      provenance: {
        imageId: '',
        imageSha256: IMG_SHA256,
        pixelSizeUm: 0.5,
        widthUm: 100,
        heightUm: 100,
      },
    });
    const parsedEdge = parseFcsBinary(edgeFcs.bytes);
    expect(parsedEdge.keywords['$P1S']).toBe('/');
    expect(parsedEdge.keywords['$P2S']).toBe('/leading/slash');
    expect(parsedEdge.keywords['BIOIMG_IMAGE_SHA256']).toBe(IMG_SHA256);
    expect(Array.from(parsedEdge.data)).toEqual([1.5, 2.5]);

    // 4. Lowercase ISAC $ keywords + spaced $BYTEORD ("1, 2, 3, 4") succeed; invalid $BYTEORD throws
    const lcText = '/$par/1/$tot/1/$datatype/F/$byteord/1, 2, 3, 4/$p1n/Ch1/$p1b/32/$p1e/0,0/$p1r/100/$begindata/400/$enddata/403/';
    const lcBuf = new Uint8Array(404).fill(0x20);
    lcBuf.set(
      new TextEncoder().encode(
        formatFcsHeader({
          version: '3.1',
          textStart: 256,
          textEnd: 256 + lcText.length - 1,
          dataStart: 400,
          dataEnd: 403,
        }).headerAscii,
      ),
      0,
    );
    lcBuf.set(new TextEncoder().encode(lcText), 256);
    new DataView(lcBuf.buffer).setFloat32(400, 42.0, true);
    const parsedLc = parseFcsBinary(lcBuf);
    expect(parsedLc.cellCount).toBe(1);
    expect(parsedLc.data[0]).toBe(42.0);

    const badOrdText = lcText.replace('1, 2, 3, 4', '1,2');
    const badOrdBuf = new Uint8Array(404).fill(0x20);
    badOrdBuf.set(
      new TextEncoder().encode(
        formatFcsHeader({
          version: '3.1',
          textStart: 256,
          textEnd: 256 + badOrdText.length - 1,
          dataStart: 400,
          dataEnd: 403,
        }).headerAscii,
      ),
      0,
    );
    badOrdBuf.set(new TextEncoder().encode(badOrdText), 256);
    expect(() => parseFcsBinary(badOrdBuf)).toThrow(/Unsupported FCS \$BYTEORD/);

    // 5. >16.7M (2^24) CellID round-down blind spot fixed for raw number[][] input
    const largeCellIdFcs = writeFcsBinary({
      parameters: [{ shortName: 'CellID' }],
      events: [[FCS_FLOAT32_EXACT_INT_MAX], [FCS_FLOAT32_EXACT_INT_MAX + 1]],
    });
    expect(largeCellIdFcs.cellIdEncoding).toBe('row-index-0based');
    expect(largeCellIdFcs.keywords['BIOIMG_CELLID_ENCODING']).toBe('row-index-0based');

    // 6. 0-event FCS emits $BEGINDATA=0, $ENDDATA=0, totalBytes = textEnd + 1
    const zeroEventFcs = writeFcsBinary({
      parameters: [{ shortName: 'CellID' }],
      events: [],
    });
    expect(zeroEventFcs.dataStart).toBe(0);
    expect(zeroEventFcs.dataEnd).toBe(0);
    expect(zeroEventFcs.bytes.length).toBe(zeroEventFcs.textEnd + 1);
    expect(parseFcsBinary(zeroEventFcs.bytes).cellCount).toBe(0);

    // 7. sendToFlowCyto catches WS throw and atomically writes .flowcyto-handoff.json manifest
    const tmpInbox = await fs.mkdtemp(path.join(os.tmpdir(), 'pixelogy-flowcyto-fallback-'));
    try {
      const res = await sendToFlowCyto(
        {
          studyTitle: 'Fallback Atomic Test',
          imageId: 'img_fb',
          imageSha256: IMG_SHA256,
          fcsResult: edgeFcs,
          spatialMeta: {
            xParam: 'P1',
            yParam: 'P2',
            cellIdParam: 'P1',
            yOrigin: 'top-left',
            widthUm: 100,
            heightUm: 100,
            roiLabels: {},
          },
        },
        {
          adapter: {
            inboxDir: tmpInbox,
            readDesktopRuntime: async () => ({
              version: 1,
              app: 'flowcyto',
              appVersion: '1.0.0',
              pid: process.pid,
              startedAt: '2026-12-18T15:00:00Z',
              wsUrl: 'ws://127.0.0.1:47831',
              handoffToken: 'b'.repeat(64),
              privacyMode: 'open_local_default',
              protocols: ['flowcyto-handoff-v1'],
            }),
            isPidAlive: () => true,
            sendWebSocket: async () => {
              throw new Error('ECONNREFUSED');
            },
          },
        },
      );
      expect(res.tier).toBe('inbox_file');
      const files = await fs.readdir(tmpInbox);
      expect(files.some((f) => f.endsWith('.flowcyto-handoff.json'))).toBe(true);
      expect(files.some((f) => f.includes('.tmp.'))).toBe(false);
    } finally {
      await fs.rm(tmpInbox, { recursive: true, force: true });
    }

    // 8. writeFcsBinary validates finite range, finite positive gain, and rejects reserved structural $ keywords
    expect(() =>
      writeFcsBinary({
        parameters: [{ shortName: 'P1', range: Number.NaN }],
        events: [[1]],
      }),
    ).toThrow(RangeError);
    expect(() =>
      writeFcsBinary({
        parameters: [{ shortName: 'P1', range: Number.POSITIVE_INFINITY }],
        events: [[1]],
      }),
    ).toThrow(RangeError);
    expect(() =>
      writeFcsBinary({
        parameters: [{ shortName: 'P1', range: -10 }],
        events: [[1]],
      }),
    ).toThrow(RangeError);
    for (const badGain of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        writeFcsBinary({
          parameters: [{ shortName: 'P1', gain: badGain }],
          events: [[1]],
        }),
      ).toThrow(RangeError);
    }
    for (const reserved of ['$TOT', '$tot', '$PAR', '$BeginData', '$p1b', '$P1R', '$datatype']) {
      expect(() =>
        writeFcsBinary({
          parameters: [{ shortName: 'P1' }],
          events: [[1]],
          extraKeywords: { [reserved]: '999' },
        }),
      ).toThrow(/reserved structural FCS keyword/i);
    }
  });

  it('hardens FlowCyto backsync decoding, FCS $PnB width, cellMean defaulting, and loopback wsUrl', async () => {
    const baseMsg = {
      type: 'biosuite_selection_sync' as const,
      protocol: 'flowcyto-gate-backsync-v1' as const,
      imageId: 'img_h',
      handoffId: 'h_h',
      seq: 1,
      interactionState: 'committed' as const,
      totalCells: 10,
      populations: [{ popId: 1, name: 'G1', parentPopId: 0, colorHex: '#FF0000', opacity: 0.8, cellCount: 2 }],
    };

    // 1. Pre-check decoded base64 length against totalCells before fromBase64
    expect(() =>
      decodeGateBacksync({
        ...baseMsg,
        encoding: 'u8_pop_lut',
        binaryPayload: Buffer.alloc(100).toString('base64'),
      }),
    ).toThrow(RangeError);

    // 2. Reject runLen === 0 and truncated RLE
    expect(() =>
      decodeGateBacksync(
        { ...baseMsg, encoding: 'u8_pop_lut_rle_b64' },
        new Uint8Array([0, 1, 10, 0]),
      ),
    ).toThrow(/runLen cannot be 0/i);
    expect(() =>
      decodeGateBacksync(
        { ...baseMsg, encoding: 'u8_pop_lut_rle_b64' },
        new Uint8Array([5, 1]),
      ),
    ).toThrow(/Truncated u8_pop_lut_rle_b64/i);

    // 3. Reject out-of-range sparse_u32 index
    const badSparse = new Uint8Array(4);
    new DataView(badSparse.buffer).setUint32(0, 99, true);
    expect(() =>
      decodeGateBacksync({ ...baseMsg, encoding: 'sparse_u32' }, badSparse),
    ).toThrow(RangeError);

    // 4. Reject empty populations with gated cells in sparse_u32 / bitset_1bit
    const okSparse = new Uint8Array(4);
    new DataView(okSparse.buffer).setUint32(0, 2, true);
    expect(() =>
      decodeGateBacksync({ ...baseMsg, populations: [], encoding: 'sparse_u32' }, okSparse),
    ).toThrow(/populations array is empty/i);
    expect(() =>
      decodeGateBacksync(
        { ...baseMsg, populations: [], encoding: 'bitset_1bit' },
        new Uint8Array([0x01, 0x00]),
      ),
    ).toThrow(/populations array is empty/i);

    // 5. Reject $PnB !== 32 in parseFcsBinary
    const badBitsText =
      '/$PAR/1/$TOT/1/$DATATYPE/F/$BYTEORD/1,2,3,4/$P1N/Ch1/$P1B/16/$P1E/0,0/$P1R/100/$BEGINDATA/400/$ENDDATA/403/';
    const badBitsBuf = new Uint8Array(404).fill(0x20);
    badBitsBuf.set(
      new TextEncoder().encode(
        formatFcsHeader({
          version: '3.1',
          textStart: 256,
          textEnd: 256 + badBitsText.length - 1,
          dataStart: 400,
          dataEnd: 403,
        }).headerAscii,
      ),
      0,
    );
    badBitsBuf.set(new TextEncoder().encode(badBitsText), 256);
    expect(() => parseFcsBinary(badBitsBuf)).toThrow(/Unsupported FCS parameter bit width/i);

    // 6. buildSpatialFcsTable does NOT conflate missing cellMean with nucMean
    const tbl = buildSpatialFcsTable(
      [
        {
          cellId: 1,
          xUm: 1,
          yUm: 2,
          areaUm2: 10,
          circularity: 0.9,
          perimeterUm: 12,
          channels: [{ nucMean: 4200.0, cytoMean: 100.0 }],
        },
      ],
      ['DAPI'],
    );
    expect(tbl.events[8]).toBe(4200.0); // Ch1_Nuc_Mean
    expect(tbl.events[9]).toBe(100.0); // Ch1_Cyto_Mean
    expect(tbl.events[10]).toBe(0); // Ch1_Cell_Mean defaults to 0 when absent

    // 7. sendToFlowCyto skips non-loopback runtime.wsUrl and writes inbox file
    const tmpInbox = await fs.mkdtemp(path.join(os.tmpdir(), 'pixelogy-flowcyto-loopback-'));
    try {
      let wsCalled = false;
      const fcs = writeFcsBinary({ parameters: [{ shortName: 'CellID' }], events: [[1]] });
      const res = await sendToFlowCyto(
        {
          studyTitle: 'Loopback Guard',
          imageId: 'img_lb',
          imageSha256: IMG_SHA256,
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
        {
          adapter: {
            inboxDir: tmpInbox,
            readDesktopRuntime: async () => ({
              version: 1,
              app: 'flowcyto',
              appVersion: '1.0.0',
              pid: process.pid,
              startedAt: '2026-12-18T15:00:00Z',
              wsUrl: 'ws://evil.example.com:47831',
              handoffToken: 'b'.repeat(64),
              privacyMode: 'open_local_default',
              protocols: ['flowcyto-handoff-v1'],
            }),
            isPidAlive: () => true,
            sendWebSocket: async () => {
              wsCalled = true;
              return true;
            },
          },
        },
      );
      expect(wsCalled).toBe(false);
      expect(res.tier).toBe('inbox_file');
    } finally {
      await fs.rm(tmpInbox, { recursive: true, force: true });
    }
  });
});
