import { Inflate, deflateSync, strFromU8, strToU8 } from 'fflate';
import { z } from 'zod';

/**
 * Exact wire contracts for the 3-way Open BioSuite live bridges:
 * - Bio-Imaging -> SigCurve (`sigcurve-handoff-v1`, port :47841)
 * - Bio-Imaging -> FlowCyto (`flowcyto-handoff-v1`, port :47831)
 * - FlowCyto -> Bio-Imaging (`flowcyto-gate-backsync-v1`, port :47851)
 * - pStash -> Bio-Imaging (`pstash-gel-ladder-v1`, port :47851)
 */

export const BIOSUITE_PORTS = {
  flowcyto: 47831,
  sigcurve: 47841,
  pixelogy: 47851,
} as const;

export const Z1_URL_HANDOFF_MAX_BYTES = 60 * 1024;
export const Z1_MAX_ENCODED_INPUT_BYTES = 256 * 1024;
export const Z1_MAX_DECODED_OUTPUT_BYTES = 4 * 1024 * 1024;
export const MAX_BACKSYNC_TOTAL_CELLS = 20_000_000;
/** Base64 ceiling covering up to 20M cells in dense u8_pop_lut (~26.7M chars) */
export const MAX_BACKSYNC_BINARY_PAYLOAD_CHARS = 28_000_000;

const BASE64URL_BODY_RE = /^[A-Za-z0-9_-]+$/;

function isValidLoopbackWsUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== 'ws:') return false;
    const host = parsed.hostname.toLowerCase();
    if (host !== '127.0.0.1' && host !== 'localhost' && host !== '::1' && host !== '[::1]') {
      return false;
    }
    if (!parsed.port) return false;
    const port = Number(parsed.port);
    return Number.isInteger(port) && port >= 1 && port <= 65535;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// 1. SigCurve Handoff (`sigcurve-handoff-v1`)
// ---------------------------------------------------------------------------

export const SigCurveColumnSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  values: z.array(z.number().finite().nullable()),
});
export type SigCurveColumn = z.infer<typeof SigCurveColumnSchema>;

export const SigCurveTableSchema = z.object({
  id: z.string().min(1),
  title: z.string().min(1),
  yTitle: z.string().min(1),
  yUnits: z.string().nullish(),
  kind: z.enum(['column', 'xy', 'grouped']).default('column'),
  rowTitles: z.array(z.string()).default([]),
  columns: z.array(SigCurveColumnSchema).min(1),
});
export type SigCurveTable = z.infer<typeof SigCurveTableSchema>;

export const SigCurveConditionAssignmentSchema = z.object({
  sampleName: z.string().min(1),
  condition: z.string().min(1),
  donor: z.string().min(1),
  biologicalReplicateId: z.string().min(1).optional(),
  technicalReplicateId: z.string().min(1).optional(),
});
export type SigCurveConditionAssignment = z.infer<typeof SigCurveConditionAssignmentSchema>;

export const SigCurveHandoffV1Schema = z.object({
  protocol: z.literal('sigcurve-handoff-v1'),
  sourceApp: z.string().min(1),
  sourceVersion: z.string().min(1),
  handoffId: z.string().min(1),
  sentAt: z.string().datetime({ offset: true }),
  studyTitle: z.string().min(1),
  metricChannel: z.string().optional(),
  tables: z.array(SigCurveTableSchema).min(1),
  conditionAssignments: z.array(SigCurveConditionAssignmentSchema).default([]),
  pzfxXml: z.string().optional(),
});
export type SigCurveHandoffV1 = z.infer<typeof SigCurveHandoffV1Schema>;

// ---------------------------------------------------------------------------
// 2. FlowCyto Forward Handoff (`flowcyto-handoff-v1`)
// ---------------------------------------------------------------------------

export const FlowCytoSpatialMetaSchema = z.object({
  xParam: z.string().default('X_um'),
  yParam: z.string().default('Y_um'),
  cellIdParam: z.string().default('CellID'),
  yOrigin: z.enum(['top-left', 'bottom-left']).default('top-left'),
  widthUm: z.number().positive(),
  heightUm: z.number().positive(),
  roiLabels: z.record(z.string(), z.string()).default({}),
});
export type FlowCytoSpatialMeta = z.infer<typeof FlowCytoSpatialMetaSchema>;

export const FlowCytoRecommendedPresetSchema = z.object({
  transform: z.enum(['arcsinh', 'logicle', 'linear', 'log10']).default('arcsinh'),
  cofactor: z.number().positive().default(150),
  initialAxes: z.tuple([z.string().min(1), z.string().min(1)]).optional(),
  enableSpatialPlot: z.boolean().default(true),
});
export type FlowCytoRecommendedPreset = z.infer<typeof FlowCytoRecommendedPresetSchema>;

export const FlowCytoBacksyncTargetSchema = z.object({
  enabled: z.boolean().default(true),
  targetWsUrl: z
    .string()
    .refine(isValidLoopbackWsUrl, {
      message: 'targetWsUrl must be a loopback ws:// URL with port 1..=65535',
    })
    .default(`ws://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`),
  targetRuntimePath: z.string().default('~/.pixelogy/desktop-runtime.json'),
  sessionChannel: z.string().default('biosuite-handoff-v1'),
});
export type FlowCytoBacksyncTarget = z.infer<typeof FlowCytoBacksyncTargetSchema>;

export const FlowCytoHandoffV1Schema = z.object({
  protocol: z.literal('flowcyto-handoff-v1'),
  sourceApp: z.string().min(1),
  sourceVersion: z.string().min(1),
  handoffId: z.string().min(1),
  sentAt: z.string().datetime({ offset: true }),
  studyTitle: z.string().min(1),
  imageId: z.string().min(1),
  imageSha256: z.string().regex(/^[0-9a-fA-F]{64}$/),
  cellCount: z.number().int().nonnegative(),
  fcsVersion: z.enum(['3.1', '3.2']).default('3.1'),
  cellIdEncoding: z.enum(['u24-exact-f32', 'row-index-0based']).default('u24-exact-f32'),
  fcsPath: z.string().min(1),
  spatialMeta: FlowCytoSpatialMetaSchema,
  recommendedPreset: FlowCytoRecommendedPresetSchema.optional(),
  backsync: FlowCytoBacksyncTargetSchema.optional(),
});
export type FlowCytoHandoffV1 = z.infer<typeof FlowCytoHandoffV1Schema>;

// ---------------------------------------------------------------------------
// 3. FlowCyto Reverse Gate Back-Sync (`flowcyto-gate-backsync-v1`)
// ---------------------------------------------------------------------------

export const FlowCytoPopulationSchema = z.object({
  popId: z.number().int().min(1).max(255),
  name: z.string().min(1),
  parentPopId: z.number().int().min(0).max(255).default(0),
  colorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/),
  opacity: z.number().min(0).max(1).default(0.85),
  cellCount: z.number().int().nonnegative(),
  gateSummary: z.string().optional(),
});
export type FlowCytoPopulation = z.infer<typeof FlowCytoPopulationSchema>;

export const FlowCytoGateBacksyncEncodingSchema = z.enum([
  'sparse_u32',
  'bitset_1bit',
  'u8_pop_lut',
  'u8_pop_lut_rle_b64',
]);
export type FlowCytoGateBacksyncEncoding = z.infer<typeof FlowCytoGateBacksyncEncodingSchema>;

export const FlowCytoGateBacksyncV1Schema = z
  .object({
    type: z.literal('biosuite_selection_sync'),
    protocol: z.literal('flowcyto-gate-backsync-v1'),
    token: z.string().min(1).optional(),
    imageId: z.string().min(1),
    handoffId: z.string().min(1),
    seq: z.number().int().nonnegative(),
    interactionState: z.enum(['dragging', 'committed']),
    totalCells: z.number().int().nonnegative().max(MAX_BACKSYNC_TOTAL_CELLS),
    populations: z.array(FlowCytoPopulationSchema),
    encoding: FlowCytoGateBacksyncEncodingSchema,
    binaryPayload: z.string().max(MAX_BACKSYNC_BINARY_PAYLOAD_CHARS).optional(),
  })
  .superRefine((msg, ctx) => {
    const seenPopIds = new Set<number>();
    for (let i = 0; i < msg.populations.length; i += 1) {
      const popId = msg.populations[i]!.popId;
      if (seenPopIds.has(popId)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['populations', i, 'popId'],
          message: `Duplicate FlowCyto population popId ${popId}`,
        });
      }
      seenPopIds.add(popId);
    }
  });
export type FlowCytoGateBacksyncV1 = z.infer<typeof FlowCytoGateBacksyncV1Schema>;

// ---------------------------------------------------------------------------
// 4. pStash Gel & Ladder Handoff (`pstash-gel-ladder-v1`)
// ---------------------------------------------------------------------------

export const PStashGelConditionsSchema = z.object({
  matrix: z.enum(['agarose', 'polyacrylamide']).default('agarose'),
  percentage: z.number().finite().positive(),
  buffer: z.enum(['TAE', 'TBE', 'SB', 'SDS_PAGE']).default('TAE'),
  stain: z.string().min(1),
});
export type PStashGelConditions = z.infer<typeof PStashGelConditionsSchema>;

export const PStashLadderSchema = z.object({
  presetId: z.string().min(1),
  name: z.string().min(1),
  laneIndex: z.number().int().positive(),
  bandsBp: z.array(z.number().finite().positive()).min(2),
  brightReferenceBandsBp: z.array(z.number().finite().positive()).default([]),
});
export type PStashLadder = z.infer<typeof PStashLadderSchema>;

export const PStashLaneRoleSchema = z.enum([
  'ladder',
  'restriction_digest',
  'pcr_amplicon',
  'uncut_control',
  'negative_control',
  'sample',
]);
export type PStashLaneRole = z.infer<typeof PStashLaneRoleSchema>;

export const PStashLaneSchema = z.object({
  laneIndex: z.number().int().positive(),
  role: PStashLaneRoleSchema,
  label: z.string().min(1),
  plasmidId: z.string().min(1).optional(),
  constructName: z.string().min(1).optional(),
  enzymes: z.array(z.string().min(1)).optional(),
  primers: z.array(z.string().min(1)).optional(),
  topology: z.enum(['linear', 'supercoiled_circular', 'nicked_circular']).optional(),
  expectedFragmentsBp: z.array(z.number().positive()).optional(),
  expectedTotalSizeBp: z.number().positive().optional(),
});
export type PStashLane = z.infer<typeof PStashLaneSchema>;

export const PStashGelLadderV1Schema = z
  .object({
    protocol: z.literal('pstash-gel-ladder-v1'),
    sourceApp: z.string().min(1),
    sourceVersion: z.string().min(1),
    handoffId: z.string().min(1),
    sentAt: z.string().datetime({ offset: true }),
    studyTitle: z.string().min(1),
    gelConditions: PStashGelConditionsSchema,
    ladder: PStashLadderSchema,
    matchingDefaults: z
      .object({
        sizeTolerancePct: z.number().positive().default(6.0),
        minRelativePeakSnr: z.number().positive().default(3.5),
      })
      .default({ sizeTolerancePct: 6.0, minRelativePeakSnr: 3.5 }),
    lanes: z.array(PStashLaneSchema).min(1),
  })
  .superRefine((handoff, ctx) => {
    const seenLaneIndices = new Set<number>();
    for (let i = 0; i < handoff.lanes.length; i += 1) {
      const laneIndex = handoff.lanes[i]!.laneIndex;
      if (seenLaneIndices.has(laneIndex)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['lanes', i, 'laneIndex'],
          message: `Duplicate pStash laneIndex ${laneIndex}`,
        });
      }
      seenLaneIndices.add(laneIndex);
    }
  });
export type PStashGelLadderV1 = z.infer<typeof PStashGelLadderV1Schema>;

// ---------------------------------------------------------------------------
// 5. Desktop Runtime Discovery File (`~/.pixelogy/desktop-runtime.json`)
// ---------------------------------------------------------------------------

export const DesktopRuntimeFileSchema = z.object({
  version: z.literal(1),
  app: z.string().min(1),
  appVersion: z.string().min(1),
  pid: z.number().int().positive(),
  startedAt: z.string().datetime({ offset: true }),
  wsUrl: z.string().regex(/^ws:\/\/127\.0\.0\.1:\d+$/),
  mcpHttpUrl: z.string().regex(/^http:\/\/127\.0\.0\.1:\d+\/mcp$/).optional(),
  handoffToken: z.string().min(32),
  privacyMode: z.enum(['open_local_default', 'metrics_only_redaction', 'airgapped_local_only']).default('open_local_default'),
  protocols: z.array(z.string().min(1)).min(1),
});
export type DesktopRuntimeFile = z.infer<typeof DesktopRuntimeFileSchema>;

// ---------------------------------------------------------------------------
// 6. z1.<deflate-raw-base64url> Compact URL Handoff Codec (fflate)
// ---------------------------------------------------------------------------

function toBase64Url(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64url');
  }
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]!);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(encoded: string): Uint8Array {
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(encoded, 'base64url'));
  }
  const padded = encoded.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (encoded.length % 4)) % 4);
  const binary = atob(padded);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

/**
 * Compress a BioSuite JSON handoff payload into `z1.<deflate-base64url>` format.
 * Throws if compressed output exceeds the 60 KB browser URL budget.
 */
export function encodeZ1Handoff(payload: unknown, maxBytes = Z1_URL_HANDOFF_MAX_BYTES): string {
  const jsonBytes = strToU8(JSON.stringify(payload));
  const compressed = deflateSync(jsonBytes, { level: 9 });
  const encoded = `z1.${toBase64Url(compressed)}`;
  if (encoded.length > maxBytes) {
    throw new Error(
      `Compressed z1 handoff payload (${encoded.length} bytes) exceeds max URL budget (${maxBytes} bytes); use inbox file or BroadcastChannel instead.`,
    );
  }
  return encoded;
}

/**
 * Decode a `z1.<deflate-base64url>` handoff string back to parsed JSON with strict
 * bounded streaming decompression (preventing zip-bomb memory/CPU exhaustion).
 */
export function decodeZ1Handoff<T = unknown>(
  encoded: string,
  options?: { maxEncodedBytes?: number; maxDecodedBytes?: number },
): T {
  const maxEncodedBytes = options?.maxEncodedBytes ?? Z1_MAX_ENCODED_INPUT_BYTES;
  const maxDecodedBytes = options?.maxDecodedBytes ?? Z1_MAX_DECODED_OUTPUT_BYTES;
  if (!encoded.startsWith('z1.')) {
    throw new Error('Invalid z1 handoff payload: expected "z1." prefix.');
  }
  if (encoded.length > maxEncodedBytes) {
    throw new RangeError(
      `Encoded z1 handoff payload (${encoded.length} bytes) exceeds max input limit (${maxEncodedBytes} bytes).`,
    );
  }
  const body = encoded.slice(3);
  if (!BASE64URL_BODY_RE.test(body)) {
    throw new Error('Invalid z1 handoff payload: contains non-base64url characters.');
  }
  const compressed = fromBase64Url(body);
  const chunks: Uint8Array[] = [];
  let totalDecoded = 0;
  let overflowErr: RangeError | null = null;
  let finished = false;

  const inflater = new Inflate((chunk, final) => {
    totalDecoded += chunk.byteLength;
    if (totalDecoded > maxDecodedBytes) {
      overflowErr = new RangeError(
        `Decoded z1 handoff payload exceeds max output budget (${maxDecodedBytes} bytes).`,
      );
      throw overflowErr;
    }
    chunks.push(chunk.slice());
    if (final) {
      finished = true;
    }
  });

  // Push in bounded slices so streaming inflation aborts early on decompression bombs.
  const sliceSize = 4096;
  try {
    for (let offset = 0; offset < compressed.length; offset += sliceSize) {
      const end = Math.min(offset + sliceSize, compressed.length);
      inflater.push(compressed.subarray(offset, end), end === compressed.length);
    }
    if (compressed.length === 0) {
      inflater.push(new Uint8Array(0), true);
    }
  } catch (err) {
    if (overflowErr) {
      throw overflowErr;
    }
    throw err;
  }

  if (overflowErr) {
    throw overflowErr;
  }
  if (!finished) {
    throw new Error('Truncated or invalid z1 deflate stream.');
  }

  const combined = new Uint8Array(totalDecoded);
  let pos = 0;
  for (const chunk of chunks) {
    combined.set(chunk, pos);
    pos += chunk.byteLength;
  }
  return JSON.parse(strFromU8(combined)) as T;
}

// ---------------------------------------------------------------------------
// 5. Unified Open Science Infra Cross-Studio Handoff (`osi-handoff-v2`)
// ---------------------------------------------------------------------------

export const OsiHandoffPayloadContractSchema = z.enum([
  'osi.panel.png/1',
  'osi.panel.svg/1',
  'osi.panel.svg-raster/1',
  'osi.table/1',
  'osi.table.measurements/1',
  'osi.regions/1',
  'osi.mask/1',
]);
export type OsiHandoffPayloadContract = z.infer<typeof OsiHandoffPayloadContractSchema>;

export const OsiHandoffCalibrationSchema = z.object({
  um_per_px: z.number().finite().positive().nullable(),
  umPerExportedPx: z.number().finite().positive().nullable().optional(),
  calibrationSource: z.enum(['embedded_metadata', 'user_calibrated', 'uncalibrated']),
  sourceWidthPx: z.number().int().positive(),
  sourceHeightPx: z.number().int().positive(),
  renderedWidthPx: z.number().int().positive().optional(),
  renderedHeightPx: z.number().int().positive().optional(),
  contentRect: z
    .object({
      x: z.number().finite(),
      y: z.number().finite(),
      width: z.number().positive(),
      height: z.number().positive(),
    })
    .optional(),
  scale: z.number().positive().optional(),
});
export type OsiHandoffCalibration = z.infer<typeof OsiHandoffCalibrationSchema>;

export const OsiHandoffV2Schema = z.object({
  protocol: z.literal('osi-handoff-v2'),
  handoffId: z.string().min(1),
  sentAt: z.string().datetime({ offset: true }),
  sourceApp: z.string().min(1),
  sourceVersion: z.string().min(1),
  targetApp: z.string().min(1),
  payloadContract: OsiHandoffPayloadContractSchema,
  provenance: z.object({
    sourceSha256: z.string().min(1).nullable(),
    recipeSha256: z.string().min(1).nullable().optional(),
    artifactSha256: z.string().min(1).optional(),
    ruo: z.boolean().default(true),
  }),
  calibration: OsiHandoffCalibrationSchema.optional(),
  styleContract: z
    .object({
      paletteId: z.literal('okabe-ito').default('okabe-ito'),
      fontFloorPt: z.number().min(7).default(7),
    })
    .default({ paletteId: 'okabe-ito', fontFloorPt: 7 }),
  metadata: z.record(z.string(), z.unknown()).default({}),
});
export type OsiHandoffV2 = z.infer<typeof OsiHandoffV2Schema>;
