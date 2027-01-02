import {
  BIOSUITE_PORTS,
  OKABE_ITO_PALETTE,
  PrivacyTier,
  PrivacyTierSchema,
} from '@pixelogy/data';
import { z } from 'zod';
import { canonicalJson, sha256Bytes, sha256Hex } from './utils/hash.js';

// ===========================================================================
// Protocol Constants, Peer Allowlist, & Typed Errors
// ===========================================================================

export const OSI_LIVE_V2_PROTOCOL = 'osi-live-v2' as const;

/**
 * Strictly bounded Open Science Infra peer allowlist for `osi-live-v2`.
 * Only these 6 OSI applications are permitted to exchange live envelopes.
 */
export const OSI_LIVE_V2_APPS = [
  'pixelogy',
  'flowcyto',
  'pstash',
  'figsmith',
  'sigcurve',
  'openscienceinfra-ios',
] as const;

export const OsiLiveAppIdSchema = z.enum(OSI_LIVE_V2_APPS);
export type OsiLiveAppId = z.infer<typeof OsiLiveAppIdSchema>;

export const OSI_LIVE_V2_PORTS: Readonly<Record<OsiLiveAppId, number>> = {
  pstash: 47821,
  flowcyto: BIOSUITE_PORTS.flowcyto,
  sigcurve: BIOSUITE_PORTS.sigcurve,
  pixelogy: BIOSUITE_PORTS.pixelogy,
  figsmith: 47861,
  'openscienceinfra-ios': 47881,
};

export const MIN_OSI_HMAC_SECRET_BYTES = 16;
export const DEFAULT_OSI_MAX_AGE_MS = 5 * 60 * 1000;
export const DEFAULT_OSI_MAX_FUTURE_SKEW_MS = 30 * 1000;
export const DEFAULT_OSI_REPLAY_CACHE_MAX = 10_000;

export type OsiLiveErrorCode =
  | 'OSI_NON_LOOPBACK_HOST'
  | 'OSI_AIRGAPPED_REFUSED'
  | 'OSI_INVALID_ENVELOPE'
  | 'OSI_INVALID_SIGNATURE'
  | 'OSI_REPLAY_DETECTED'
  | 'OSI_EXPIRED_ENVELOPE'
  | 'OSI_FUTURE_TIMESTAMP'
  | 'OSI_WEAK_SECRET'
  | 'OSI_APP_MISMATCH'
  | 'OSI_IMAGE_MISMATCH'
  | 'OSI_RECEIPT_MISMATCH'
  | 'OSI_PSEUDOREPLICATION_BLOCKED'
  | 'OSI_PAIRING_EXPIRED'
  | 'OSI_PAIRING_MISMATCH'
  | 'OSI_THUMBNAIL_DIGEST_MISMATCH';

export class OsiLiveError extends Error {
  readonly code: OsiLiveErrorCode;
  readonly details?: Record<string, unknown>;

  constructor(code: OsiLiveErrorCode, message: string, details?: Record<string, unknown>) {
    super(message);
    this.name = 'OsiLiveError';
    this.code = code;
    this.details = details;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const HEX_COLOR_RE = /^#[0-9A-Fa-f]{6}$/;
const NONCE_RE = /^[A-Za-z0-9_-]{16,128}$/;
const STUDY_PATH_RE = /^(?!\/)(?!\\)(?!.*(?:^|[\\/])\.\.(?:[\\/]|$))[^\x00-\x1f\x7f]+\.pixelogy-study$/;

const textEncoder = new TextEncoder();

// ===========================================================================
// 1. Strict Loopback-Only URL Validator & Air-Gapped Transport Policy
// ===========================================================================

export type LoopbackProtocol = 'ws:' | 'wss:' | 'http:' | 'https:';

export interface LoopbackUrlValidationOptions {
  allowedProtocols?: ReadonlyArray<LoopbackProtocol>;
  requirePort?: boolean;
}

export interface ValidatedLoopbackOsiUrl {
  url: URL;
  protocol: LoopbackProtocol;
  host: '127.0.0.1' | '::1' | 'localhost';
  port: number | null;
}

const DEFAULT_LOOPBACK_PROTOCOLS: ReadonlyArray<LoopbackProtocol> = [
  'ws:',
  'wss:',
  'http:',
  'https:',
];

const STRICT_RAW_LOOPBACK_HOST_RE = /^(?:127\.0\.0\.1|localhost|\[::1\])$/i;

/**
 * Strictly validates that a URL targets ONLY a local loopback endpoint
 * (`127.0.0.1`, `::1`, or `localhost`), rejecting all external hosts, LAN IPs,
 * IPv4-mapped IPv6 bypasses, octal/decimal/shortened IPv4 encodings, trailing dots,
 * embedded credentials (`user@host`), port `:0`, and non-HTTP/WS schemes.
 */
export function parseLoopbackOsiUrl(
  rawUrl: string,
  options?: LoopbackUrlValidationOptions,
): ValidatedLoopbackOsiUrl | null {
  if (typeof rawUrl !== 'string' || rawUrl.length === 0 || rawUrl.length > 2048) {
    return null;
  }
  if (/[\s\x00-\x1f\x7f]/.test(rawUrl)) {
    return null;
  }

  const allowedProtocols = options?.allowedProtocols ?? DEFAULT_LOOPBACK_PROTOCOLS;

  // Inspect raw authority before WHATWG URL normalization so tricks like
  // `http://0177.0.0.1`, `http://2130706433`, `http://127.1`, `http://localhost.`
  // or `http://127.0.0.1:0` cannot sneak past normalization.
  const schemeMatch = rawUrl.match(/^([a-zA-Z][a-zA-Z0-9+.-]*:)\/\//);
  if (!schemeMatch) {
    return null;
  }
  const rawScheme = schemeMatch[1]!.toLowerCase() as LoopbackProtocol;
  if (!allowedProtocols.includes(rawScheme)) {
    return null;
  }

  const afterScheme = rawUrl.slice(schemeMatch[0].length);
  const authority = afterScheme.split(/[/?#]/)[0] ?? '';
  if (authority.length === 0 || authority.includes('@') || authority.includes('\\')) {
    return null;
  }

  let rawHostPart = authority;
  let rawPortPart: string | null = null;
  if (authority.startsWith('[')) {
    const closeBracket = authority.indexOf(']');
    if (closeBracket < 0) return null;
    rawHostPart = authority.slice(0, closeBracket + 1);
    const rest = authority.slice(closeBracket + 1);
    if (rest.length > 0) {
      if (!rest.startsWith(':')) return null;
      rawPortPart = rest.slice(1);
    }
  } else {
    const firstColon = authority.indexOf(':');
    if (firstColon >= 0) {
      if (authority.indexOf(':', firstColon + 1) >= 0) return null;
      rawHostPart = authority.slice(0, firstColon);
      rawPortPart = authority.slice(firstColon + 1);
    }
  }

  if (!STRICT_RAW_LOOPBACK_HOST_RE.test(rawHostPart)) {
    return null;
  }

  let validatedPort: number | null = null;
  if (rawPortPart !== null) {
    if (!/^\d{1,5}$/.test(rawPortPart)) {
      return null;
    }
    const portNum = Number(rawPortPart);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return null;
    }
    validatedPort = portNum;
  } else if (options?.requirePort) {
    return null;
  }

  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return null;
  }

  if (!allowedProtocols.includes(parsed.protocol as LoopbackProtocol)) {
    return null;
  }
  if (parsed.username !== '' || parsed.password !== '') {
    return null;
  }

  const parsedHost = parsed.hostname.toLowerCase();
  let normalizedHost: '127.0.0.1' | '::1' | 'localhost';
  if (parsedHost === '127.0.0.1') {
    normalizedHost = '127.0.0.1';
  } else if (parsedHost === 'localhost') {
    normalizedHost = 'localhost';
  } else if (parsedHost === '::1' || parsedHost === '[::1]') {
    normalizedHost = '::1';
  } else {
    return null;
  }

  return {
    url: parsed,
    protocol: parsed.protocol as LoopbackProtocol,
    host: normalizedHost,
    port: validatedPort,
  };
}

export function isLoopbackOsiUrl(
  rawUrl: string,
  options?: LoopbackUrlValidationOptions,
): boolean {
  return parseLoopbackOsiUrl(rawUrl, options) !== null;
}

export function assertLoopbackOsiUrl(
  rawUrl: string,
  options?: LoopbackUrlValidationOptions,
): ValidatedLoopbackOsiUrl {
  const validated = parseLoopbackOsiUrl(rawUrl, options);
  if (!validated) {
    throw new OsiLiveError(
      'OSI_NON_LOOPBACK_HOST',
      `Rejected non-loopback or malformed OSI endpoint URL "${rawUrl}". Only strict loopback hosts (127.0.0.1, ::1, localhost) are permitted.`,
      { url: rawUrl },
    );
  }
  return validated;
}

export const LoopbackOsiUrlSchema = z.string().refine((value) => isLoopbackOsiUrl(value), {
  message:
    'Endpoint must be a strict loopback URL (127.0.0.1, ::1, or localhost); non-loopback hosts are forbidden.',
});

export interface OsiAirGappedTransportDecision {
  allowed: true;
  privacyTier: PrivacyTier;
  airGappedCompatible: true;
  externalHostsPermitted: false;
  host: '127.0.0.1' | '::1' | 'localhost';
  port: number | null;
  protocol: LoopbackProtocol;
}

/**
 * Enforces the hard Air-Gapped IPC security invariant aligned with `osi-live-v2-transport.ts`
 * and Rust `osi_live_v2.rs`:
 * - In `airgapped_local_only`, ALL `osi-live-v2` inter-app transport is unconditionally refused
 *   (`OSI_AIRGAPPED_REFUSED`).
 * - External/non-loopback hosts are NEVER permitted in ANY privacy tier.
 */
export function assertOsiAirGappedTransportAllowed(
  rawUrl: string,
  privacyTier: PrivacyTier = 'open_local_default',
  options?: LoopbackUrlValidationOptions,
): OsiAirGappedTransportDecision {
  const parsedTier = PrivacyTierSchema.parse(privacyTier);
  const validated = assertLoopbackOsiUrl(rawUrl, options);
  if (parsedTier === 'airgapped_local_only') {
    throw new OsiLiveError(
      'OSI_AIRGAPPED_REFUSED',
      'osi-live-v2 inter-app transport is unconditionally refused in airgapped_local_only mode.',
    );
  }
  return {
    allowed: true,
    privacyTier: parsedTier,
    airGappedCompatible: true,
    externalHostsPermitted: false,
    host: validated.host,
    port: validated.port,
    protocol: validated.protocol,
  };
}

// ===========================================================================
// 2. Cryptographic Helpers (Web Crypto / Node `crypto` HMAC-SHA256 + Constant-Time)
// ===========================================================================

function toSecretBytes(secret: string | Uint8Array): Uint8Array {
  const bytes = typeof secret === 'string' ? textEncoder.encode(secret) : secret;
  if (bytes.byteLength < MIN_OSI_HMAC_SECRET_BYTES) {
    throw new OsiLiveError(
      'OSI_WEAK_SECRET',
      `OSI HMAC secret must be at least ${MIN_OSI_HMAC_SECRET_BYTES} bytes; received ${bytes.byteLength} bytes.`,
    );
  }
  return bytes;
}

function bytesToHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.byteLength; i += 1) {
    out += bytes[i]!.toString(16).padStart(2, '0');
  }
  return out;
}

function hexToBytes(hex: string): Uint8Array | null {
  if (hex.length % 2 !== 0 || !/^[0-9a-f]+$/i.test(hex)) {
    return null;
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function bytesToBase64Url(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64url');
  }
  let bin = '';
  for (let i = 0; i < bytes.byteLength; i += 1) {
    bin += String.fromCharCode(bytes[i]!);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64ToBytes(b64: string): Uint8Array {
  const cleaned = b64.replace(/\s+/g, '');
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(cleaned) || cleaned.length % 4 !== 0) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'Invalid base64 payload encoding.');
  }
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(cleaned, 'base64'));
  }
  const bin = atob(cleaned);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function base64UrlToBytes(b64u: string): Uint8Array {
  if (!/^[A-Za-z0-9_-]+$/.test(b64u)) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'Invalid base64url payload encoding.');
  }
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(b64u, 'base64url'));
  }
  const padded = b64u.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (b64u.length % 4)) % 4);
  return base64ToBytes(padded);
}

/**
 * Generates a cryptographically random URL-safe replay-protection nonce.
 */
export function generateOsiNonce(byteLength = 24): string {
  const len = Math.max(12, Math.min(64, Math.floor(byteLength)));
  const bytes = new Uint8Array(len);
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
    return bytesToBase64Url(bytes);
  }
  throw new OsiLiveError(
    'OSI_INVALID_ENVELOPE',
    'Cryptographically secure RNG (crypto.getRandomValues) is required to generate osi-live-v2 nonces.',
  );
}

/**
 * Constant-time byte-buffer equality check (zero early exits on byte mismatch).
 */
export function constantTimeEqualBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.byteLength; i += 1) {
    diff |= a[i]! ^ b[i]!;
  }
  return diff === 0;
}

async function computeHmacSha256Bytes(
  secretBytes: Uint8Array,
  messageBytes: Uint8Array,
): Promise<Uint8Array> {
  // Prefer standard Web Crypto API (works in Node 20+, browsers, Tauri WebView)
  if (typeof globalThis.crypto?.subtle?.importKey === 'function') {
    const keyCopy = new Uint8Array(secretBytes.byteLength);
    keyCopy.set(secretBytes);
    const msgCopy = new Uint8Array(messageBytes.byteLength);
    msgCopy.set(messageBytes);
    const key = await globalThis.crypto.subtle.importKey(
      'raw',
      keyCopy,
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['sign'],
    );
    const sigBuf = await globalThis.crypto.subtle.sign('HMAC', key, msgCopy);
    return new Uint8Array(sigBuf);
  }

  // Fallback to Node.js `node:crypto`
  const nodeCrypto = await import('node:crypto');
  const mac = nodeCrypto.createHmac('sha256', Buffer.from(secretBytes)).update(messageBytes).digest();
  return new Uint8Array(mac.buffer, mac.byteOffset, mac.byteLength);
}

// ===========================================================================
// 3. Bidirectional Typed Schemas (`osi-live-v2`)
// ===========================================================================

// ---------------------------------------------------------------------------
// 3.1 Pixelogy <-> FlowCyto (Spatial Back-Gating)
// ---------------------------------------------------------------------------

export const FlowCytoPushCellsV2Schema = z
  .object({
    kind: z.literal('flowcyto.push_cells.v2'),
    studyId: z.string().min(1),
    imageId: z.string().min(1),
    imageSha256: z.string().regex(SHA256_HEX_RE),
    pixelSizeUm: z.number().finite().positive(),
    imageWidthPx: z.number().int().positive(),
    imageHeightPx: z.number().int().positive(),
    channelNames: z.array(z.string().min(1)).min(1),
    featureNames: z.array(z.string().min(1)).min(1),
    cellIds: z.array(z.number().int().nonnegative()).min(1),
    centroidsPx: z.array(z.tuple([z.number().finite().nonnegative(), z.number().finite().nonnegative()])),
    areasPx: z.array(z.number().finite().positive()).optional(),
    matrix: z.array(z.array(z.number().finite())),
    chunkIndex: z.number().int().nonnegative().default(0),
    totalChunks: z.number().int().positive().default(1),
  })
  .superRefine((data, ctx) => {
    const nCells = data.cellIds.length;
    const nFeatures = data.featureNames.length;
    if (data.centroidsPx.length !== nCells) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['centroidsPx'],
        message: `centroidsPx length (${data.centroidsPx.length}) must equal cellIds length (${nCells}).`,
      });
    }
    if (data.areasPx && data.areasPx.length !== nCells) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['areasPx'],
        message: `areasPx length (${data.areasPx.length}) must equal cellIds length (${nCells}).`,
      });
    }
    if (data.matrix.length !== nCells) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['matrix'],
        message: `matrix row count (${data.matrix.length}) must equal cellIds length (${nCells}).`,
      });
    }
    const seen = new Set<number>();
    for (let i = 0; i < nCells; i += 1) {
      const id = data.cellIds[i]!;
      if (seen.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['cellIds', i],
          message: `Duplicate cellId ${id} in FlowCytoPushCellsV2.`,
        });
        break;
      }
      seen.add(id);
      const row = data.matrix[i];
      if (row && row.length !== nFeatures) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['matrix', i],
          message: `matrix row ${i} has ${row.length} columns; expected ${nFeatures}.`,
        });
        break;
      }
    }
    if (data.chunkIndex >= data.totalChunks) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['chunkIndex'],
        message: `chunkIndex (${data.chunkIndex}) must be < totalChunks (${data.totalChunks}).`,
      });
    }
  });
export type FlowCytoPushCellsV2 = z.infer<typeof FlowCytoPushCellsV2Schema>;

export const FlowCytoGateStatsV2Schema = z.object({
  totalEvents: z.number().int().nonnegative(),
  gatedEvents: z.number().int().nonnegative(),
  pctOfTotal: z.number().finite().min(0).max(100),
  pctOfParent: z.number().finite().min(0).max(100).optional(),
  medianByChannel: z.record(z.string(), z.number().finite()).default({}),
});
export type FlowCytoGateStatsV2 = z.infer<typeof FlowCytoGateStatsV2Schema>;

export const FlowCytoGateSelectionV2Schema = z.object({
  kind: z.literal('flowcyto.gate_selection.v2'),
  imageId: z.string().min(1),
  imageSha256: z.string().regex(SHA256_HEX_RE),
  gateId: z.string().min(1),
  gatePath: z.array(z.string().min(1)).min(1),
  selectedCellIds: z.array(z.number().int().nonnegative()),
  colorHex: z.string().regex(HEX_COLOR_RE),
  opacity: z.number().finite().min(0).max(1).default(0.85),
  seq: z.number().int().nonnegative(),
  interactionState: z.enum(['dragging', 'committed']).default('committed'),
  stats: FlowCytoGateStatsV2Schema,
});
export type FlowCytoGateSelectionV2 = z.infer<typeof FlowCytoGateSelectionV2Schema>;

// ---------------------------------------------------------------------------
// 3.2 Pixelogy <-> pStash (Cloning-to-Gel Verification Loop)
// ---------------------------------------------------------------------------

export const PStashExpectedLaneV2Schema = z.object({
  laneIndex: z.number().int().positive(),
  constructId: z.string().min(1),
  constructName: z.string().min(1),
  assayKind: z.enum([
    'restriction_digest',
    'colony_pcr',
    'uncut_control',
    'negative_control',
    'ladder',
  ]),
  enzymes: z.array(z.string().min(1)).optional(),
  expectedFragmentsBp: z.array(z.number().finite().positive()).default([]),
  expectedTotalSizeBp: z.number().finite().positive().optional(),
  tolerancePct: z.number().finite().positive().max(50).optional(),
  isUncutControl: z.boolean().default(false),
});
export type PStashExpectedLaneV2 = z.infer<typeof PStashExpectedLaneV2Schema>;

export const PStashExpectedDigestV2Schema = z
  .object({
    kind: z.literal('pstash.expected_digest.v2'),
    assayId: z.string().min(1),
    studyTitle: z.string().min(1),
    gelPercentAgarose: z.number().finite().positive().max(20).optional(),
    tolerancePct: z.number().finite().positive().max(50).default(6),
    minPeakSnr: z.number().finite().positive().default(3.5),
    lanes: z.array(PStashExpectedLaneV2Schema).min(1),
  })
  .superRefine((data, ctx) => {
    const seen = new Set<number>();
    for (let i = 0; i < data.lanes.length; i += 1) {
      const idx = data.lanes[i]!.laneIndex;
      if (seen.has(idx)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['lanes', i, 'laneIndex'],
          message: `Duplicate laneIndex ${idx} in PStashExpectedDigestV2.`,
        });
      }
      seen.add(idx);
    }
  });
export type PStashExpectedDigestV2 = z.infer<typeof PStashExpectedDigestV2Schema>;

export const GelLaneVerdictSchema = z.enum(['PASS', 'PARTIAL_DIGEST', 'FAIL']);
export type GelLaneVerdict = z.infer<typeof GelLaneVerdictSchema>;

export const GelMatchedBandV2Schema = z.object({
  expectedBp: z.number().finite().positive(),
  observedBp: z.number().finite().positive(),
  residualBp: z.number().finite(),
  errorPct: z.number().finite(),
});
export type GelMatchedBandV2 = z.infer<typeof GelMatchedBandV2Schema>;

export const GelPartialDigestBandV2Schema = z.object({
  observedBp: z.number().finite().positive(),
  constituentFragmentsBp: z.array(z.number().finite().positive()).min(2),
  expectedSumBp: z.number().finite().positive(),
  residualBp: z.number().finite(),
  errorPct: z.number().finite(),
});
export type GelPartialDigestBandV2 = z.infer<typeof GelPartialDigestBandV2Schema>;

export const PixelogyGelLaneVerdictV2Schema = z.object({
  laneIndex: z.number().int().positive(),
  constructId: z.string().min(1),
  constructName: z.string().min(1),
  assayKind: PStashExpectedLaneV2Schema.shape.assayKind,
  verdict: GelLaneVerdictSchema,
  reason: z.string().min(1),
  expectedFragmentsBp: z.array(z.number().finite().positive()),
  observedFragmentsBp: z.array(z.number().finite().positive()),
  matchedBands: z.array(GelMatchedBandV2Schema),
  partialDigestBands: z.array(GelPartialDigestBandV2Schema),
  missingFragmentsBp: z.array(z.number().finite().positive()),
  unexpectedFragmentsBp: z.array(z.number().finite().positive()),
  maxAbsResidualBp: z.number().finite().nonnegative(),
  meanAbsResidualBp: z.number().finite().nonnegative(),
  maxAbsErrorPct: z.number().finite().nonnegative(),
  uncutControlDetected: z.boolean(),
});
export type PixelogyGelLaneVerdictV2 = z.infer<typeof PixelogyGelLaneVerdictV2Schema>;

export const VerifiedThumbnailPayloadV2Schema = z.object({
  mimeType: z.enum(['image/png', 'image/webp', 'image/svg+xml']),
  widthPx: z.number().int().positive(),
  heightPx: z.number().int().positive(),
  sha256: z.string().regex(SHA256_HEX_RE),
  dataBase64: z.string().min(1).max(2_000_000),
});
export type VerifiedThumbnailPayloadV2 = z.infer<typeof VerifiedThumbnailPayloadV2Schema>;

export const PixelogyGelVerificationV2Schema = z.object({
  kind: z.literal('pixelogy.gel_verification.v2'),
  assayId: z.string().min(1),
  rawGelSha256: z.string().regex(SHA256_HEX_RE),
  calibrationR2: z.number().finite().min(0).max(1),
  overallVerdict: GelLaneVerdictSchema,
  verifiedAtIso: z.string().datetime({ offset: true }),
  lanes: z.array(PixelogyGelLaneVerdictV2Schema).min(1),
  thumbnail: VerifiedThumbnailPayloadV2Schema,
});
export type PixelogyGelVerificationV2 = z.infer<typeof PixelogyGelVerificationV2Schema>;

// ---------------------------------------------------------------------------
// 3.3 Pixelogy <-> FigSmith (Live Recipe-Linked Figure Panels)
// ---------------------------------------------------------------------------

export const FigSmithChannelLutV2Schema = z.object({
  channelIndex: z.number().int().nonnegative(),
  name: z.string().min(1),
  colorHex: z.string().regex(HEX_COLOR_RE),
  minVal: z.number().finite(),
  maxVal: z.number().finite(),
  gamma: z.number().finite().positive().default(1),
  visible: z.boolean().default(true),
});
export type FigSmithChannelLutV2 = z.infer<typeof FigSmithChannelLutV2Schema>;

export const FigSmithDisplayLutSpecV2Schema = z.object({
  paletteId: z.string().min(1),
  okabeItoCompliant: z.boolean(),
  channels: z.array(FigSmithChannelLutV2Schema).min(1),
});
export type FigSmithDisplayLutSpecV2 = z.infer<typeof FigSmithDisplayLutSpecV2Schema>;

export const FigSmithScaleBarSpecV2Schema = z
  .object({
    physicalLength: z.number().finite().positive(),
    unit: z.enum(['nm', 'um', 'mm']),
    umPerPx: z.number().finite().positive().nullable(),
    calibrationStatus: z.enum(['measured', 'bound', 'refused']),
    position: z
      .enum(['bottom_right', 'bottom_left', 'top_right', 'top_left', 'external_below'])
      .default('bottom_right'),
    colorHex: z.string().regex(HEX_COLOR_RE).default('#FFFFFF'),
    showLabel: z.boolean().default(true),
  })
  .superRefine((bar, ctx) => {
    if (bar.calibrationStatus === 'refused' && bar.umPerPx !== null) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['umPerPx'],
        message: 'umPerPx must be null when calibrationStatus is "refused".',
      });
    }
    if (bar.calibrationStatus !== 'refused' && bar.umPerPx === null) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['umPerPx'],
        message: 'umPerPx must be positive when calibrationStatus is calibrated.',
      });
    }
  });
export type FigSmithScaleBarSpecV2 = z.infer<typeof FigSmithScaleBarSpecV2Schema>;

export const FigSmithPanelImagePayloadV2Schema = z.object({
  mimeType: z.enum(['image/png', 'image/svg+xml', 'image/webp']),
  widthPx: z.number().int().positive(),
  heightPx: z.number().int().positive(),
  sha256: z.string().regex(SHA256_HEX_RE),
  dataBase64: z.string().min(1),
});
export type FigSmithPanelImagePayloadV2 = z.infer<typeof FigSmithPanelImagePayloadV2Schema>;

export const FigSmithLinkedPanelV2Schema = z.object({
  kind: z.literal('figsmith.linked_panel.v2'),
  figureId: z.string().min(1),
  panelId: z.string().min(1),
  panelLabel: z.string().min(1),
  studyPath: z.string().regex(STUDY_PATH_RE, {
    message: 'studyPath must be a safe relative .pixelogy-study path without traversal.',
  }),
  sourceSha256: z.string().regex(SHA256_HEX_RE),
  quantDagSha256: z.string().regex(SHA256_HEX_RE),
  recipeSha256: z.string().regex(SHA256_HEX_RE),
  displayLutSpec: FigSmithDisplayLutSpecV2Schema,
  scaleBarSpec: FigSmithScaleBarSpecV2Schema,
  verifiedReceiptJson: z.string().min(2),
  revision: z.number().int().nonnegative().default(1),
  boundAtIso: z.string().datetime({ offset: true }),
  replicateCount: z.number().int().positive().optional(),
  imagePayload: FigSmithPanelImagePayloadV2Schema.optional(),
});
export type FigSmithLinkedPanelV2 = z.infer<typeof FigSmithLinkedPanelV2Schema>;

export const FigSmithRefreshTriggerV2Schema = z.enum([
  'lut_updated',
  'okabe_ito_palette_updated',
  'replicates_updated',
  'scale_bar_updated',
  'recipe_updated',
]);
export type FigSmithRefreshTriggerV2 = z.infer<typeof FigSmithRefreshTriggerV2Schema>;

export const FigSmithPanelRefreshEventV2Schema = z.object({
  kind: z.literal('figsmith.panel_refresh.v2'),
  figureId: z.string().min(1),
  panelId: z.string().min(1),
  revision: z.number().int().positive(),
  trigger: FigSmithRefreshTriggerV2Schema,
  previousRecipeSha256: z.string().regex(SHA256_HEX_RE),
  updatedRecipeSha256: z.string().regex(SHA256_HEX_RE),
  quantDagSha256: z.string().regex(SHA256_HEX_RE),
  quantDagUnchanged: z.boolean(),
  displayLutSpec: FigSmithDisplayLutSpecV2Schema.optional(),
  scaleBarSpec: FigSmithScaleBarSpecV2Schema.optional(),
  replicateCount: z.number().int().positive().optional(),
  verifiedReceiptJson: z.string().min(2),
  updatedAtIso: z.string().datetime({ offset: true }),
  imagePayload: FigSmithPanelImagePayloadV2Schema.optional(),
});
export type FigSmithPanelRefreshEventV2 = z.infer<typeof FigSmithPanelRefreshEventV2Schema>;

// ---------------------------------------------------------------------------
// 3.4 Pixelogy <-> SigCurve (SuperPlots & Cell Painting Morphological EC50)
// ---------------------------------------------------------------------------

export const SuperPlotObservationV2Schema = z.object({
  condition: z.string().min(1),
  biologicalReplicateId: z.string().min(1),
  technicalReplicateId: z.string().min(1).optional(),
  objectId: z.string().min(1).optional(),
  value: z.number().finite(),
});
export type SuperPlotObservationV2 = z.infer<typeof SuperPlotObservationV2Schema>;

export const SuperPlotReplicateSummaryV2Schema = z.object({
  condition: z.string().min(1),
  biologicalReplicateId: z.string().min(1),
  nObjects: z.number().int().positive(),
  mean: z.number().finite(),
  median: z.number().finite(),
  sd: z.number().finite().nonnegative(),
});
export type SuperPlotReplicateSummaryV2 = z.infer<typeof SuperPlotReplicateSummaryV2Schema>;

export const NestedLmeResultV2Schema = z.object({
  modelFormula: z.string().min(1),
  fixedEffectCondition: z.string().min(1),
  referenceCondition: z.string().min(1),
  randomEffectGroup: z.string().min(1),
  estimate: z.number().finite(),
  stdError: z.number().finite().positive(),
  df: z.number().finite().positive(),
  tStatistic: z.number().finite(),
  pValue: z.number().finite().min(0).max(1),
  adjustedPValue: z.number().finite().min(0).max(1).optional(),
  multipleTestingMethod: z.enum(['BH', 'Bonferroni', 'Holm', 'none']).default('BH'),
  nBiologicalReplicates: z.number().int().min(2),
  nTotalObjects: z.number().int().min(2),
  icc: z.number().finite().min(0).max(1).optional(),
});
export type NestedLmeResultV2 = z.infer<typeof NestedLmeResultV2Schema>;

export const SigCurveSuperPlotSyncV2Schema = z.object({
  kind: z.literal('sigcurve.superplot_sync.v2'),
  studyId: z.string().min(1),
  studyTitle: z.string().min(1),
  metricName: z.string().min(1),
  metricUnits: z.string().min(1).optional(),
  sourceSha256: z.string().regex(SHA256_HEX_RE),
  observations: z.array(SuperPlotObservationV2Schema).min(2),
  replicateSummaries: z.array(SuperPlotReplicateSummaryV2Schema).min(2),
  nestedLme: NestedLmeResultV2Schema,
});
export type SigCurveSuperPlotSyncV2 = z.infer<typeof SigCurveSuperPlotSyncV2Schema>;

export const DoseResponsePointV2Schema = z.object({
  concentration: z.number().finite().nonnegative(),
  biologicalReplicateId: z.string().min(1),
  wellId: z.string().min(1).optional(),
  phenotypicDistance: z.number().finite().nonnegative(),
  viabilityPct: z.number().finite().min(0).max(200),
  cellCount: z.number().int().nonnegative(),
  qcPass: z.boolean().default(true),
});
export type DoseResponsePointV2 = z.infer<typeof DoseResponsePointV2Schema>;

export const FourPlEc50FitV2Schema = z.object({
  ec50: z.number().finite().positive(),
  ec50Ci95: z.tuple([z.number().finite().positive(), z.number().finite().positive()]).optional(),
  hillSlope: z.number().finite(),
  bottom: z.number().finite(),
  top: z.number().finite(),
  rSquared: z.number().finite().min(0).max(1),
  converged: z.boolean(),
  cytotoxicityFlagged: z.boolean(),
  viabilityIc50: z.number().finite().positive().optional(),
});
export type FourPlEc50FitV2 = z.infer<typeof FourPlEc50FitV2Schema>;

export const SigCurveDoseResponseSyncV2Schema = z.object({
  kind: z.literal('sigcurve.dose_response_sync.v2'),
  studyId: z.string().min(1),
  compoundId: z.string().min(1),
  compoundName: z.string().min(1),
  concentrationUnit: z.enum(['pM', 'nM', 'uM', 'mM']),
  distanceMetric: z.enum(['mahalanobis', 'cosine', 'euclidean', 'grit']),
  controlLabel: z.string().min(1).default('DMSO'),
  sourceSha256: z.string().regex(SHA256_HEX_RE),
  points: z.array(DoseResponsePointV2Schema).min(4),
  fourPlFit: FourPlEc50FitV2Schema.optional(),
});
export type SigCurveDoseResponseSyncV2 = z.infer<typeof SigCurveDoseResponseSyncV2Schema>;

// ---------------------------------------------------------------------------
// 3.5 Pixelogy <-> OpenScienceInfra-iOS (Apple Pencil Stream & QR Pairing)
// ---------------------------------------------------------------------------

export const IOS_PENCIL_TOOLS_V2 = [
  'sam2_box',
  'sam2_point',
  'split_knife',
  'merge_lasso',
  'neurite_trace',
  'roi_polygon',
] as const;

export const IosPencilToolV2Schema = z.enum(IOS_PENCIL_TOOLS_V2);
export type IosPencilToolV2 = z.infer<typeof IosPencilToolV2Schema>;

export const IosPencilPointV2Schema = z.object({
  xNorm: z.number().finite().min(0).max(1),
  yNorm: z.number().finite().min(0).max(1),
  pressure: z.number().finite().min(0).max(1),
  altitudeRad: z.number().finite().min(0).max(Math.PI / 2 + 1e-6),
  azimuthRad: z.number().finite().min(0).max(2 * Math.PI + 1e-6).default(0),
  timestampMs: z.number().finite().nonnegative(),
});
export type IosPencilPointV2 = z.infer<typeof IosPencilPointV2Schema>;

export const IosPencilStrokeV2Schema = z.object({
  kind: z.literal('ios.pencil_stroke.v2'),
  sessionId: z.string().min(1),
  imageId: z.string().min(1),
  imageSha256: z.string().regex(SHA256_HEX_RE),
  strokeId: z.string().min(1),
  seq: z.number().int().nonnegative(),
  phase: z.enum(['began', 'moved', 'ended', 'cancelled']),
  tool: IosPencilToolV2Schema,
  labelClassId: z.number().int().min(0).max(255).optional(),
  points: z.array(IosPencilPointV2Schema).min(1),
});
export type IosPencilStrokeV2 = z.infer<typeof IosPencilStrokeV2Schema>;

export const IosQrPairingChallengeV2Schema = z.object({
  kind: z.literal('ios.qr_pairing_challenge.v2'),
  protocol: z.literal(OSI_LIVE_V2_PROTOCOL),
  sessionId: z.string().min(8).max(128),
  wsUrl: LoopbackOsiUrlSchema,
  pairingCode: z.string().regex(/^[A-Za-z0-9_-]{12,128}$/),
  hmacSecretB64Url: z.string().regex(/^[A-Za-z0-9_-]{22,128}$/),
  issuedAtIso: z.string().datetime({ offset: true }),
  expiresAtIso: z.string().datetime({ offset: true }),
  allowedTools: z.array(IosPencilToolV2Schema).min(1),
});
export type IosQrPairingChallengeV2 = z.infer<typeof IosQrPairingChallengeV2Schema>;

export const IOS_PENCIL_GENERATIONS_V2 = [
  'apple_pencil_1',
  'apple_pencil_2',
  'apple_pencil_usb_c',
  'apple_pencil_pro',
] as const;

export const IosPencilGenerationV2Schema = z.enum(IOS_PENCIL_GENERATIONS_V2);
export type IosPencilGenerationV2 = z.infer<typeof IosPencilGenerationV2Schema>;

export const PLATE_96_SPAN_AXES_V2 = [
  'outer_length',
  'outer_width',
  'well_span_12_cols',
  'well_span_8_rows',
  'well_pitch',
] as const;

export const Plate96SpanAxisV2Schema = z.enum(PLATE_96_SPAN_AXES_V2);
export type Plate96SpanAxisV2 = z.infer<typeof Plate96SpanAxisV2Schema>;

export const CaptureCalibrationReferenceV2Schema = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('petri_dish_90mm'),
    measuredDiameterPx: z.number().finite().positive(),
    diameterMm: z.number().finite().positive().optional(),
  }),
  z.object({
    kind: z.literal('plate_96_well'),
    measuredSpanPx: z.number().finite().positive(),
    spanAxis: Plate96SpanAxisV2Schema.optional(),
  }),
  z.object({
    kind: z.literal('fiducial_ruler'),
    measuredSpanPx: z.number().finite().positive(),
    knownLengthMm: z.number().finite().positive(),
  }),
]);
export type CaptureCalibrationReferenceV2 = z.infer<typeof CaptureCalibrationReferenceV2Schema>;

export const IosQrPairingAckV2Schema = z.object({
  kind: z.literal('ios.qr_pairing_ack.v2'),
  sessionId: z.string().min(8).max(128),
  deviceName: z.string().min(1).max(128),
  iosAppVersion: z.string().min(1).max(64),
  pencilGeneration: IosPencilGenerationV2Schema,
  pairingCodeSha256: z.string().regex(SHA256_HEX_RE),
  acceptedAtIso: z.string().datetime({ offset: true }),
  calibrationReference: CaptureCalibrationReferenceV2Schema.optional(),
});
export type IosQrPairingAckV2 = z.infer<typeof IosQrPairingAckV2Schema>;

// ---------------------------------------------------------------------------
// 3.6 Unified Discriminated Union & Signed Envelope Schema
// ---------------------------------------------------------------------------

export const OsiLivePayloadV2Schema = z.union([
  FlowCytoPushCellsV2Schema,
  FlowCytoGateSelectionV2Schema,
  PStashExpectedDigestV2Schema,
  PixelogyGelVerificationV2Schema,
  FigSmithLinkedPanelV2Schema,
  FigSmithPanelRefreshEventV2Schema,
  SigCurveSuperPlotSyncV2Schema,
  SigCurveDoseResponseSyncV2Schema,
  IosPencilStrokeV2Schema,
  IosQrPairingChallengeV2Schema,
  IosQrPairingAckV2Schema,
]);
export type OsiLivePayloadV2 = z.infer<typeof OsiLivePayloadV2Schema>;
export type OsiLiveMessageKind = OsiLivePayloadV2['kind'];

export const OsiSignedEnvelopeV2Schema = z
  .object({
    protocol: z.literal(OSI_LIVE_V2_PROTOCOL),
    envelopeId: z.string().min(1).max(128),
    sourceApp: OsiLiveAppIdSchema,
    targetApp: OsiLiveAppIdSchema,
    messageType: z.string().min(1),
    sentAtIso: z.string().datetime({ offset: true }),
    nonce: z.string().regex(NONCE_RE),
    seq: z.number().int().nonnegative().optional(),
    payload: OsiLivePayloadV2Schema,
    hmacAlg: z.literal('HMAC-SHA256'),
    hmacSha256: z.string().regex(SHA256_HEX_RE),
  })
  .superRefine((env, ctx) => {
    if (env.sourceApp === env.targetApp) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['targetApp'],
        message: 'sourceApp and targetApp must differ to prevent reflection attacks.',
      });
    }
    if (env.messageType !== env.payload.kind) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['messageType'],
        message: `messageType "${env.messageType}" does not match payload.kind "${env.payload.kind}".`,
      });
    }
  });

export type OsiSignedEnvelopeV2<TPayload extends OsiLivePayloadV2 = OsiLivePayloadV2> = Omit<
  z.infer<typeof OsiSignedEnvelopeV2Schema>,
  'payload' | 'messageType'
> & {
  messageType: TPayload['kind'];
  payload: TPayload;
};

// ===========================================================================
// 4. HMAC-SHA256 Envelope Signing, Replay Guard & Constant-Time Verification
// ===========================================================================

export class OsiReplayGuard {
  private readonly seen = new Map<string, number>();
  private readonly maxAgeMs: number;
  private readonly maxEntries: number;

  constructor(options?: { maxAgeMs?: number; maxEntries?: number }) {
    this.maxAgeMs = options?.maxAgeMs ?? DEFAULT_OSI_MAX_AGE_MS;
    this.maxEntries = options?.maxEntries ?? DEFAULT_OSI_REPLAY_CACHE_MAX;
  }

  get size(): number {
    return this.seen.size;
  }

  prune(nowMs = Date.now()): number {
    let removed = 0;
    for (const [key, expiresAt] of this.seen.entries()) {
      if (expiresAt <= nowMs) {
        this.seen.delete(key);
        removed += 1;
      }
    }
    return removed;
  }

  hasSeen(sourceApp: OsiLiveAppId, nonce: string, nowMs = Date.now()): boolean {
    const key = `${sourceApp}:${nonce}`;
    const expiresAt = this.seen.get(key);
    if (expiresAt === undefined) return false;
    if (expiresAt <= nowMs) {
      this.seen.delete(key);
      return false;
    }
    return true;
  }

  record(sourceApp: OsiLiveAppId, nonce: string, nowMs = Date.now()): void {
    this.prune(nowMs);
    const key = `${sourceApp}:${nonce}`;
    const existing = this.seen.get(key);
    if (existing !== undefined && existing > nowMs) {
      throw new OsiLiveError(
        'OSI_REPLAY_DETECTED',
        `Replayed OSI nonce detected for sourceApp="${sourceApp}".`,
        { sourceApp, nonce },
      );
    }
    while (this.seen.size >= this.maxEntries) {
      const oldestKey = this.seen.keys().next().value;
      if (oldestKey === undefined) break;
      this.seen.delete(oldestKey);
    }
    this.seen.set(key, nowMs + this.maxAgeMs);
  }

  clear(): void {
    this.seen.clear();
  }
}

export interface SignOsiEnvelopeInput<TPayload extends OsiLivePayloadV2> {
  sourceApp: OsiLiveAppId;
  targetApp: OsiLiveAppId;
  payload: TPayload;
  envelopeId?: string;
  sentAtIso?: string;
  nonce?: string;
  seq?: number;
}

function buildEnvelopeSigningInput(unsigned: {
  protocol: typeof OSI_LIVE_V2_PROTOCOL;
  envelopeId: string;
  sourceApp: OsiLiveAppId;
  targetApp: OsiLiveAppId;
  messageType: string;
  sentAtIso: string;
  nonce: string;
  seq?: number;
  payload: OsiLivePayloadV2;
}): Uint8Array {
  const canonical = canonicalJson(unsigned);
  return textEncoder.encode(`${OSI_LIVE_V2_PROTOCOL}\n${canonical}`);
}

/**
 * Signs a typed `osi-live-v2` payload with HMAC-SHA256 over its RFC 8785 canonical JSON
 * representation, attaching a replay-protection nonce and ISO-8601 timestamp.
 */
export async function signOsiEnvelope<TPayload extends OsiLivePayloadV2>(
  input: SignOsiEnvelopeInput<TPayload>,
  secret: string | Uint8Array,
): Promise<OsiSignedEnvelopeV2<TPayload>> {
  const secretBytes = toSecretBytes(secret);
  const sourceApp = OsiLiveAppIdSchema.parse(input.sourceApp);
  const targetApp = OsiLiveAppIdSchema.parse(input.targetApp);
  if (sourceApp === targetApp) {
    throw new OsiLiveError(
      'OSI_APP_MISMATCH',
      `sourceApp and targetApp must differ; both were "${sourceApp}".`,
    );
  }

  const parsedPayload = OsiLivePayloadV2Schema.parse(input.payload) as TPayload;
  const nonce = input.nonce ?? generateOsiNonce(24);
  if (!NONCE_RE.test(nonce)) {
    throw new OsiLiveError(
      'OSI_INVALID_ENVELOPE',
      'OSI nonce must be 16..128 URL-safe base64/alphanumeric characters.',
    );
  }
  const sentAtIso = input.sentAtIso ?? new Date().toISOString();
  const envelopeId = input.envelopeId ?? `osi_${Date.now().toString(36)}_${generateOsiNonce(12)}`;

  const unsigned = {
    protocol: OSI_LIVE_V2_PROTOCOL,
    envelopeId,
    sourceApp,
    targetApp,
    messageType: parsedPayload.kind,
    sentAtIso,
    nonce,
    ...(input.seq !== undefined ? { seq: input.seq } : {}),
    payload: parsedPayload,
  };

  const signingBytes = buildEnvelopeSigningInput(unsigned);
  const macBytes = await computeHmacSha256Bytes(secretBytes, signingBytes);
  const hmacSha256 = bytesToHex(macBytes);

  const signed = OsiSignedEnvelopeV2Schema.parse({
    ...unsigned,
    hmacAlg: 'HMAC-SHA256',
    hmacSha256,
  });

  return signed as OsiSignedEnvelopeV2<TPayload>;
}

export interface VerifyOsiEnvelopeOptions {
  replayGuard?: OsiReplayGuard;
  nowMs?: number;
  maxAgeMs?: number;
  maxFutureSkewMs?: number;
  expectedSourceApp?: OsiLiveAppId;
  expectedTargetApp?: OsiLiveAppId;
  originUrl?: string;
  privacyTier?: PrivacyTier;
}

export interface VerifiedOsiEnvelopeResult<TPayload extends OsiLivePayloadV2 = OsiLivePayloadV2> {
  valid: true;
  envelope: OsiSignedEnvelopeV2<TPayload>;
  verifiedAtMs: number;
}

/**
 * Verifies an inbound `osi-live-v2` signed envelope using constant-time HMAC-SHA256
 * comparison, clock-skew / TTL bounds, optional loopback origin check, and replay-nonce
 * rejection. Nonces are recorded ONLY after cryptographic authentication succeeds.
 */
export async function verifyOsiEnvelope<TPayload extends OsiLivePayloadV2 = OsiLivePayloadV2>(
  rawEnvelope: unknown,
  secret: string | Uint8Array,
  options?: VerifyOsiEnvelopeOptions,
): Promise<VerifiedOsiEnvelopeResult<TPayload>> {
  const secretBytes = toSecretBytes(secret);

  if (options?.privacyTier === 'airgapped_local_only') {
    throw new OsiLiveError(
      'OSI_AIRGAPPED_REFUSED',
      'osi-live-v2 envelope verification is unconditionally refused in airgapped_local_only mode.',
    );
  }
  if (options?.originUrl !== undefined) {
    assertOsiAirGappedTransportAllowed(options.originUrl, options.privacyTier ?? 'open_local_default');
  }

  const parsedResult = OsiSignedEnvelopeV2Schema.safeParse(rawEnvelope);
  if (!parsedResult.success) {
    throw new OsiLiveError(
      'OSI_INVALID_ENVELOPE',
      `Invalid osi-live-v2 envelope: ${parsedResult.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; ')}`,
    );
  }
  const envelope = parsedResult.data;

  if (options?.expectedSourceApp && envelope.sourceApp !== options.expectedSourceApp) {
    throw new OsiLiveError(
      'OSI_APP_MISMATCH',
      `Expected sourceApp="${options.expectedSourceApp}", received "${envelope.sourceApp}".`,
    );
  }
  if (options?.expectedTargetApp && envelope.targetApp !== options.expectedTargetApp) {
    throw new OsiLiveError(
      'OSI_APP_MISMATCH',
      `Expected targetApp="${options.expectedTargetApp}", received "${envelope.targetApp}".`,
    );
  }

  const nowMs = options?.nowMs ?? Date.now();
  const maxAgeMs = options?.maxAgeMs ?? DEFAULT_OSI_MAX_AGE_MS;
  const maxFutureSkewMs = options?.maxFutureSkewMs ?? DEFAULT_OSI_MAX_FUTURE_SKEW_MS;
  const sentAtMs = Date.parse(envelope.sentAtIso);
  if (!Number.isFinite(sentAtMs)) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', `Invalid sentAtIso timestamp "${envelope.sentAtIso}".`);
  }
  if (nowMs - sentAtMs > maxAgeMs) {
    throw new OsiLiveError(
      'OSI_EXPIRED_ENVELOPE',
      `OSI envelope expired (${Math.round((nowMs - sentAtMs) / 1000)}s old; limit ${Math.round(maxAgeMs / 1000)}s).`,
    );
  }
  if (sentAtMs - nowMs > maxFutureSkewMs) {
    throw new OsiLiveError(
      'OSI_FUTURE_TIMESTAMP',
      `OSI envelope timestamp is ${Math.round((sentAtMs - nowMs) / 1000)}s in the future (limit ${Math.round(maxFutureSkewMs / 1000)}s).`,
    );
  }

  const unsigned = {
    protocol: envelope.protocol,
    envelopeId: envelope.envelopeId,
    sourceApp: envelope.sourceApp,
    targetApp: envelope.targetApp,
    messageType: envelope.messageType,
    sentAtIso: envelope.sentAtIso,
    nonce: envelope.nonce,
    ...(envelope.seq !== undefined ? { seq: envelope.seq } : {}),
    payload: envelope.payload,
  };
  const signingBytes = buildEnvelopeSigningInput(unsigned);
  const expectedMacBytes = await computeHmacSha256Bytes(secretBytes, signingBytes);
  const providedMacBytes = hexToBytes(envelope.hmacSha256);

  if (!providedMacBytes || !constantTimeEqualBytes(expectedMacBytes, providedMacBytes)) {
    throw new OsiLiveError(
      'OSI_INVALID_SIGNATURE',
      'HMAC-SHA256 verification failed: envelope payload or metadata was tampered or signed with the wrong secret.',
    );
  }

  // Record nonce strictly after authentication succeeds so invalid envelopes cannot poison the cache.
  if (options?.replayGuard) {
    options.replayGuard.record(envelope.sourceApp, envelope.nonce, nowMs);
  }

  return {
    valid: true,
    envelope: envelope as OsiSignedEnvelopeV2<TPayload>,
    verifiedAtMs: nowMs,
  };
}

// ===========================================================================
// 5. Workflow 1 Handler: Pixelogy <-> FlowCyto Spatial Back-Gating
// ===========================================================================

export interface FlowCytoSpatialSummaryV2 {
  gateId: string;
  gatePath: string[];
  totalCells: number;
  matchedCells: number;
  unmatchedCellIds: number[];
  selectedFraction: number;
  selectedPercent: number;
  centroidMeanUm: [number, number] | null;
  boundingBoxUm: {
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
    widthUm: number;
    heightUm: number;
  } | null;
  densityPerMm2: number;
  meanNearestNeighborUm: number | null;
  clarkEvansR: number | null;
  featureMeans: Record<string, number>;
}

export interface FlowCytoSpatialOverlayResultV2 {
  imageId: string;
  imageSha256: string;
  gateId: string;
  gatePath: string[];
  seq: number;
  interactionState: 'dragging' | 'committed';
  rgbaColor: [number, number, number, number];
  /** Dense cell-index LUT (`1` = gated, `0` = ungated), aligned to `pushCells.cellIds` */
  cellHighlightLut: Uint8Array;
  selectedCellIndices: number[];
  selectedCellIds: number[];
  /** Optional pixel-level binary viewport mask (`width * height`) when `labelMap` is provided */
  viewportMaskBinary?: Uint8Array;
  /** Optional pixel-level RGBA8 overlay (`width * height * 4`) when `labelMap` is provided */
  viewportMaskRgba?: Uint8Array;
  spatialSummary: FlowCytoSpatialSummaryV2;
}

export interface ApplyFlowCytoGateOptions {
  /** Optional 2D segmentation label map (`imageWidthPx * imageHeightPx`, pixel -> `cellId`, `0` = background) */
  labelMap?: Uint32Array;
}

function parseHexColorRgba(hex: string, opacity: number): [number, number, number, number] {
  const clean = hex.replace(/^#/, '');
  const r = Number.parseInt(clean.slice(0, 2), 16);
  const g = Number.parseInt(clean.slice(2, 4), 16);
  const b = Number.parseInt(clean.slice(4, 6), 16);
  const a = Math.round(Math.max(0, Math.min(1, opacity)) * 255);
  return [r, g, b, a];
}

/**
 * Applies an inbound `FlowCytoGateSelectionV2` to a previously pushed single-cell
 * `FlowCytoPushCellsV2` table, generating live viewport highlight masks (cell LUT +
 * optional pixel-space RGBA overlay) and spatial summary statistics in physical µm.
 */
export function applyFlowCytoGateSelectionV2(
  rawPushCells: FlowCytoPushCellsV2,
  rawGateSelection: FlowCytoGateSelectionV2,
  options?: ApplyFlowCytoGateOptions,
): FlowCytoSpatialOverlayResultV2 {
  const pushCells = FlowCytoPushCellsV2Schema.parse(rawPushCells);
  const gate = FlowCytoGateSelectionV2Schema.parse(rawGateSelection);

  if (pushCells.imageSha256 !== gate.imageSha256 || pushCells.imageId !== gate.imageId) {
    throw new OsiLiveError(
      'OSI_IMAGE_MISMATCH',
      `FlowCyto gate selection image (${gate.imageId}, ${gate.imageSha256}) does not match active Pixelogy image (${pushCells.imageId}, ${pushCells.imageSha256}).`,
    );
  }

  const indexByCellId = new Map<number, number>();
  for (let i = 0; i < pushCells.cellIds.length; i += 1) {
    indexByCellId.set(pushCells.cellIds[i]!, i);
  }

  const cellHighlightLut = new Uint8Array(pushCells.cellIds.length);
  const selectedCellIndices: number[] = [];
  const selectedCellIds: number[] = [];
  const unmatchedCellIds: number[] = [];
  const selectedIdSet = new Set<number>();

  for (const cellId of gate.selectedCellIds) {
    if (selectedIdSet.has(cellId)) continue;
    const idx = indexByCellId.get(cellId);
    if (idx === undefined) {
      unmatchedCellIds.push(cellId);
      continue;
    }
    selectedIdSet.add(cellId);
    cellHighlightLut[idx] = 1;
    selectedCellIndices.push(idx);
    selectedCellIds.push(cellId);
  }

  const rgbaColor = parseHexColorRgba(gate.colorHex, gate.opacity);
  const pxUm = pushCells.pixelSizeUm;
  const matchedCells = selectedCellIndices.length;
  const totalCells = pushCells.cellIds.length;

  let sumX = 0;
  let sumY = 0;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const coordsUm: Array<[number, number]> = [];
  const featureSums = new Float64Array(pushCells.featureNames.length);

  for (const idx of selectedCellIndices) {
    const [cxPx, cyPx] = pushCells.centroidsPx[idx]!;
    const xUm = cxPx * pxUm;
    const yUm = cyPx * pxUm;
    coordsUm.push([xUm, yUm]);
    sumX += xUm;
    sumY += yUm;
    if (xUm < minX) minX = xUm;
    if (yUm < minY) minY = yUm;
    if (xUm > maxX) maxX = xUm;
    if (yUm > maxY) maxY = yUm;

    const row = pushCells.matrix[idx]!;
    for (let f = 0; f < pushCells.featureNames.length; f += 1) {
      featureSums[f] = featureSums[f]! + row[f]!;
    }
  }

  const featureMeans: Record<string, number> = {};
  for (let f = 0; f < pushCells.featureNames.length; f += 1) {
    featureMeans[pushCells.featureNames[f]!] = matchedCells > 0 ? featureSums[f]! / matchedCells : 0;
  }

  const widthUm = pushCells.imageWidthPx * pxUm;
  const heightUm = pushCells.imageHeightPx * pxUm;
  const areaUm2 = widthUm * heightUm;
  const areaMm2 = areaUm2 / 1_000_000;
  const densityPerMm2 = areaMm2 > 0 ? matchedCells / areaMm2 : 0;

  let meanNearestNeighborUm: number | null = null;
  let clarkEvansR: number | null = null;
  if (matchedCells >= 2) {
    let nnSum = 0;
    for (let i = 0; i < matchedCells; i += 1) {
      const [xi, yi] = coordsUm[i]!;
      let bestDistSq = Infinity;
      for (let j = 0; j < matchedCells; j += 1) {
        if (i === j) continue;
        const [xj, yj] = coordsUm[j]!;
        const dx = xi - xj;
        const dy = yi - yj;
        const dSq = dx * dx + dy * dy;
        if (dSq < bestDistSq) bestDistSq = dSq;
      }
      nnSum += Math.sqrt(bestDistSq);
    }
    meanNearestNeighborUm = nnSum / matchedCells;
    const densityPerUm2 = matchedCells / areaUm2;
    if (densityPerUm2 > 0) {
      const expectedNnUm = 0.5 / Math.sqrt(densityPerUm2);
      clarkEvansR = expectedNnUm > 0 ? meanNearestNeighborUm / expectedNnUm : null;
    }
  }

  let viewportMaskBinary: Uint8Array | undefined;
  let viewportMaskRgba: Uint8Array | undefined;
  if (options?.labelMap) {
    const expectedPixels = pushCells.imageWidthPx * pushCells.imageHeightPx;
    if (options.labelMap.length !== expectedPixels) {
      throw new OsiLiveError(
        'OSI_IMAGE_MISMATCH',
        `labelMap length (${options.labelMap.length}) does not match imageWidthPx*imageHeightPx (${expectedPixels}).`,
      );
    }
    viewportMaskBinary = new Uint8Array(expectedPixels);
    viewportMaskRgba = new Uint8Array(expectedPixels * 4);
    const [r, g, b, a] = rgbaColor;
    for (let px = 0; px < expectedPixels; px += 1) {
      const label = options.labelMap[px]!;
      if (label !== 0 && selectedIdSet.has(label)) {
        viewportMaskBinary[px] = 1;
        const base = px * 4;
        viewportMaskRgba[base + 0] = r;
        viewportMaskRgba[base + 1] = g;
        viewportMaskRgba[base + 2] = b;
        viewportMaskRgba[base + 3] = a;
      }
    }
  }

  const selectedFraction = totalCells > 0 ? matchedCells / totalCells : 0;

  return {
    imageId: pushCells.imageId,
    imageSha256: pushCells.imageSha256,
    gateId: gate.gateId,
    gatePath: [...gate.gatePath],
    seq: gate.seq,
    interactionState: gate.interactionState,
    rgbaColor,
    cellHighlightLut,
    selectedCellIndices,
    selectedCellIds,
    ...(viewportMaskBinary ? { viewportMaskBinary } : {}),
    ...(viewportMaskRgba ? { viewportMaskRgba } : {}),
    spatialSummary: {
      gateId: gate.gateId,
      gatePath: [...gate.gatePath],
      totalCells,
      matchedCells,
      unmatchedCellIds,
      selectedFraction,
      selectedPercent: selectedFraction * 100,
      centroidMeanUm: matchedCells > 0 ? [sumX / matchedCells, sumY / matchedCells] : null,
      boundingBoxUm:
        matchedCells > 0
          ? { minX, minY, maxX, maxY, widthUm: maxX - minX, heightUm: maxY - minY }
          : null,
      densityPerMm2,
      meanNearestNeighborUm,
      clarkEvansR,
      featureMeans,
    },
  };
}

/**
 * Stateful latest-wins session for live `Pixelogy <-> FlowCyto` back-gating.
 * Coalesces rapid gate drags by monotonic `seq` while preserving active image integrity.
 */
export class FlowCytoBackGatingSessionV2 {
  private readonly pushCells: FlowCytoPushCellsV2;
  private lastSeq = -1;
  private latestOverlay: FlowCytoSpatialOverlayResultV2 | null = null;

  constructor(pushCells: FlowCytoPushCellsV2) {
    this.pushCells = FlowCytoPushCellsV2Schema.parse(pushCells);
  }

  applyGateSelection(
    gate: FlowCytoGateSelectionV2,
    options?: ApplyFlowCytoGateOptions,
  ): { applied: boolean; droppedStale: boolean; overlay: FlowCytoSpatialOverlayResultV2 | null } {
    const parsedGate = FlowCytoGateSelectionV2Schema.parse(gate);
    if (parsedGate.seq < this.lastSeq) {
      return { applied: false, droppedStale: true, overlay: this.latestOverlay };
    }
    const overlay = applyFlowCytoGateSelectionV2(this.pushCells, parsedGate, options);
    this.lastSeq = parsedGate.seq;
    this.latestOverlay = overlay;
    return { applied: true, droppedStale: false, overlay };
  }

  getLatestOverlay(): FlowCytoSpatialOverlayResultV2 | null {
    return this.latestOverlay;
  }
}

// ===========================================================================
// 6. Workflow 2 Handler: Pixelogy <-> pStash Cloning-to-Gel Verification Loop
// ===========================================================================

export interface ObservedCalibratedBandV2 {
  sizeBp: number;
  snr?: number;
  intensity?: number;
}

export interface ObservedCalibratedLaneV2 {
  laneIndex: number;
  bands: ObservedCalibratedBandV2[];
}

export interface VerifyGelAgainstPStashInput {
  expectedDigest: PStashExpectedDigestV2;
  observedLanes: ObservedCalibratedLaneV2[];
  rawGelSha256: string;
  calibrationR2: number;
  thumbnail: VerifiedThumbnailPayloadV2;
  verifiedAtIso?: string;
}

function findPartialDigestSum(
  observedBp: number,
  expectedFragmentsBp: number[],
  tolerancePct: number,
  expectedTotalSizeBp?: number,
): { constituents: number[]; expectedSumBp: number } | null {
  const n = expectedFragmentsBp.length;
  // Pairwise sums
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const sum = expectedFragmentsBp[i]! + expectedFragmentsBp[j]!;
      if ((Math.abs(observedBp - sum) / sum) * 100 <= tolerancePct) {
        return { constituents: [expectedFragmentsBp[i]!, expectedFragmentsBp[j]!], expectedSumBp: sum };
      }
    }
  }
  // 3-fragment sums
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      for (let k = j + 1; k < n; k += 1) {
        const sum = expectedFragmentsBp[i]! + expectedFragmentsBp[j]! + expectedFragmentsBp[k]!;
        if ((Math.abs(observedBp - sum) / sum) * 100 <= tolerancePct) {
          return {
            constituents: [expectedFragmentsBp[i]!, expectedFragmentsBp[j]!, expectedFragmentsBp[k]!],
            expectedSumBp: sum,
          };
        }
      }
    }
  }
  // Full linearized plasmid sum (only when >= 2 digest fragments expected)
  if (expectedTotalSizeBp && expectedTotalSizeBp > 0 && n >= 2) {
    if ((Math.abs(observedBp - expectedTotalSizeBp) / expectedTotalSizeBp) * 100 <= tolerancePct) {
      return { constituents: [...expectedFragmentsBp], expectedSumBp: expectedTotalSizeBp };
    }
  }
  return null;
}

/**
 * Matches calibrated Pixelogy gel lane bands against an inbound `PStashExpectedDigestV2`,
 * detecting exact matches, partial digests, uncut circular plasmid controls, NTC contamination,
 * residual bp errors, and verifying the thumbnail SHA-256 digest before returning
 * `PixelogyGelVerificationV2` to pStash.
 */
export function verifyGelAgainstPStashDigestV2(
  input: VerifyGelAgainstPStashInput,
): PixelogyGelVerificationV2 {
  const expectedDigest = PStashExpectedDigestV2Schema.parse(input.expectedDigest);
  const thumbnail = VerifiedThumbnailPayloadV2Schema.parse(input.thumbnail);

  const thumbBytes = base64ToBytes(thumbnail.dataBase64);
  const computedThumbSha = sha256Hex(thumbBytes);
  if (computedThumbSha !== thumbnail.sha256) {
    throw new OsiLiveError(
      'OSI_THUMBNAIL_DIGEST_MISMATCH',
      `Gel thumbnail SHA-256 mismatch: expected ${thumbnail.sha256}, computed ${computedThumbSha}.`,
    );
  }

  const observedByLane = new Map<number, ObservedCalibratedBandV2[]>(
    input.observedLanes.map((l) => [l.laneIndex, l.bands]),
  );

  const laneVerdicts: PixelogyGelLaneVerdictV2[] = [];

  for (const lane of expectedDigest.lanes) {
    const tolPct = lane.tolerancePct ?? expectedDigest.tolerancePct;
    const minSnr = expectedDigest.minPeakSnr;
    const rawBands = observedByLane.get(lane.laneIndex) ?? [];
    const significant = rawBands
      .filter((b) => Number.isFinite(b.sizeBp) && b.sizeBp > 0 && (b.snr === undefined || b.snr >= minSnr))
      .sort((a, b) => b.sizeBp - a.sizeBp);
    const observedFragmentsBp = significant.map((b) => b.sizeBp);

    if (lane.assayKind === 'ladder') {
      const ok = significant.length >= 2;
      laneVerdicts.push({
        laneIndex: lane.laneIndex,
        constructId: lane.constructId,
        constructName: lane.constructName,
        assayKind: lane.assayKind,
        verdict: ok ? 'PASS' : 'FAIL',
        reason: ok
          ? `Ladder lane calibrated with ${significant.length} reference bands.`
          : `Ladder lane requires >= 2 bands above SNR ${minSnr}; detected ${significant.length}.`,
        expectedFragmentsBp: [...lane.expectedFragmentsBp],
        observedFragmentsBp,
        matchedBands: [],
        partialDigestBands: [],
        missingFragmentsBp: [],
        unexpectedFragmentsBp: [],
        maxAbsResidualBp: 0,
        meanAbsResidualBp: 0,
        maxAbsErrorPct: 0,
        uncutControlDetected: false,
      });
      continue;
    }

    if (lane.assayKind === 'negative_control') {
      const clean = significant.length === 0;
      laneVerdicts.push({
        laneIndex: lane.laneIndex,
        constructId: lane.constructId,
        constructName: lane.constructName,
        assayKind: lane.assayKind,
        verdict: clean ? 'PASS' : 'FAIL',
        reason: clean
          ? 'Negative control (NTC) is clean with zero bands above SNR.'
          : `NTC contamination detected: ${significant.length} unexpected band(s) (${observedFragmentsBp.map((b) => Math.round(b)).join(', ')} bp).`,
        expectedFragmentsBp: [],
        observedFragmentsBp,
        matchedBands: [],
        partialDigestBands: [],
        missingFragmentsBp: [],
        unexpectedFragmentsBp: clean ? [] : observedFragmentsBp,
        maxAbsResidualBp: 0,
        meanAbsResidualBp: 0,
        maxAbsErrorPct: 0,
        uncutControlDetected: false,
      });
      continue;
    }

    if (lane.assayKind === 'uncut_control' || lane.isUncutControl) {
      const totalBp = lane.expectedTotalSizeBp;
      if (significant.length === 0) {
        laneVerdicts.push({
          laneIndex: lane.laneIndex,
          constructId: lane.constructId,
          constructName: lane.constructName,
          assayKind: lane.assayKind,
          verdict: 'FAIL',
          reason: `Uncut plasmid control "${lane.constructName}" missing: 0 bands detected above SNR ${minSnr}.`,
          expectedFragmentsBp: totalBp ? [totalBp] : [],
          observedFragmentsBp,
          matchedBands: [],
          partialDigestBands: [],
          missingFragmentsBp: totalBp ? [totalBp] : [],
          unexpectedFragmentsBp: [],
          maxAbsResidualBp: 0,
          meanAbsResidualBp: 0,
          maxAbsErrorPct: 0,
          uncutControlDetected: false,
        });
        continue;
      }
      // Circular supercoiled DNA migrates at ~0.55–0.85x apparent linear size; nicked/open circular at ~1.0–1.4x
      const inCircularRange =
        totalBp === undefined ||
        significant.some((b) => b.sizeBp >= totalBp * 0.45 && b.sizeBp <= totalBp * 1.5);
      laneVerdicts.push({
        laneIndex: lane.laneIndex,
        constructId: lane.constructId,
        constructName: lane.constructName,
        assayKind: lane.assayKind,
        verdict: inCircularRange ? 'PASS' : 'FAIL',
        reason: inCircularRange
          ? `Uncut circular plasmid control detected (${observedFragmentsBp.map((b) => `${Math.round(b)} bp`).join(', ')}; supercoiled mobility shift accounted for).`
          : `Uncut plasmid band(s) outside plausible circular mobility range for ${totalBp} bp construct.`,
        expectedFragmentsBp: totalBp ? [totalBp] : [],
        observedFragmentsBp,
        matchedBands: [],
        partialDigestBands: [],
        missingFragmentsBp: [],
        unexpectedFragmentsBp: inCircularRange ? [] : observedFragmentsBp,
        maxAbsResidualBp: 0,
        meanAbsResidualBp: 0,
        maxAbsErrorPct: 0,
        uncutControlDetected: inCircularRange,
      });
      continue;
    }

    // Restriction digest / colony PCR matching
    const expectedSorted = [...lane.expectedFragmentsBp].sort((a, b) => b - a);
    const candidatePairs: Array<{ expIdx: number; obsIdx: number; relErrPct: number }> = [];
    for (let e = 0; e < expectedSorted.length; e += 1) {
      for (let o = 0; o < significant.length; o += 1) {
        const expBp = expectedSorted[e]!;
        const obsBp = significant[o]!.sizeBp;
        const relErrPct = (Math.abs(obsBp - expBp) / expBp) * 100;
        if (relErrPct <= tolPct) {
          candidatePairs.push({ expIdx: e, obsIdx: o, relErrPct });
        }
      }
    }
    candidatePairs.sort((a, b) => a.relErrPct - b.relErrPct);

    const matchedExp = new Map<number, number>();
    const matchedObs = new Map<number, number>();
    for (const pair of candidatePairs) {
      if (!matchedExp.has(pair.expIdx) && !matchedObs.has(pair.obsIdx)) {
        matchedExp.set(pair.expIdx, pair.obsIdx);
        matchedObs.set(pair.obsIdx, pair.expIdx);
      }
    }

    const matchedBands: GelMatchedBandV2[] = [];
    const partialDigestBands: GelPartialDigestBandV2[] = [];
    const missingFragmentsBp: number[] = [];
    const unexpectedFragmentsBp: number[] = [];

    for (let e = 0; e < expectedSorted.length; e += 1) {
      const expBp = expectedSorted[e]!;
      const obsIdx = matchedExp.get(e);
      if (obsIdx === undefined) {
        missingFragmentsBp.push(expBp);
      } else {
        const obsBp = significant[obsIdx]!.sizeBp;
        const residualBp = obsBp - expBp;
        const errorPct = (residualBp / expBp) * 100;
        matchedBands.push({
          expectedBp: expBp,
          observedBp: obsBp,
          residualBp: Number(residualBp.toFixed(2)),
          errorPct: Number(errorPct.toFixed(2)),
        });
      }
    }

    let uncutControlDetected = false;
    for (let o = 0; o < significant.length; o += 1) {
      if (matchedObs.has(o)) continue;
      const obsBp = significant[o]!.sizeBp;
      const partial = findPartialDigestSum(obsBp, expectedSorted, tolPct, lane.expectedTotalSizeBp);
      if (partial) {
        const residualBp = obsBp - partial.expectedSumBp;
        const errorPct = (residualBp / partial.expectedSumBp) * 100;
        partialDigestBands.push({
          observedBp: obsBp,
          constituentFragmentsBp: partial.constituents,
          expectedSumBp: partial.expectedSumBp,
          residualBp: Number(residualBp.toFixed(2)),
          errorPct: Number(errorPct.toFixed(2)),
        });
        if (
          lane.expectedTotalSizeBp !== undefined &&
          Math.abs(partial.expectedSumBp - lane.expectedTotalSizeBp) <= lane.expectedTotalSizeBp * (tolPct / 100)
        ) {
          uncutControlDetected = true;
        }
      } else {
        unexpectedFragmentsBp.push(obsBp);
      }
    }

    const residualPool = [
      ...matchedBands.map((b) => Math.abs(b.residualBp)),
      ...partialDigestBands.map((b) => Math.abs(b.residualBp)),
    ];
    const errorPctPool = [
      ...matchedBands.map((b) => Math.abs(b.errorPct)),
      ...partialDigestBands.map((b) => Math.abs(b.errorPct)),
    ];
    const maxAbsResidualBp = residualPool.length > 0 ? Math.max(...residualPool) : 0;
    const meanAbsResidualBp =
      residualPool.length > 0
        ? Number((residualPool.reduce((a, b) => a + b, 0) / residualPool.length).toFixed(2))
        : 0;
    const maxAbsErrorPct = errorPctPool.length > 0 ? Math.max(...errorPctPool) : 0;

    // Determine per-lane verdict: PASS | PARTIAL_DIGEST | FAIL
    let verdict: GelLaneVerdict;
    let reason: string;

    if (
      expectedSorted.length > 0 &&
      missingFragmentsBp.length === 0 &&
      partialDigestBands.length === 0 &&
      unexpectedFragmentsBp.length === 0
    ) {
      verdict = 'PASS';
      reason = `All ${expectedSorted.length} expected fragment(s) matched within ±${tolPct}% (max residual ${maxAbsResidualBp.toFixed(1)} bp).`;
    } else if (partialDigestBands.length > 0 && unexpectedFragmentsBp.length === 0) {
      // Check that every missing expected fragment is explained as a constituent of a partial digest band
      const coveredByPartial = new Set<number>();
      for (const pb of partialDigestBands) {
        for (const c of pb.constituentFragmentsBp) {
          coveredByPartial.add(c);
        }
      }
      const allMissingExplained = missingFragmentsBp.every((m) => coveredByPartial.has(m));
      if (allMissingExplained) {
        verdict = 'PARTIAL_DIGEST';
        reason = `Incomplete digest detected: ${partialDigestBands
          .map((pb) => `${Math.round(pb.observedBp)} bp ≈ ${pb.constituentFragmentsBp.join('+')} bp`)
          .join('; ')}.`;
      } else {
        verdict = 'FAIL';
        reason = `Unexplained missing fragment(s) (${missingFragmentsBp.join(', ')} bp) alongside partial digest bands.`;
      }
    } else {
      verdict = 'FAIL';
      const parts: string[] = [];
      if (missingFragmentsBp.length > 0) {
        parts.push(`missing ${missingFragmentsBp.join(', ')} bp`);
      }
      if (unexpectedFragmentsBp.length > 0) {
        parts.push(`unexpected ${unexpectedFragmentsBp.map((b) => Math.round(b)).join(', ')} bp`);
      }
      if (expectedSorted.length === 0) {
        parts.push('no expected fragments specified');
      }
      reason = `Digest verification failed: ${parts.join('; ')}.`;
    }

    laneVerdicts.push({
      laneIndex: lane.laneIndex,
      constructId: lane.constructId,
      constructName: lane.constructName,
      assayKind: lane.assayKind,
      verdict,
      reason,
      expectedFragmentsBp: expectedSorted,
      observedFragmentsBp,
      matchedBands,
      partialDigestBands,
      missingFragmentsBp,
      unexpectedFragmentsBp,
      maxAbsResidualBp: Number(maxAbsResidualBp.toFixed(2)),
      meanAbsResidualBp,
      maxAbsErrorPct: Number(maxAbsErrorPct.toFixed(2)),
      uncutControlDetected,
    });
  }

  let overallVerdict: GelLaneVerdict = 'PASS';
  if (laneVerdicts.some((l) => l.verdict === 'FAIL')) {
    overallVerdict = 'FAIL';
  } else if (laneVerdicts.some((l) => l.verdict === 'PARTIAL_DIGEST')) {
    overallVerdict = 'PARTIAL_DIGEST';
  }

  return PixelogyGelVerificationV2Schema.parse({
    kind: 'pixelogy.gel_verification.v2',
    assayId: expectedDigest.assayId,
    rawGelSha256: input.rawGelSha256,
    calibrationR2: input.calibrationR2,
    overallVerdict,
    verifiedAtIso: input.verifiedAtIso ?? new Date().toISOString(),
    lanes: laneVerdicts,
    thumbnail,
  });
}

// ===========================================================================
// 7. Workflow 3 Handler: Pixelogy <-> FigSmith Live Recipe-Linked Figure Panels
// ===========================================================================

const OKABE_ITO_HEX_SET = new Set<string>([
  ...OKABE_ITO_PALETTE.map((c) => c.hex.toUpperCase()),
  '#FFFFFF',
]);

export function isOkabeItoCompliantLut(channels: FigSmithChannelLutV2[]): boolean {
  return channels.every((ch) => !ch.visible || OKABE_ITO_HEX_SET.has(ch.colorHex.toUpperCase()));
}

/**
 * Verifies that `verifiedReceiptJson` is valid JSON whose embedded `sourceSha256` and
 * `quantDagSha256` match the bound panel's hashes.
 */
export function verifyFigSmithReceiptIntegrity(params: {
  verifiedReceiptJson: string;
  expectedSourceSha256: string;
  expectedQuantDagSha256: string;
}): { parsedReceipt: Record<string, unknown>; receiptSha256: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(params.verifiedReceiptJson);
  } catch {
    throw new OsiLiveError(
      'OSI_RECEIPT_MISMATCH',
      'FigSmith verifiedReceiptJson is not valid JSON.',
    );
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new OsiLiveError(
      'OSI_RECEIPT_MISMATCH',
      'FigSmith verifiedReceiptJson must deserialize to a JSON object.',
    );
  }
  const obj = parsed as Record<string, unknown>;
  if (obj['sourceSha256'] !== params.expectedSourceSha256) {
    throw new OsiLiveError(
      'OSI_RECEIPT_MISMATCH',
      `Receipt sourceSha256 (${String(obj['sourceSha256'])}) does not match panel sourceSha256 (${params.expectedSourceSha256}).`,
    );
  }
  if (obj['quantDagSha256'] !== params.expectedQuantDagSha256) {
    throw new OsiLiveError(
      'OSI_RECEIPT_MISMATCH',
      `Receipt quantDagSha256 (${String(obj['quantDagSha256'])}) does not match panel quantDagSha256 (${params.expectedQuantDagSha256}).`,
    );
  }
  return {
    parsedReceipt: obj,
    receiptSha256: sha256Hex(canonicalJson(obj)),
  };
}

export function createFigSmithLinkedPanelV2(input: {
  figureId: string;
  panelId: string;
  panelLabel: string;
  studyPath: string;
  sourceSha256: string;
  quantDagSha256: string;
  recipeSha256: string;
  displayLutSpec: Omit<FigSmithDisplayLutSpecV2, 'okabeItoCompliant'> & {
    okabeItoCompliant?: boolean;
  };
  scaleBarSpec: FigSmithScaleBarSpecV2;
  verifiedReceiptJson: string;
  revision?: number;
  boundAtIso?: string;
}): FigSmithLinkedPanelV2 {
  verifyFigSmithReceiptIntegrity({
    verifiedReceiptJson: input.verifiedReceiptJson,
    expectedSourceSha256: input.sourceSha256,
    expectedQuantDagSha256: input.quantDagSha256,
  });

  const okabeItoCompliant =
    input.displayLutSpec.okabeItoCompliant ?? isOkabeItoCompliantLut(input.displayLutSpec.channels);

  return FigSmithLinkedPanelV2Schema.parse({
    kind: 'figsmith.linked_panel.v2',
    figureId: input.figureId,
    panelId: input.panelId,
    panelLabel: input.panelLabel,
    studyPath: input.studyPath,
    sourceSha256: input.sourceSha256,
    quantDagSha256: input.quantDagSha256,
    recipeSha256: input.recipeSha256,
    displayLutSpec: {
      ...input.displayLutSpec,
      okabeItoCompliant,
    },
    scaleBarSpec: input.scaleBarSpec,
    verifiedReceiptJson: input.verifiedReceiptJson,
    revision: input.revision ?? 1,
    boundAtIso: input.boundAtIso ?? new Date().toISOString(),
  });
}

/**
 * Stateful registry managing live recipe-linked FigSmith panels and enforcing the
 * Display != Quantification invariant (`quantDagSha256` must remain invariant on
 * `lut_updated` and `okabe_ito_palette_updated` refresh events).
 */
export class FigSmithPanelLinkRegistry {
  private readonly panels = new Map<string, FigSmithLinkedPanelV2>();

  private keyOf(figureId: string, panelId: string): string {
    return `${figureId}::${panelId}`;
  }

  bindPanel(panel: FigSmithLinkedPanelV2): FigSmithLinkedPanelV2 {
    const parsed = FigSmithLinkedPanelV2Schema.parse(panel);
    verifyFigSmithReceiptIntegrity({
      verifiedReceiptJson: parsed.verifiedReceiptJson,
      expectedSourceSha256: parsed.sourceSha256,
      expectedQuantDagSha256: parsed.quantDagSha256,
    });
    this.panels.set(this.keyOf(parsed.figureId, parsed.panelId), parsed);
    return parsed;
  }

  getPanel(figureId: string, panelId: string): FigSmithLinkedPanelV2 | undefined {
    return this.panels.get(this.keyOf(figureId, panelId));
  }

  emitRefreshEvent(params: {
    figureId: string;
    panelId: string;
    trigger: FigSmithRefreshTriggerV2;
    updatedRecipeSha256: string;
    quantDagSha256?: string;
    displayLutSpec?: Omit<FigSmithDisplayLutSpecV2, 'okabeItoCompliant'> & {
      okabeItoCompliant?: boolean;
    };
    scaleBarSpec?: FigSmithScaleBarSpecV2;
    replicateCount?: number;
    verifiedReceiptJson: string;
    updatedAtIso?: string;
  }): { event: FigSmithPanelRefreshEventV2; updatedPanel: FigSmithLinkedPanelV2 } {
    const existing = this.panels.get(this.keyOf(params.figureId, params.panelId));
    if (!existing) {
      throw new OsiLiveError(
        'OSI_INVALID_ENVELOPE',
        `Cannot refresh unbound FigSmith panel "${params.figureId}::${params.panelId}".`,
      );
    }

    const nextQuantDagSha = params.quantDagSha256 ?? existing.quantDagSha256;
    const quantDagUnchanged = nextQuantDagSha === existing.quantDagSha256;
    const isDisplayOnlyTrigger =
      params.trigger === 'lut_updated' || params.trigger === 'okabe_ito_palette_updated';

    if (isDisplayOnlyTrigger && !quantDagUnchanged) {
      throw new OsiLiveError(
        'OSI_RECEIPT_MISMATCH',
        `Display != Quantification violation: "${params.trigger}" must not alter quantDagSha256.`,
      );
    }

    verifyFigSmithReceiptIntegrity({
      verifiedReceiptJson: params.verifiedReceiptJson,
      expectedSourceSha256: existing.sourceSha256,
      expectedQuantDagSha256: nextQuantDagSha,
    });

    const nextLut = params.displayLutSpec
      ? FigSmithDisplayLutSpecV2Schema.parse({
          ...params.displayLutSpec,
          okabeItoCompliant:
            params.displayLutSpec.okabeItoCompliant ??
            isOkabeItoCompliantLut(params.displayLutSpec.channels),
        })
      : undefined;

    const nextRevision = existing.revision + 1;
    const updatedAtIso = params.updatedAtIso ?? new Date().toISOString();

    const event = FigSmithPanelRefreshEventV2Schema.parse({
      kind: 'figsmith.panel_refresh.v2',
      figureId: existing.figureId,
      panelId: existing.panelId,
      revision: nextRevision,
      trigger: params.trigger,
      previousRecipeSha256: existing.recipeSha256,
      updatedRecipeSha256: params.updatedRecipeSha256,
      quantDagSha256: nextQuantDagSha,
      quantDagUnchanged,
      ...(nextLut ? { displayLutSpec: nextLut } : {}),
      ...(params.scaleBarSpec ? { scaleBarSpec: params.scaleBarSpec } : {}),
      ...(params.replicateCount !== undefined ? { replicateCount: params.replicateCount } : {}),
      verifiedReceiptJson: params.verifiedReceiptJson,
      updatedAtIso,
    });

    const updatedPanel: FigSmithLinkedPanelV2 = {
      ...existing,
      recipeSha256: event.updatedRecipeSha256,
      quantDagSha256: event.quantDagSha256,
      displayLutSpec: nextLut ?? existing.displayLutSpec,
      scaleBarSpec: params.scaleBarSpec ?? existing.scaleBarSpec,
      verifiedReceiptJson: event.verifiedReceiptJson,
      revision: nextRevision,
    };
    this.panels.set(this.keyOf(existing.figureId, existing.panelId), updatedPanel);

    return { event, updatedPanel };
  }
}

// ===========================================================================
// 8. Workflow 4 Handler: Pixelogy <-> SigCurve SuperPlots & Dose-Response EC50
// ===========================================================================

function meanOf(xs: number[]): number {
  let sum = 0;
  for (let i = 0; i < xs.length; i += 1) sum += xs[i]!;
  return sum / xs.length;
}

function medianOf(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function sampleSdOf(xs: number[]): number {
  if (xs.length < 2) return 0;
  const mu = meanOf(xs);
  let ss = 0;
  for (let i = 0; i < xs.length; i += 1) {
    const d = xs[i]! - mu;
    ss += d * d;
  }
  return Math.sqrt(ss / (xs.length - 1));
}

// Lanczos log-gamma + Lentz continued-fraction regularized incomplete beta for exact Student-t p-values
function logGamma(z: number): number {
  const coeffs = [
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm1 = z - 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < coeffs.length; i += 1) {
    x += coeffs[i]! / (zm1 + i + 1);
  }
  const t = zm1 + coeffs.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a: number, b: number, x: number): number {
  const maxIter = 200;
  const eps = 3e-12;
  const fpmin = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpmin) d = fpmin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpmin) d = fpmin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpmin) c = fpmin;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpmin) d = fpmin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpmin) c = fpmin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

function regularizedIncompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x),
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

function twoSidedStudentTPValue(tAbs: number, df: number): number {
  if (!Number.isFinite(tAbs) || df <= 0) return 1;
  if (tAbs === 0) return 1;
  const x = df / (df + tAbs * tAbs);
  const p = regularizedIncompleteBeta(df / 2, 0.5, x);
  return Math.max(0, Math.min(1, p));
}

export interface BuildSigCurveSuperPlotSyncV2Input {
  studyId: string;
  studyTitle: string;
  metricName: string;
  metricUnits?: string;
  sourceSha256: string;
  referenceCondition?: string;
  fixedEffectCondition?: string;
  observations: SuperPlotObservationV2[];
  /** Optional externally fitted LME result from SigCurve (validated strictly) */
  nestedLme?: NestedLmeResultV2;
  multipleTestingMethod?: 'BH' | 'Bonferroni' | 'Holm' | 'none';
}

/**
 * Builds a `SigCurveSuperPlotSyncV2` message enforcing biological-replicate-first
 * hierarchy (rejecting pseudoreplication whenever any condition has < 2 distinct
 * biological replicates) and computing nested replicate summaries + LME / replicate-level p-value.
 */
export function buildSigCurveSuperPlotSyncV2(
  input: BuildSigCurveSuperPlotSyncV2Input,
): SigCurveSuperPlotSyncV2 {
  const obsList = z.array(SuperPlotObservationV2Schema).min(2).parse(input.observations);

  const byCondRep = new Map<string, Map<string, number[]>>();
  const condOrder: string[] = [];
  const allReplicates = new Set<string>();

  for (const obs of obsList) {
    let repMap = byCondRep.get(obs.condition);
    if (!repMap) {
      repMap = new Map<string, number[]>();
      byCondRep.set(obs.condition, repMap);
      condOrder.push(obs.condition);
    }
    let vals = repMap.get(obs.biologicalReplicateId);
    if (!vals) {
      vals = [];
      repMap.set(obs.biologicalReplicateId, vals);
    }
    vals.push(obs.value);
    allReplicates.add(obs.biologicalReplicateId);
  }

  for (const cond of condOrder) {
    const repMap = byCondRep.get(cond)!;
    if (repMap.size < 2) {
      throw new OsiLiveError(
        'OSI_PSEUDOREPLICATION_BLOCKED',
        `Condition "${cond}" has only ${repMap.size} biological replicate(s); at least 2 independent biological replicates are required for SuperPlot / nested LME inference.`,
        { condition: cond, replicateCount: repMap.size },
      );
    }
  }

  const replicateSummaries: SuperPlotReplicateSummaryV2[] = [];
  for (const cond of condOrder) {
    const repMap = byCondRep.get(cond)!;
    for (const [repId, vals] of repMap.entries()) {
      replicateSummaries.push({
        condition: cond,
        biologicalReplicateId: repId,
        nObjects: vals.length,
        mean: meanOf(vals),
        median: medianOf(vals),
        sd: sampleSdOf(vals),
      });
    }
  }

  let nestedLme: NestedLmeResultV2;
  if (input.nestedLme) {
    nestedLme = NestedLmeResultV2Schema.parse(input.nestedLme);
  } else {
    const refCond = input.referenceCondition ?? condOrder[0]!;
    const treatCond =
      input.fixedEffectCondition ??
      condOrder.find((c) => c !== refCond) ??
      condOrder[0]!;
    const refMap = byCondRep.get(refCond);
    const treatMap = byCondRep.get(treatCond);
    if (!refMap || !treatMap || refCond === treatCond) {
      throw new OsiLiveError(
        'OSI_INVALID_ENVELOPE',
        'Computing nested LME contrast requires at least 2 distinct conditions.',
      );
    }

    // Check if paired (exact shared biological replicates across both conditions -> random-intercept matched contrast)
    const sharedReps = [...refMap.keys()].filter((r) => treatMap.has(r));
    let estimate: number;
    let stdError: number;
    let df: number;
    let tStatistic: number;
    let pValue: number;

    if (sharedReps.length >= 2 && sharedReps.length === refMap.size && sharedReps.length === treatMap.size) {
      const diffs = sharedReps.map((r) => meanOf(treatMap.get(r)!) - meanOf(refMap.get(r)!));
      estimate = meanOf(diffs);
      const sdDiff = sampleSdOf(diffs);
      stdError = Math.max(sdDiff / Math.sqrt(diffs.length), 1e-12);
      df = diffs.length - 1;
      tStatistic = estimate / stdError;
      pValue = twoSidedStudentTPValue(Math.abs(tStatistic), df);
    } else {
      const refMeans = [...refMap.values()].map(meanOf);
      const treatMeans = [...treatMap.values()].map(meanOf);
      estimate = meanOf(treatMeans) - meanOf(refMeans);
      const varRef = sampleSdOf(refMeans) ** 2;
      const varTreat = sampleSdOf(treatMeans) ** 2;
      const seSq = varRef / refMeans.length + varTreat / treatMeans.length;
      stdError = Math.max(Math.sqrt(seSq), 1e-12);
      const num = seSq * seSq;
      const den =
        (varRef / refMeans.length) ** 2 / Math.max(1, refMeans.length - 1) +
        (varTreat / treatMeans.length) ** 2 / Math.max(1, treatMeans.length - 1);
      df = den > 0 ? num / den : Math.max(1, refMeans.length + treatMeans.length - 2);
      tStatistic = estimate / stdError;
      pValue = twoSidedStudentTPValue(Math.abs(tStatistic), df);
    }

    // Compute intra-class correlation (ICC) across replicate clusters within conditions
    let ssWithin = 0;
    let dfWithin = 0;
    let ssBetween = 0;
    let dfBetween = 0;
    let totalClusters = 0;
    let totalN = 0;
    for (const cond of [refCond, treatCond]) {
      const repMap = byCondRep.get(cond)!;
      const condVals = [...repMap.values()].flat();
      const condMean = meanOf(condVals);
      totalN += condVals.length;
      totalClusters += repMap.size;
      dfBetween += repMap.size - 1;
      for (const vals of repMap.values()) {
        const repMean = meanOf(vals);
        ssBetween += vals.length * (repMean - condMean) ** 2;
        for (const v of vals) {
          ssWithin += (v - repMean) ** 2;
        }
        dfWithin += vals.length - 1;
      }
    }
    let icc: number | undefined;
    if (dfWithin > 0 && dfBetween > 0) {
      const msWithin = ssWithin / dfWithin;
      const msBetween = ssBetween / dfBetween;
      const kAvg = totalN / totalClusters;
      const varBetween = Math.max(0, (msBetween - msWithin) / kAvg);
      const denom = varBetween + msWithin;
      icc = denom > 0 ? Math.max(0, Math.min(1, varBetween / denom)) : 0;
    }

    nestedLme = NestedLmeResultV2Schema.parse({
      modelFormula: `${input.metricName} ~ condition + (1 | biologicalReplicateId)`,
      fixedEffectCondition: treatCond,
      referenceCondition: refCond,
      randomEffectGroup: 'biologicalReplicateId',
      estimate: Number(estimate.toFixed(6)),
      stdError: Number(stdError.toFixed(6)),
      df: Number(df.toFixed(4)),
      tStatistic: Number(tStatistic.toFixed(6)),
      pValue: Number(pValue.toPrecision(6)),
      multipleTestingMethod: input.multipleTestingMethod ?? 'BH',
      nBiologicalReplicates: allReplicates.size,
      nTotalObjects: obsList.length,
      ...(icc !== undefined ? { icc: Number(icc.toFixed(4)) } : {}),
    });
  }

  return SigCurveSuperPlotSyncV2Schema.parse({
    kind: 'sigcurve.superplot_sync.v2',
    studyId: input.studyId,
    studyTitle: input.studyTitle,
    metricName: input.metricName,
    ...(input.metricUnits ? { metricUnits: input.metricUnits } : {}),
    sourceSha256: input.sourceSha256,
    observations: obsList,
    replicateSummaries,
    nestedLme,
  });
}

export interface DoseResponseSummaryV2 {
  distinctConcentrations: number;
  qcPassedPoints: number;
  cytotoxicityFlagged: boolean;
  minViabilityPct: number;
  maxPhenotypicDistance: number;
  byConcentration: Array<{
    concentration: number;
    nReplicates: number;
    meanPhenotypicDistance: number;
    meanViabilityPct: number;
  }>;
}

/**
 * Validates and summarizes a Cell Painting concentration vs phenotypic distance + viability
 * dataset for 4PL EC50 fitting in SigCurve, requiring >= 4 distinct QC-passed concentrations
 * and automatically flagging cytotoxicity when viability drops below `viabilityCutoffPct`.
 */
export function buildSigCurveDoseResponseSyncV2(input: {
  studyId: string;
  compoundId: string;
  compoundName: string;
  concentrationUnit: SigCurveDoseResponseSyncV2['concentrationUnit'];
  distanceMetric: SigCurveDoseResponseSyncV2['distanceMetric'];
  controlLabel?: string;
  sourceSha256: string;
  points: DoseResponsePointV2[];
  fourPlFit?: FourPlEc50FitV2;
  viabilityCutoffPct?: number;
}): { payload: SigCurveDoseResponseSyncV2; summary: DoseResponseSummaryV2 } {
  const payload = SigCurveDoseResponseSyncV2Schema.parse({
    kind: 'sigcurve.dose_response_sync.v2',
    studyId: input.studyId,
    compoundId: input.compoundId,
    compoundName: input.compoundName,
    concentrationUnit: input.concentrationUnit,
    distanceMetric: input.distanceMetric,
    controlLabel: input.controlLabel ?? 'DMSO',
    sourceSha256: input.sourceSha256,
    points: input.points,
    ...(input.fourPlFit ? { fourPlFit: input.fourPlFit } : {}),
  });

  const qcPoints = payload.points.filter((p) => p.qcPass);
  const grouped = new Map<number, DoseResponsePointV2[]>();
  for (const pt of qcPoints) {
    let arr = grouped.get(pt.concentration);
    if (!arr) {
      arr = [];
      grouped.set(pt.concentration, arr);
    }
    arr.push(pt);
  }

  if (grouped.size < 4) {
    throw new OsiLiveError(
      'OSI_INVALID_ENVELOPE',
      `4PL EC50 dose-response sync requires at least 4 distinct QC-passed concentrations; found ${grouped.size}.`,
    );
  }

  const cutoff = input.viabilityCutoffPct ?? 50;
  const sortedConcs = [...grouped.keys()].sort((a, b) => a - b);
  const byConcentration = sortedConcs.map((conc) => {
    const pts = grouped.get(conc)!;
    return {
      concentration: conc,
      nReplicates: new Set(pts.map((p) => p.biologicalReplicateId)).size,
      meanPhenotypicDistance: meanOf(pts.map((p) => p.phenotypicDistance)),
      meanViabilityPct: meanOf(pts.map((p) => p.viabilityPct)),
    };
  });

  const minViabilityPct = Math.min(...qcPoints.map((p) => p.viabilityPct));
  const maxPhenotypicDistance = Math.max(...qcPoints.map((p) => p.phenotypicDistance));
  const cytotoxicityFlagged =
    payload.fourPlFit?.cytotoxicityFlagged ??
    byConcentration.some((row) => row.meanViabilityPct < cutoff);

  return {
    payload,
    summary: {
      distinctConcentrations: grouped.size,
      qcPassedPoints: qcPoints.length,
      cytotoxicityFlagged,
      minViabilityPct,
      maxPhenotypicDistance,
      byConcentration,
    },
  };
}

// ===========================================================================
// 9. Workflow 5 Handler: Pixelogy <-> OpenScienceInfra-iOS (Apple Pencil & QR Pairing)
// ===========================================================================

const IOS_QR_URI_PREFIX = 'pixelogy-osi://pair?v=2&payload=';

export function createIosQrPairingChallengeV2(input?: {
  sessionId?: string;
  wsUrl?: string;
  ttlMs?: number;
  nowMs?: number;
  allowedTools?: IosPencilToolV2[];
}): { challenge: IosQrPairingChallengeV2; qrUri: string; hmacSecret: string } {
  const nowMs = input?.nowMs ?? Date.now();
  const ttlMs = input?.ttlMs ?? 2 * 60 * 1000;
  const wsUrl = input?.wsUrl ?? `ws://127.0.0.1:${OSI_LIVE_V2_PORTS['openscienceinfra-ios']}/osi-live-v2`;
  assertLoopbackOsiUrl(wsUrl, { allowedProtocols: ['ws:', 'wss:'], requirePort: true });

  const sessionId = input?.sessionId ?? `ios_${generateOsiNonce(16)}`;
  const pairingCode = generateOsiNonce(18);
  const hmacSecretB64Url = generateOsiNonce(32);

  const challenge = IosQrPairingChallengeV2Schema.parse({
    kind: 'ios.qr_pairing_challenge.v2',
    protocol: OSI_LIVE_V2_PROTOCOL,
    sessionId,
    wsUrl,
    pairingCode,
    hmacSecretB64Url,
    issuedAtIso: new Date(nowMs).toISOString(),
    expiresAtIso: new Date(nowMs + ttlMs).toISOString(),
    allowedTools: input?.allowedTools ?? [...IOS_PENCIL_TOOLS_V2],
  });

  const qrUri = encodeIosPairingQrUri(challenge);
  return { challenge, qrUri, hmacSecret: hmacSecretB64Url };
}

export function encodeIosPairingQrUri(challenge: IosQrPairingChallengeV2): string {
  const parsed = IosQrPairingChallengeV2Schema.parse(challenge);
  assertLoopbackOsiUrl(parsed.wsUrl, { allowedProtocols: ['ws:', 'wss:'], requirePort: true });
  const encoded = bytesToBase64Url(textEncoder.encode(canonicalJson(parsed)));
  return `${IOS_QR_URI_PREFIX}${encoded}`;
}

export function decodeIosPairingQrUri(qrUri: string): IosQrPairingChallengeV2 {
  if (!qrUri.startsWith(IOS_QR_URI_PREFIX)) {
    throw new OsiLiveError(
      'OSI_PAIRING_MISMATCH',
      'Invalid iOS QR pairing URI prefix; expected "pixelogy-osi://pair?v=2&payload=".',
    );
  }
  const encoded = qrUri.slice(IOS_QR_URI_PREFIX.length);
  const rawJson = new TextDecoder('utf-8', { fatal: true }).decode(base64UrlToBytes(encoded));
  const parsed = IosQrPairingChallengeV2Schema.parse(JSON.parse(rawJson));
  assertLoopbackOsiUrl(parsed.wsUrl, { allowedProtocols: ['ws:', 'wss:'], requirePort: true });
  return parsed;
}

export interface VerifiedIosPairingSessionV2 {
  sessionId: string;
  wsUrl: string;
  hmacSecret: string;
  deviceName: string;
  iosAppVersion: string;
  pencilGeneration: IosQrPairingAckV2['pencilGeneration'];
  allowedTools: IosPencilToolV2[];
  pairedAtIso: string;
}

export function verifyIosQrPairingAckV2(
  rawChallenge: IosQrPairingChallengeV2,
  rawAck: IosQrPairingAckV2,
  nowMs = Date.now(),
): VerifiedIosPairingSessionV2 {
  const challenge = IosQrPairingChallengeV2Schema.parse(rawChallenge);
  const ack = IosQrPairingAckV2Schema.parse(rawAck);

  if (ack.sessionId !== challenge.sessionId) {
    throw new OsiLiveError(
      'OSI_PAIRING_MISMATCH',
      `Pairing ACK sessionId "${ack.sessionId}" does not match challenge "${challenge.sessionId}".`,
    );
  }

  const expiresMs = Date.parse(challenge.expiresAtIso);
  if (nowMs > expiresMs) {
    throw new OsiLiveError(
      'OSI_PAIRING_EXPIRED',
      `QR pairing challenge "${challenge.sessionId}" expired at ${challenge.expiresAtIso}.`,
    );
  }

  const expectedCodeHash = sha256Bytes(challenge.pairingCode);
  const providedCodeHash = hexToBytes(ack.pairingCodeSha256);
  if (!providedCodeHash || !constantTimeEqualBytes(expectedCodeHash, providedCodeHash)) {
    throw new OsiLiveError(
      'OSI_PAIRING_MISMATCH',
      'Pairing ACK pairingCodeSha256 does not match the QR pairing challenge.',
    );
  }

  return {
    sessionId: challenge.sessionId,
    wsUrl: challenge.wsUrl,
    hmacSecret: challenge.hmacSecretB64Url,
    deviceName: ack.deviceName,
    iosAppVersion: ack.iosAppVersion,
    pencilGeneration: ack.pencilGeneration,
    allowedTools: [...challenge.allowedTools],
    pairedAtIso: ack.acceptedAtIso,
  };
}

export interface DecodedIosPencilPointPxV2 {
  xPx: number;
  yPx: number;
  pressure: number;
  altitudeRad: number;
  tiltDeg: number;
  azimuthRad: number;
  timestampMs: number;
}

export interface DecodedIosPencilStrokeV2 {
  sessionId: string;
  imageId: string;
  imageSha256: string;
  strokeId: string;
  seq: number;
  phase: IosPencilStrokeV2['phase'];
  tool: IosPencilToolV2;
  labelClassId?: number;
  pointsPx: DecodedIosPencilPointPxV2[];
  boundingBoxPx: { minX: number; minY: number; maxX: number; maxY: number; width: number; height: number };
  pathLengthPx: number;
  polygonAreaPx2: number | null;
  meanPressure: number;
  maxPressure: number;
  meanAltitudeRad: number;
  meanTiltDeg: number;
}

/**
 * Decodes an inbound `IosPencilStrokeV2` from normalized `[0, 1]` canvas coordinates into
 * physical pixel coordinates, computing bounding box (e.g. `sam2_box`), path length
 * (`neurite_trace`/`split_knife`), closed polygon area (`merge_lasso`/`roi_polygon`),
 * and Apple Pencil pressure / tilt kinematics.
 */
export function decodeIosPencilStrokeV2(
  rawStroke: IosPencilStrokeV2,
  canvasWidthPx: number,
  canvasHeightPx: number,
): DecodedIosPencilStrokeV2 {
  if (!Number.isFinite(canvasWidthPx) || canvasWidthPx <= 0 || !Number.isFinite(canvasHeightPx) || canvasHeightPx <= 0) {
    throw new OsiLiveError(
      'OSI_INVALID_ENVELOPE',
      `Canvas dimensions must be finite positive numbers; received ${canvasWidthPx}x${canvasHeightPx}.`,
    );
  }
  const stroke = IosPencilStrokeV2Schema.parse(rawStroke);

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let pressureSum = 0;
  let maxPressure = 0;
  let altitudeSum = 0;
  let pathLengthPx = 0;

  const pointsPx: DecodedIosPencilPointPxV2[] = stroke.points.map((pt, idx) => {
    const xPx = pt.xNorm * canvasWidthPx;
    const yPx = pt.yNorm * canvasHeightPx;
    const tiltDeg = ((Math.PI / 2 - pt.altitudeRad) * 180) / Math.PI;
    if (xPx < minX) minX = xPx;
    if (yPx < minY) minY = yPx;
    if (xPx > maxX) maxX = xPx;
    if (yPx > maxY) maxY = yPx;
    pressureSum += pt.pressure;
    if (pt.pressure > maxPressure) maxPressure = pt.pressure;
    altitudeSum += pt.altitudeRad;
    if (idx > 0) {
      const prev = stroke.points[idx - 1]!;
      const dx = xPx - prev.xNorm * canvasWidthPx;
      const dy = yPx - prev.yNorm * canvasHeightPx;
      pathLengthPx += Math.hypot(dx, dy);
    }
    return {
      xPx,
      yPx,
      pressure: pt.pressure,
      altitudeRad: pt.altitudeRad,
      tiltDeg: Math.max(0, Number(tiltDeg.toFixed(2))),
      azimuthRad: pt.azimuthRad,
      timestampMs: pt.timestampMs,
    };
  });

  // Shoelace polygon area for closed-contour tools (`merge_lasso`, `roi_polygon`)
  let polygonAreaPx2: number | null = null;
  if ((stroke.tool === 'merge_lasso' || stroke.tool === 'roi_polygon') && pointsPx.length >= 3) {
    let acc = 0;
    for (let i = 0; i < pointsPx.length; i += 1) {
      const curr = pointsPx[i]!;
      const next = pointsPx[(i + 1) % pointsPx.length]!;
      acc += curr.xPx * next.yPx - next.xPx * curr.yPx;
    }
    polygonAreaPx2 = Math.abs(acc) / 2;
  }

  const meanAltitudeRad = altitudeSum / pointsPx.length;
  const meanTiltDeg = Math.max(0, ((Math.PI / 2 - meanAltitudeRad) * 180) / Math.PI);

  return {
    sessionId: stroke.sessionId,
    imageId: stroke.imageId,
    imageSha256: stroke.imageSha256,
    strokeId: stroke.strokeId,
    seq: stroke.seq,
    phase: stroke.phase,
    tool: stroke.tool,
    ...(stroke.labelClassId !== undefined ? { labelClassId: stroke.labelClassId } : {}),
    pointsPx,
    boundingBoxPx: {
      minX,
      minY,
      maxX,
      maxY,
      width: maxX - minX,
      height: maxY - minY,
    },
    pathLengthPx: Number(pathLengthPx.toFixed(3)),
    polygonAreaPx2: polygonAreaPx2 !== null ? Number(polygonAreaPx2.toFixed(3)) : null,
    meanPressure: Number((pressureSum / pointsPx.length).toFixed(4)),
    maxPressure: Number(maxPressure.toFixed(4)),
    meanAltitudeRad: Number(meanAltitudeRad.toFixed(4)),
    meanTiltDeg: Number(meanTiltDeg.toFixed(2)),
  };
}

/**
 * Stateful Apple Pencil companion stream controller enforcing active paired session ID,
 * allowed tool whitelist, active image SHA-256, and monotonic sequence ordering.
 */
export class IosPencilStreamSessionV2 {
  private readonly pairing: VerifiedIosPairingSessionV2;
  private readonly imageId: string;
  private readonly imageSha256: string;
  private readonly canvasWidthPx: number;
  private readonly canvasHeightPx: number;
  private lastSeq = -1;

  constructor(params: {
    pairing: VerifiedIosPairingSessionV2;
    imageId: string;
    imageSha256: string;
    canvasWidthPx: number;
    canvasHeightPx: number;
  }) {
    this.pairing = params.pairing;
    this.imageId = params.imageId;
    this.imageSha256 = params.imageSha256;
    this.canvasWidthPx = params.canvasWidthPx;
    this.canvasHeightPx = params.canvasHeightPx;
  }

  ingestStroke(rawStroke: IosPencilStrokeV2): {
    accepted: boolean;
    droppedStale: boolean;
    decoded: DecodedIosPencilStrokeV2 | null;
  } {
    const stroke = IosPencilStrokeV2Schema.parse(rawStroke);
    if (stroke.sessionId !== this.pairing.sessionId) {
      throw new OsiLiveError(
        'OSI_PAIRING_MISMATCH',
        `Stroke sessionId "${stroke.sessionId}" does not match paired session "${this.pairing.sessionId}".`,
      );
    }
    if (!this.pairing.allowedTools.includes(stroke.tool)) {
      throw new OsiLiveError(
        'OSI_INVALID_ENVELOPE',
        `Tool "${stroke.tool}" is not enabled in pairing session "${this.pairing.sessionId}".`,
      );
    }
    if (stroke.imageId !== this.imageId || stroke.imageSha256 !== this.imageSha256) {
      throw new OsiLiveError(
        'OSI_IMAGE_MISMATCH',
        `Stroke image (${stroke.imageId}, ${stroke.imageSha256}) does not match active canvas (${this.imageId}, ${this.imageSha256}).`,
      );
    }
    if (stroke.seq <= this.lastSeq) {
      return { accepted: false, droppedStale: true, decoded: null };
    }
    const decoded = decodeIosPencilStrokeV2(stroke, this.canvasWidthPx, this.canvasHeightPx);
    this.lastSeq = stroke.seq;
    return { accepted: true, droppedStale: false, decoded };
  }

  getLastSeq(): number {
    return this.lastSeq;
  }
}
