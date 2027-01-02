/**
 * TypeScript Loopback HTTP + RFC 6455 WebSocket Transport Client & Lightweight
 * Test-Server Adapter for `osi-live-v2`.
 *
 * Security invariants enforced at transport layer:
 * - Loopback-only (`127.0.0.1`, `[::1]`, `localhost`) for every bind and connect
 * - Hard Air-Gapped mode refusal (`OSI_AIRGAPPED_REFUSED` / HTTP 403) when
 *   `privacyTier === 'airgapped_local_only'` or `airGapped === true`
 * - Constant-time HMAC-SHA256 over RFC 8785 canonical JSON envelopes + optional
 *   `X-OSI-*` HTTP header authentication (100% parity with Pixelogy `:47851`,
 *   pStash `:47821`, FlowCyto `:47831`, SigCurve `:47841`, FigSmith `:47861`,
 *   and OpenScienceInfra-iOS `:47881`)
 * - Bounded replay-nonce guard recorded strictly post-authentication
 * - Strict 6-app peer allowlist rejecting `omnispatial`, `scperturb-cmap`, and unknown peers
 *
 * Zero external runtime dependencies; Node networking modules are loaded lazily
 * so browser/WebView bundles importing `@pixelogy/core` never fail at load time.
 */

import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import type { Duplex } from 'node:stream';
import type { PrivacyTier } from '@pixelogy/data';
import {
  DEFAULT_OSI_MAX_AGE_MS,
  DEFAULT_OSI_MAX_FUTURE_SKEW_MS,
  MIN_OSI_HMAC_SECRET_BYTES,
  OSI_LIVE_V2_APPS,
  OSI_LIVE_V2_PORTS,
  OSI_LIVE_V2_PROTOCOL,
  OsiLiveError,
  OsiReplayGuard,
  assertLoopbackOsiUrl,
  constantTimeEqualBytes,
  generateOsiNonce,
  signOsiEnvelope,
  verifyOsiEnvelope,
  type LoopbackUrlValidationOptions,
  type OsiLiveAppId,
  type OsiLiveErrorCode,
  type OsiLivePayloadV2,
  type OsiSignedEnvelopeV2,
  type SignOsiEnvelopeInput,
  type ValidatedLoopbackOsiUrl,
  type VerifiedOsiEnvelopeResult,
} from './osi-live-v2.js';

export const OSI_LIVE_V2_HTTP_PATH = '/osi-live-v2' as const;
export const OSI_LIVE_V2_BIOSUITE_HTTP_PATH = '/api/biosuite/osi-live-v2' as const;
export const OSI_LIVE_V2_WS_PATH = '/osi-live-v2' as const;
export const DEFAULT_OSI_MAX_BODY_BYTES = 4 * 1024 * 1024;
export const DEFAULT_OSI_HTTP_TIMEOUT_MS = 10_000;

const WS_MAGIC_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const NONCE_RE = /^[A-Za-z0-9_-]{16,128}$/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const APP_SET = new Set<string>(OSI_LIVE_V2_APPS);
const textEncoder = new TextEncoder();

export interface OsiLiveV2Ack<TReplyPayload extends OsiLivePayloadV2 = OsiLivePayloadV2> {
  protocol: typeof OSI_LIVE_V2_PROTOCOL;
  kind: 'osi.ack.v2';
  ok: boolean;
  envelopeId?: string;
  messageType?: string;
  sourceApp?: OsiLiveAppId;
  targetApp?: OsiLiveAppId;
  code?: OsiLiveErrorCode | string;
  error?: string;
  receivedAtMs: number;
  replyEnvelope?: OsiSignedEnvelopeV2<TReplyPayload>;
}

export interface OsiTransportPolicyOptions {
  privacyTier?: PrivacyTier;
  airGapped?: boolean;
  urlOptions?: LoopbackUrlValidationOptions;
}

/**
 * Enforces both strict loopback-only addressing AND Hard Air-Gapped mode refusal
 * before any live network socket is opened or accepted.
 */
export function assertOsiLiveV2TransportAllowed(
  rawUrl: string,
  options?: OsiTransportPolicyOptions,
): ValidatedLoopbackOsiUrl {
  const isAirGapped =
    options?.airGapped === true || options?.privacyTier === 'airgapped_local_only';
  if (isAirGapped) {
    throw new OsiLiveError(
      'OSI_AIRGAPPED_REFUSED',
      'Hard Air-Gapped mode refuses live osi-live-v2 loopback bridge traffic.',
      { url: rawUrl, privacyTier: options?.privacyTier ?? 'airgapped_local_only' },
    );
  }
  return assertLoopbackOsiUrl(rawUrl, options?.urlOptions);
}

export function buildOsiLoopbackPeerUrl(
  app: OsiLiveAppId,
  scheme: 'http:' | 'ws:' = 'http:',
  options?: { host?: '127.0.0.1' | 'localhost' | '::1'; port?: number; path?: string },
): string {
  const host = options?.host ?? '127.0.0.1';
  const port = options?.port ?? OSI_LIVE_V2_PORTS[app];
  const path = options?.path ?? OSI_LIVE_V2_HTTP_PATH;
  const hostLiteral = host === '::1' ? '[::1]' : host;
  const url = `${scheme}//${hostLiteral}:${port}${path.startsWith('/') ? path : `/${path}`}`;
  assertLoopbackOsiUrl(url, { allowedProtocols: [scheme], requirePort: true });
  return url;
}

// ===========================================================================
// 1. Header-Based HMAC-SHA256 Auth (FigSmith / Pixelogy Parity)
// ===========================================================================

export interface OsiHttpAuthHeaders {
  [key: string]: string;
  'X-OSI-Protocol': typeof OSI_LIVE_V2_PROTOCOL;
  'X-OSI-Source-App': OsiLiveAppId;
  'X-OSI-Timestamp': string;
  'X-OSI-Nonce': string;
  'X-OSI-Signature': string;
}

async function computeHmacHex(secret: string | Uint8Array, message: string): Promise<string> {
  const secretBytes = typeof secret === 'string' ? textEncoder.encode(secret) : secret;
  if (secretBytes.byteLength < MIN_OSI_HMAC_SECRET_BYTES) {
    throw new OsiLiveError(
      'OSI_WEAK_SECRET',
      `OSI HMAC secret must be at least ${MIN_OSI_HMAC_SECRET_BYTES} bytes.`,
    );
  }
  const msgBytes = textEncoder.encode(message);
  if (typeof globalThis.crypto?.subtle?.importKey === 'function') {
    const keyCopy = new Uint8Array(secretBytes.byteLength);
    keyCopy.set(secretBytes);
    const msgCopy = new Uint8Array(msgBytes.byteLength);
    msgCopy.set(msgBytes);
    const key = await globalThis.crypto.subtle.importKey(
      'raw',
      keyCopy,
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['sign'],
    );
    const sig = new Uint8Array(await globalThis.crypto.subtle.sign('HMAC', key, msgCopy));
    let hex = '';
    for (let i = 0; i < sig.length; i += 1) {
      hex += sig[i]!.toString(16).padStart(2, '0');
    }
    return hex;
  }
  const nodeCrypto = await import('node:crypto');
  return nodeCrypto.createHmac('sha256', Buffer.from(secretBytes)).update(msgBytes).digest('hex');
}

function hexToBytes32(hex: string): Uint8Array | null {
  if (!SHA256_HEX_RE.test(hex)) return null;
  const out = new Uint8Array(32);
  for (let i = 0; i < 32; i += 1) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export async function signOsiHttpHeaders(params: {
  method: string;
  path: string;
  sourceApp: OsiLiveAppId;
  secret: string | Uint8Array;
  timestampIso?: string;
  nonce?: string;
}): Promise<OsiHttpAuthHeaders> {
  if (!APP_SET.has(params.sourceApp)) {
    throw new OsiLiveError('OSI_APP_MISMATCH', `Unknown OSI sourceApp "${params.sourceApp}".`);
  }
  const timestamp = params.timestampIso ?? new Date().toISOString();
  const nonce = params.nonce ?? generateOsiNonce(24);
  if (!NONCE_RE.test(nonce)) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'Invalid OSI header nonce.');
  }
  const method = params.method.toUpperCase();
  const signingInput = `${OSI_LIVE_V2_PROTOCOL}\n${method}\n${params.path}\n${params.sourceApp}\n${timestamp}\n${nonce}`;
  const signature = await computeHmacHex(params.secret, signingInput);
  return {
    'X-OSI-Protocol': OSI_LIVE_V2_PROTOCOL,
    'X-OSI-Source-App': params.sourceApp,
    'X-OSI-Timestamp': timestamp,
    'X-OSI-Nonce': nonce,
    'X-OSI-Signature': signature,
  };
}

export async function verifyOsiHttpHeaders(params: {
  method: string;
  path: string;
  headers: Record<string, string | string[] | undefined>;
  secret: string | Uint8Array;
  selfApp: OsiLiveAppId;
  replayGuard?: OsiReplayGuard;
  nowMs?: number;
  maxAgeMs?: number;
  maxFutureSkewMs?: number;
}): Promise<{ sourceApp: OsiLiveAppId; nonce: string; timestampIso: string }> {
  const lowerHeaders = new Map<string, string | string[] | undefined>();
  for (const [k, v] of Object.entries(params.headers)) {
    lowerHeaders.set(k.toLowerCase(), v);
  }
  const getSingle = (name: string): string | null => {
    const raw = lowerHeaders.get(name.toLowerCase());
    if (Array.isArray(raw)) {
      return raw.length === 1 ? raw[0]!.trim() : null;
    }
    return typeof raw === 'string' && raw.trim().length > 0 ? raw.trim() : null;
  };

  const proto = getSingle('x-osi-protocol');
  const sourceApp = getSingle('x-osi-source-app');
  const ts = getSingle('x-osi-timestamp');
  const nonce = getSingle('x-osi-nonce');
  const sig = getSingle('x-osi-signature');

  if (proto !== OSI_LIVE_V2_PROTOCOL || !sourceApp || !ts || !nonce || !sig) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'Missing required X-OSI-* HMAC headers.');
  }
  if (!APP_SET.has(sourceApp) || sourceApp === params.selfApp) {
    throw new OsiLiveError(
      'OSI_APP_MISMATCH',
      `Disallowed or reflected X-OSI-Source-App "${sourceApp}".`,
    );
  }
  if (!NONCE_RE.test(nonce)) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'Malformed X-OSI-Nonce.');
  }
  const sentMs = Date.parse(ts);
  if (!Number.isFinite(sentMs)) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', `Invalid X-OSI-Timestamp "${ts}".`);
  }
  const nowMs = params.nowMs ?? Date.now();
  const maxAgeMs = params.maxAgeMs ?? DEFAULT_OSI_MAX_AGE_MS;
  const maxFutureSkewMs = params.maxFutureSkewMs ?? DEFAULT_OSI_MAX_FUTURE_SKEW_MS;
  if (nowMs - sentMs > maxAgeMs) {
    throw new OsiLiveError('OSI_EXPIRED_ENVELOPE', 'X-OSI-Timestamp expired.');
  }
  if (sentMs - nowMs > maxFutureSkewMs) {
    throw new OsiLiveError('OSI_FUTURE_TIMESTAMP', 'X-OSI-Timestamp exceeds future clock skew.');
  }

  const providedBytes = hexToBytes32(sig);
  if (!providedBytes) {
    throw new OsiLiveError('OSI_INVALID_SIGNATURE', 'Malformed X-OSI-Signature hex.');
  }
  const signingInput = `${OSI_LIVE_V2_PROTOCOL}\n${params.method.toUpperCase()}\n${params.path}\n${sourceApp}\n${ts}\n${nonce}`;
  const expectedHex = await computeHmacHex(params.secret, signingInput);
  const expectedBytes = hexToBytes32(expectedHex)!;
  if (!constantTimeEqualBytes(expectedBytes, providedBytes)) {
    throw new OsiLiveError('OSI_INVALID_SIGNATURE', 'X-OSI-Signature HMAC-SHA256 mismatch.');
  }

  if (params.replayGuard) {
    params.replayGuard.record(sourceApp as OsiLiveAppId, nonce, nowMs);
  }
  return { sourceApp: sourceApp as OsiLiveAppId, nonce, timestampIso: ts };
}

// ===========================================================================
// 2. Pure-Node RFC 6455 WebSocket Frame Codec (Zero External Dependencies)
// ===========================================================================

interface DecodedWsFrame {
  fin: boolean;
  opcode: number;
  masked: boolean;
  payload: Buffer;
  bytesConsumed: number;
}

function encodeWsFrame(opcode: number, payload: Buffer, maskKey?: Buffer): Buffer {
  const len = payload.length;
  const masked = maskKey !== undefined;
  let headerLen = 2;
  if (len >= 126 && len <= 65_535) headerLen += 2;
  else if (len > 65_535) headerLen += 8;
  if (masked) headerLen += 4;

  const out = Buffer.allocUnsafe(headerLen + len);
  out[0] = 0x80 | (opcode & 0x0f);
  let offset = 2;
  const maskBit = masked ? 0x80 : 0x00;

  if (len < 126) {
    out[1] = maskBit | len;
  } else if (len <= 65_535) {
    out[1] = maskBit | 126;
    out.writeUInt16BE(len, 2);
    offset = 4;
  } else {
    out[1] = maskBit | 127;
    out.writeBigUInt64BE(BigInt(len), 2);
    offset = 10;
  }

  if (masked && maskKey) {
    maskKey.copy(out, offset, 0, 4);
    offset += 4;
    for (let i = 0; i < len; i += 1) {
      out[offset + i] = payload[i]! ^ maskKey[i & 3]!;
    }
  } else {
    payload.copy(out, offset);
  }
  return out;
}

function tryDecodeWsFrame(buf: Buffer, maxPayloadBytes: number): DecodedWsFrame | null {
  if (buf.length < 2) return null;
  const b0 = buf[0]!;
  const b1 = buf[1]!;
  const fin = (b0 & 0x80) !== 0;
  const opcode = b0 & 0x0f;
  const masked = (b1 & 0x80) !== 0;
  let payloadLen = b1 & 0x7f;
  let offset = 2;

  if (payloadLen === 126) {
    if (buf.length < 4) return null;
    payloadLen = buf.readUInt16BE(2);
    offset = 4;
  } else if (payloadLen === 127) {
    if (buf.length < 10) return null;
    const bigLen = buf.readBigUInt64BE(2);
    if (bigLen > BigInt(maxPayloadBytes)) {
      throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'WebSocket frame exceeds max payload size.');
    }
    payloadLen = Number(bigLen);
    offset = 10;
  }

  if (payloadLen > maxPayloadBytes) {
    throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'WebSocket frame exceeds max payload size.');
  }

  const maskLen = masked ? 4 : 0;
  const totalLen = offset + maskLen + payloadLen;
  if (buf.length < totalLen) return null;

  let payload: Buffer;
  if (masked) {
    const mask = buf.subarray(offset, offset + 4);
    offset += 4;
    payload = Buffer.allocUnsafe(payloadLen);
    for (let i = 0; i < payloadLen; i += 1) {
      payload[i] = buf[offset + i]! ^ mask[i & 3]!;
    }
  } else {
    payload = Buffer.from(buf.subarray(offset, offset + payloadLen));
  }

  return { fin, opcode, masked, payload, bytesConsumed: totalLen };
}

// ===========================================================================
// 3. Lightweight Loopback HTTP + WebSocket Server Adapter
// ===========================================================================

export interface OsiServerEnvelopeContext {
  transport: 'http' | 'ws';
  remoteAddress: string;
  path: string;
}

export type OsiEnvelopeHandler = (
  verified: VerifiedOsiEnvelopeResult,
  ctx: OsiServerEnvelopeContext,
) =>
  | Promise<OsiSignedEnvelopeV2 | void>
  | OsiSignedEnvelopeV2
  | void;

export interface OsiLiveV2LoopbackServerOptions {
  app: OsiLiveAppId;
  secret: string | Uint8Array;
  host?: '127.0.0.1' | '::1';
  port?: number;
  privacyTier?: PrivacyTier;
  airGapped?: boolean;
  maxBodyBytes?: number;
  maxAgeMs?: number;
  maxFutureSkewMs?: number;
  replayGuard?: OsiReplayGuard;
  nowMs?: () => number;
  onEnvelope?: OsiEnvelopeHandler;
}

function errorToHttpStatus(code: OsiLiveErrorCode | string): number {
  switch (code) {
    case 'OSI_AIRGAPPED_REFUSED':
    case 'OSI_NON_LOOPBACK_HOST':
      return 403;
    case 'OSI_INVALID_SIGNATURE':
    case 'OSI_EXPIRED_ENVELOPE':
    case 'OSI_FUTURE_TIMESTAMP':
      return 401;
    case 'OSI_REPLAY_DETECTED':
      return 409;
    case 'OSI_APP_MISMATCH':
    case 'OSI_INVALID_ENVELOPE':
      return 422;
    default:
      return 400;
  }
}

export class OsiLiveV2LoopbackServer {
  readonly app: OsiLiveAppId;
  private readonly secret: string | Uint8Array;
  private readonly bindHost: '127.0.0.1' | '::1';
  private readonly requestedPort: number;
  private readonly maxBodyBytes: number;
  private readonly maxAgeMs: number;
  private readonly maxFutureSkewMs: number;
  private readonly replayGuard: OsiReplayGuard;
  private readonly nowMsFn: () => number;
  private readonly onEnvelope?: OsiEnvelopeHandler;
  private privacyTier: PrivacyTier;
  private airGappedOverride: boolean;
  private server: Server | null = null;
  private boundPort = 0;
  private readonly wsClients = new Set<Duplex>();
  private readonly activeSockets = new Set<Duplex>();
  readonly receivedEnvelopes: OsiSignedEnvelopeV2[] = [];

  constructor(options: OsiLiveV2LoopbackServerOptions) {
    if (!APP_SET.has(options.app)) {
      throw new OsiLiveError('OSI_APP_MISMATCH', `Invalid OSI app "${options.app}".`);
    }
    const host = options.host ?? '127.0.0.1';
    if (host !== '127.0.0.1' && host !== '::1') {
      throw new OsiLiveError(
        'OSI_NON_LOOPBACK_HOST',
        `OsiLiveV2LoopbackServer refuses non-loopback bind host "${host}".`,
      );
    }
    this.app = options.app;
    this.secret = options.secret;
    this.bindHost = host;
    this.requestedPort = options.port ?? 0;
    this.privacyTier = options.privacyTier ?? 'open_local_default';
    this.airGappedOverride = options.airGapped ?? false;
    this.maxBodyBytes = options.maxBodyBytes ?? DEFAULT_OSI_MAX_BODY_BYTES;
    this.maxAgeMs = options.maxAgeMs ?? DEFAULT_OSI_MAX_AGE_MS;
    this.maxFutureSkewMs = options.maxFutureSkewMs ?? DEFAULT_OSI_MAX_FUTURE_SKEW_MS;
    this.replayGuard = options.replayGuard ?? new OsiReplayGuard({ maxAgeMs: this.maxAgeMs });
    this.nowMsFn = options.nowMs ?? (() => Date.now());
    this.onEnvelope = options.onEnvelope;
  }

  get port(): number {
    return this.boundPort;
  }

  get httpUrl(): string {
    const h = this.bindHost === '::1' ? '[::1]' : this.bindHost;
    return `http://${h}:${this.boundPort}${OSI_LIVE_V2_HTTP_PATH}`;
  }

  get biosuiteHttpUrl(): string {
    const h = this.bindHost === '::1' ? '[::1]' : this.bindHost;
    return `http://${h}:${this.boundPort}${OSI_LIVE_V2_BIOSUITE_HTTP_PATH}`;
  }

  get wsUrl(): string {
    const h = this.bindHost === '::1' ? '[::1]' : this.bindHost;
    return `ws://${h}:${this.boundPort}${OSI_LIVE_V2_WS_PATH}`;
  }

  isAirGapped(): boolean {
    return this.airGappedOverride || this.privacyTier === 'airgapped_local_only';
  }

  setPrivacyTier(tier: PrivacyTier): void {
    this.privacyTier = tier;
  }

  setAirGapped(airGapped: boolean): void {
    this.airGappedOverride = airGapped;
  }

  async start(): Promise<void> {
    if (this.server) return;
    const http = await import('node:http');
    const nodeCrypto = await import('node:crypto');

    const srv = http.createServer((req, res) => {
      void this.handleHttpRequest(req, res);
    });

    srv.on('connection', (sock) => {
      this.activeSockets.add(sock);
      sock.on('close', () => {
        this.activeSockets.delete(sock);
      });
    });

    srv.on('upgrade', (req, socket, head) => {
      void this.handleWsUpgrade(req, socket, head, nodeCrypto);
    });

    await new Promise<void>((resolve, reject) => {
      srv.once('error', reject);
      srv.listen(this.requestedPort, this.bindHost, () => {
        srv.off('error', reject);
        const addr = srv.address();
        if (addr && typeof addr === 'object') {
          this.boundPort = addr.port;
        }
        resolve();
      });
    });
    this.server = srv;
  }

  async close(): Promise<void> {
    for (const sock of this.wsClients) {
      try {
        sock.write(encodeWsFrame(0x8, Buffer.alloc(0)));
        sock.destroy();
      } catch {
        // ignore
      }
    }
    this.wsClients.clear();
    for (const sock of this.activeSockets) {
      try {
        sock.destroy();
      } catch {
        // ignore
      }
    }
    this.activeSockets.clear();
    if (!this.server) return;
    const srv = this.server;
    this.server = null;
    await new Promise<void>((resolve) => {
      srv.close(() => resolve());
    });
  }

  broadcastWsEnvelope(envelope: OsiSignedEnvelopeV2): number {
    if (this.isAirGapped()) {
      throw new OsiLiveError(
        'OSI_AIRGAPPED_REFUSED',
        'Hard Air-Gapped mode refuses live osi-live-v2 WebSocket push.',
      );
    }
    const frame = encodeWsFrame(0x1, Buffer.from(JSON.stringify(envelope), 'utf8'));
    let sent = 0;
    for (const sock of this.wsClients) {
      if (!sock.destroyed) {
        sock.write(frame);
        sent += 1;
      }
    }
    return sent;
  }

  private writeJson(res: ServerResponse, statusCode: number, body: unknown): void {
    const payload = JSON.stringify(body);
    res.writeHead(statusCode, {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(payload),
      Connection: 'close',
    });
    res.end(payload);
  }

  private async handleHttpRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const method = (req.method ?? 'GET').toUpperCase();
    const rawUrl = req.url ?? '/';
    const path = rawUrl.split('?')[0] ?? '/';

    if (method === 'GET' && path === '/health') {
      this.writeJson(res, 200, {
        ok: true,
        app: this.app,
        protocol: OSI_LIVE_V2_PROTOCOL,
        airGapped: this.isAirGapped(),
        privacyTier: this.privacyTier,
      });
      return;
    }

    if (
      method === 'POST' &&
      (path === OSI_LIVE_V2_HTTP_PATH || path === OSI_LIVE_V2_BIOSUITE_HTTP_PATH)
    ) {
      if (this.isAirGapped()) {
        const ack: OsiLiveV2Ack = {
          protocol: OSI_LIVE_V2_PROTOCOL,
          kind: 'osi.ack.v2',
          ok: false,
          code: 'OSI_AIRGAPPED_REFUSED',
          error: 'Hard Air-Gapped mode refuses live osi-live-v2 HTTP traffic.',
          receivedAtMs: this.nowMsFn(),
        };
        this.writeJson(res, 403, ack);
        return;
      }

      // Optional header-level HMAC verification when X-OSI-Signature is supplied
      if (req.headers['x-osi-signature'] !== undefined) {
        try {
          await verifyOsiHttpHeaders({
            method,
            path,
            headers: req.headers,
            secret: this.secret,
            selfApp: this.app,
            nowMs: this.nowMsFn(),
            maxAgeMs: this.maxAgeMs,
            maxFutureSkewMs: this.maxFutureSkewMs,
          });
        } catch (err) {
          const code = err instanceof OsiLiveError ? err.code : 'OSI_INVALID_SIGNATURE';
          const ack: OsiLiveV2Ack = {
            protocol: OSI_LIVE_V2_PROTOCOL,
            kind: 'osi.ack.v2',
            ok: false,
            code,
            error: err instanceof Error ? err.message : String(err),
            receivedAtMs: this.nowMsFn(),
          };
          this.writeJson(res, errorToHttpStatus(code), ack);
          return;
        }
      }

      let rawBody: string;
      try {
        rawBody = await new Promise<string>((resolve, reject) => {
          const chunks: Buffer[] = [];
          let total = 0;
          req.on('data', (chunk: Buffer) => {
            total += chunk.length;
            if (total > this.maxBodyBytes) {
              reject(new OsiLiveError('OSI_INVALID_ENVELOPE', 'HTTP body exceeds maxBodyBytes.'));
              req.destroy();
              return;
            }
            chunks.push(chunk);
          });
          req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
          req.on('error', reject);
        });
      } catch (err) {
        this.writeJson(res, 413, {
          protocol: OSI_LIVE_V2_PROTOCOL,
          kind: 'osi.ack.v2',
          ok: false,
          code: 'OSI_INVALID_ENVELOPE',
          error: err instanceof Error ? err.message : 'Body read failed',
          receivedAtMs: this.nowMsFn(),
        });
        return;
      }

      const { statusCode, ack } = await this.processRawEnvelopeJson(rawBody, {
        transport: 'http',
        remoteAddress: req.socket.remoteAddress ?? '127.0.0.1',
        path,
      });
      this.writeJson(res, statusCode, ack);
      return;
    }

    this.writeJson(res, 404, { error: 'Not found' });
  }

  private async handleWsUpgrade(
    req: IncomingMessage,
    socket: Duplex,
    head: Buffer,
    nodeCrypto: typeof import('node:crypto'),
  ): Promise<void> {
    const path = (req.url ?? '/').split('?')[0] ?? '/';
    if (path !== OSI_LIVE_V2_WS_PATH && path !== '/') {
      socket.write('HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    if (this.isAirGapped()) {
      const body = JSON.stringify({
        protocol: OSI_LIVE_V2_PROTOCOL,
        kind: 'osi.ack.v2',
        ok: false,
        code: 'OSI_AIRGAPPED_REFUSED',
        error: 'Hard Air-Gapped mode refuses live osi-live-v2 WebSocket upgrades.',
        receivedAtMs: this.nowMsFn(),
      });
      socket.write(
        `HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: ${Buffer.byteLength(body)}\r\nConnection: close\r\n\r\n${body}`,
      );
      socket.destroy();
      return;
    }

    const wsKey = req.headers['sec-websocket-key'];
    if (typeof wsKey !== 'string' || wsKey.trim().length === 0) {
      socket.write('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    const accept = nodeCrypto
      .createHash('sha1')
      .update(`${wsKey.trim()}${WS_MAGIC_GUID}`)
      .digest('base64');

    socket.write(
      'HTTP/1.1 101 Switching Protocols\r\n' +
        'Upgrade: websocket\r\n' +
        'Connection: Upgrade\r\n' +
        `Sec-WebSocket-Accept: ${accept}\r\n` +
        '\r\n',
    );

    this.wsClients.add(socket);
    let buffer: Buffer = head.length > 0 ? Buffer.from(head) : Buffer.alloc(0);

    const drainFrames = async () => {
      while (buffer.length > 0) {
        let frame: DecodedWsFrame | null;
        try {
          frame = tryDecodeWsFrame(buffer, this.maxBodyBytes);
        } catch (err) {
          const ack: OsiLiveV2Ack = {
            protocol: OSI_LIVE_V2_PROTOCOL,
            kind: 'osi.ack.v2',
            ok: false,
            code: err instanceof OsiLiveError ? err.code : 'OSI_INVALID_ENVELOPE',
            error: err instanceof Error ? err.message : String(err),
            receivedAtMs: this.nowMsFn(),
          };
          socket.write(encodeWsFrame(0x1, Buffer.from(JSON.stringify(ack), 'utf8')));
          socket.write(encodeWsFrame(0x8, Buffer.alloc(0)));
          socket.destroy();
          return;
        }
        if (!frame) break;
        buffer = buffer.subarray(frame.bytesConsumed);

        if (frame.opcode === 0x8) {
          socket.write(encodeWsFrame(0x8, Buffer.alloc(0)));
          socket.end();
          return;
        }
        if (frame.opcode === 0x9) {
          socket.write(encodeWsFrame(0xa, frame.payload));
          continue;
        }
        if (frame.opcode === 0x1) {
          if (this.isAirGapped()) {
            const ack: OsiLiveV2Ack = {
              protocol: OSI_LIVE_V2_PROTOCOL,
              kind: 'osi.ack.v2',
              ok: false,
              code: 'OSI_AIRGAPPED_REFUSED',
              error: 'Hard Air-Gapped mode refuses live osi-live-v2 WebSocket frames.',
              receivedAtMs: this.nowMsFn(),
            };
            socket.write(encodeWsFrame(0x1, Buffer.from(JSON.stringify(ack), 'utf8')));
            continue;
          }
          const text = frame.payload.toString('utf8');
          const { ack } = await this.processRawEnvelopeJson(text, {
            transport: 'ws',
            remoteAddress: '127.0.0.1',
            path,
          });
          socket.write(encodeWsFrame(0x1, Buffer.from(JSON.stringify(ack), 'utf8')));
          if (ack.ok && ack.replyEnvelope) {
            socket.write(
              encodeWsFrame(0x1, Buffer.from(JSON.stringify(ack.replyEnvelope), 'utf8')),
            );
          }
        }
      }
    };

    socket.on('data', (chunk: Buffer) => {
      buffer = Buffer.concat([buffer, chunk]);
      void drainFrames();
    });
    socket.on('close', () => {
      this.wsClients.delete(socket);
    });
    socket.on('error', () => {
      this.wsClients.delete(socket);
    });
    if (buffer.length > 0) {
      void drainFrames();
    }
  }

  private async processRawEnvelopeJson(
    rawJson: string,
    ctx: OsiServerEnvelopeContext,
  ): Promise<{ statusCode: number; ack: OsiLiveV2Ack }> {
    const nowMs = this.nowMsFn();
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawJson);
    } catch {
      return {
        statusCode: 400,
        ack: {
          protocol: OSI_LIVE_V2_PROTOCOL,
          kind: 'osi.ack.v2',
          ok: false,
          code: 'OSI_INVALID_ENVELOPE',
          error: 'Malformed JSON body.',
          receivedAtMs: nowMs,
        },
      };
    }

    try {
      const verified = await verifyOsiEnvelope(parsed, this.secret, {
        replayGuard: this.replayGuard,
        nowMs,
        maxAgeMs: this.maxAgeMs,
        maxFutureSkewMs: this.maxFutureSkewMs,
        expectedTargetApp: this.app,
      });

      this.receivedEnvelopes.push(verified.envelope);
      const replyEnvelope = this.onEnvelope
        ? ((await this.onEnvelope(verified, ctx)) ?? undefined)
        : undefined;

      return {
        statusCode: 200,
        ack: {
          protocol: OSI_LIVE_V2_PROTOCOL,
          kind: 'osi.ack.v2',
          ok: true,
          envelopeId: verified.envelope.envelopeId,
          messageType: verified.envelope.messageType,
          sourceApp: verified.envelope.sourceApp,
          targetApp: verified.envelope.targetApp,
          receivedAtMs: nowMs,
          ...(replyEnvelope ? { replyEnvelope } : {}),
        },
      };
    } catch (err) {
      const code = err instanceof OsiLiveError ? err.code : 'OSI_INVALID_ENVELOPE';
      const message = err instanceof Error ? err.message : String(err);
      return {
        statusCode: errorToHttpStatus(code),
        ack: {
          protocol: OSI_LIVE_V2_PROTOCOL,
          kind: 'osi.ack.v2',
          ok: false,
          code,
          error: message,
          receivedAtMs: nowMs,
        },
      };
    }
  }
}

// ===========================================================================
// 4. Loopback HTTP & WebSocket Client (`OsiLiveV2LoopbackClient`)
// ===========================================================================

export interface OsiLiveV2ClientOptions {
  sourceApp: OsiLiveAppId;
  secret: string | Uint8Array;
  privacyTier?: PrivacyTier;
  airGapped?: boolean;
  timeoutMs?: number;
  replayGuard?: OsiReplayGuard;
}

export interface SendOsiHttpOptions {
  includeHeaderAuth?: boolean;
  verifyReply?: boolean;
  nowMs?: number;
  timeoutMs?: number;
}

export interface OsiHttpSendResult<TReply extends OsiLivePayloadV2 = OsiLivePayloadV2> {
  statusCode: number;
  ack: OsiLiveV2Ack<TReply>;
  verifiedReply?: VerifiedOsiEnvelopeResult<TReply>;
}

export class OsiLiveV2WsConnection {
  private readonly socket: Duplex;
  private readonly nodeCrypto: typeof import('node:crypto');
  private readonly maxPayloadBytes: number;
  private buffer: Buffer = Buffer.alloc(0);
  private readonly incomingQueue: string[] = [];
  private readonly waiters: Array<{
    resolve: (msg: string) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  }> = [];
  private closed = false;

  constructor(
    socket: Duplex,
    initialBuffer: Buffer,
    nodeCrypto: typeof import('node:crypto'),
    maxPayloadBytes = DEFAULT_OSI_MAX_BODY_BYTES,
  ) {
    this.socket = socket;
    this.nodeCrypto = nodeCrypto;
    this.maxPayloadBytes = maxPayloadBytes;
    this.buffer = initialBuffer;

    socket.on('data', (chunk: Buffer) => {
      this.buffer = Buffer.concat([this.buffer, chunk]);
      this.drain();
    });
    socket.on('close', () => {
      this.closed = true;
      while (this.waiters.length > 0) {
        const w = this.waiters.shift()!;
        clearTimeout(w.timer);
        w.reject(new Error('WebSocket closed before receiving message.'));
      }
    });
    socket.on('error', (err) => {
      this.closed = true;
      while (this.waiters.length > 0) {
        const w = this.waiters.shift()!;
        clearTimeout(w.timer);
        w.reject(err);
      }
    });
    if (this.buffer.length > 0) {
      this.drain();
    }
  }

  private drain(): void {
    while (this.buffer.length > 0) {
      const frame = tryDecodeWsFrame(this.buffer, this.maxPayloadBytes);
      if (!frame) break;
      this.buffer = this.buffer.subarray(frame.bytesConsumed);
      if (frame.opcode === 0x8) {
        this.closed = true;
        this.socket.end();
        break;
      }
      if (frame.opcode === 0x9) {
        const mask = this.nodeCrypto.randomBytes(4);
        this.socket.write(encodeWsFrame(0xa, frame.payload, mask));
        continue;
      }
      if (frame.opcode === 0x1) {
        const text = frame.payload.toString('utf8');
        if (this.waiters.length > 0) {
          const w = this.waiters.shift()!;
          clearTimeout(w.timer);
          w.resolve(text);
        } else {
          this.incomingQueue.push(text);
        }
      }
    }
  }

  sendRawText(text: string): void {
    if (this.closed || this.socket.destroyed) {
      throw new OsiLiveError('OSI_INVALID_ENVELOPE', 'WebSocket connection is closed.');
    }
    const mask = this.nodeCrypto.randomBytes(4);
    this.socket.write(encodeWsFrame(0x1, Buffer.from(text, 'utf8'), mask));
  }

  sendEnvelope(envelope: OsiSignedEnvelopeV2): void {
    this.sendRawText(JSON.stringify(envelope));
  }

  async nextJson<T = unknown>(timeoutMs = 5_000): Promise<T> {
    const raw = await this.nextText(timeoutMs);
    return JSON.parse(raw) as T;
  }

  nextText(timeoutMs = 5_000): Promise<string> {
    if (this.incomingQueue.length > 0) {
      return Promise.resolve(this.incomingQueue.shift()!);
    }
    if (this.closed) {
      return Promise.reject(new Error('WebSocket connection is already closed.'));
    }
    return new Promise<string>((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex((w) => w.resolve === resolve);
        if (idx >= 0) this.waiters.splice(idx, 1);
        reject(new Error(`Timed out waiting for WebSocket message after ${timeoutMs}ms.`));
      }, timeoutMs);
      this.waiters.push({ resolve, reject, timer });
    });
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      const mask = this.nodeCrypto.randomBytes(4);
      this.socket.write(encodeWsFrame(0x8, Buffer.alloc(0), mask));
      this.socket.end();
      this.socket.destroy();
    } catch {
      // ignore
    }
  }
}

export class OsiLiveV2LoopbackClient {
  readonly sourceApp: OsiLiveAppId;
  private readonly secret: string | Uint8Array;
  private privacyTier: PrivacyTier;
  private airGappedOverride: boolean;
  private readonly timeoutMs: number;
  private readonly replayGuard: OsiReplayGuard;

  constructor(options: OsiLiveV2ClientOptions) {
    if (!APP_SET.has(options.sourceApp)) {
      throw new OsiLiveError('OSI_APP_MISMATCH', `Invalid OSI sourceApp "${options.sourceApp}".`);
    }
    this.sourceApp = options.sourceApp;
    this.secret = options.secret;
    this.privacyTier = options.privacyTier ?? 'open_local_default';
    this.airGappedOverride = options.airGapped ?? false;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_OSI_HTTP_TIMEOUT_MS;
    this.replayGuard = options.replayGuard ?? new OsiReplayGuard();
  }

  setPrivacyTier(tier: PrivacyTier): void {
    this.privacyTier = tier;
  }

  setAirGapped(airGapped: boolean): void {
    this.airGappedOverride = airGapped;
  }

  async sendHttpEnvelope<TReply extends OsiLivePayloadV2 = OsiLivePayloadV2>(
    url: string,
    envelope: OsiSignedEnvelopeV2 | Record<string, unknown>,
    options?: SendOsiHttpOptions,
  ): Promise<OsiHttpSendResult<TReply>> {
    const validated = assertOsiLiveV2TransportAllowed(url, {
      privacyTier: this.privacyTier,
      airGapped: this.airGappedOverride,
      urlOptions: { allowedProtocols: ['http:', 'https:'], requirePort: true },
    });

    const http = await import('node:http');
    const body = JSON.stringify(envelope);
    const path = validated.url.pathname + validated.url.search;
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      'Content-Length': String(Buffer.byteLength(body)),
      Connection: 'close',
    };

    if (options?.includeHeaderAuth) {
      const osiHeaders = await signOsiHttpHeaders({
        method: 'POST',
        path: validated.url.pathname,
        sourceApp: this.sourceApp,
        secret: this.secret,
      });
      Object.assign(headers, osiHeaders);
    }

    const host = validated.host;
    const port = validated.port!;
    const timeoutMs = options?.timeoutMs ?? this.timeoutMs;

    const { statusCode, rawResponse } = await new Promise<{
      statusCode: number;
      rawResponse: string;
    }>((resolve, reject) => {
      const req = http.request(
        {
          host,
          port,
          method: 'POST',
          path,
          headers,
          timeout: timeoutMs,
        },
        (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () => {
            resolve({
              statusCode: res.statusCode ?? 0,
              rawResponse: Buffer.concat(chunks).toString('utf8'),
            });
          });
        },
      );
      req.on('timeout', () => {
        req.destroy(new Error(`HTTP request to ${url} timed out after ${timeoutMs}ms.`));
      });
      req.on('error', reject);
      req.write(body);
      req.end();
    });

    const ack = JSON.parse(rawResponse) as OsiLiveV2Ack<TReply>;
    let verifiedReply: VerifiedOsiEnvelopeResult<TReply> | undefined;
    if (ack.replyEnvelope && (options?.verifyReply ?? true)) {
      verifiedReply = await verifyOsiEnvelope<TReply>(ack.replyEnvelope, this.secret, {
        replayGuard: this.replayGuard,
        nowMs: options?.nowMs,
        expectedTargetApp: this.sourceApp,
      });
    }
    return { statusCode, ack, ...(verifiedReply ? { verifiedReply } : {}) };
  }

  async signAndSendHttp<
    TPayload extends OsiLivePayloadV2,
    TReply extends OsiLivePayloadV2 = OsiLivePayloadV2,
  >(
    url: string,
    input: Omit<SignOsiEnvelopeInput<TPayload>, 'sourceApp'>,
    options?: SendOsiHttpOptions,
  ): Promise<OsiHttpSendResult<TReply> & { sentEnvelope: OsiSignedEnvelopeV2<TPayload> }> {
    assertOsiLiveV2TransportAllowed(url, {
      privacyTier: this.privacyTier,
      airGapped: this.airGappedOverride,
      urlOptions: { allowedProtocols: ['http:', 'https:'], requirePort: true },
    });
    const sentEnvelope = await signOsiEnvelope<TPayload>(
      { ...input, sourceApp: this.sourceApp },
      this.secret,
    );
    const res = await this.sendHttpEnvelope<TReply>(url, sentEnvelope, options);
    return { ...res, sentEnvelope };
  }

  async connectWebSocket(wsUrl: string, timeoutMs = this.timeoutMs): Promise<OsiLiveV2WsConnection> {
    const validated = assertOsiLiveV2TransportAllowed(wsUrl, {
      privacyTier: this.privacyTier,
      airGapped: this.airGappedOverride,
      urlOptions: { allowedProtocols: ['ws:', 'wss:'], requirePort: true },
    });

    const net = await import('node:net');
    const nodeCrypto = await import('node:crypto');
    const wsKey = nodeCrypto.randomBytes(16).toString('base64');
    const expectedAccept = nodeCrypto
      .createHash('sha1')
      .update(`${wsKey}${WS_MAGIC_GUID}`)
      .digest('base64');

    const host = validated.host;
    const port = validated.port!;
    const path = validated.url.pathname + validated.url.search;
    const hostHeader = host === '::1' ? `[::1]:${port}` : `${host}:${port}`;

    return new Promise<OsiLiveV2WsConnection>((resolve, reject) => {
      const socket = net.createConnection({ host, port });
      const timer = setTimeout(() => {
        socket.destroy();
        reject(new Error(`WebSocket handshake to ${wsUrl} timed out after ${timeoutMs}ms.`));
      }, timeoutMs);

      let handshakeBuf = Buffer.alloc(0);

      const onError = (err: Error) => {
        clearTimeout(timer);
        reject(err);
      };

      const onData = (chunk: Buffer) => {
        handshakeBuf = Buffer.concat([handshakeBuf, chunk]);
        const sepIdx = handshakeBuf.indexOf('\r\n\r\n');
        if (sepIdx < 0) return;

        socket.off('data', onData);
        socket.off('error', onError);
        clearTimeout(timer);

        const headerText = handshakeBuf.subarray(0, sepIdx).toString('utf8');
        const rest = handshakeBuf.subarray(sepIdx + 4);
        const lines = headerText.split('\r\n');
        const statusLine = lines[0] ?? '';

        if (!statusLine.startsWith('HTTP/1.1 101')) {
          socket.destroy();
          if (statusLine.startsWith('HTTP/1.1 403')) {
            reject(
              new OsiLiveError(
                'OSI_AIRGAPPED_REFUSED',
                `WebSocket upgrade refused by server (${statusLine}).`,
              ),
            );
            return;
          }
          reject(new OsiLiveError('OSI_INVALID_ENVELOPE', `WebSocket handshake failed: ${statusLine}`));
          return;
        }

        const acceptLine = lines.find((l) => l.toLowerCase().startsWith('sec-websocket-accept:'));
        const acceptVal = acceptLine?.split(':').slice(1).join(':').trim();
        if (acceptVal !== expectedAccept) {
          socket.destroy();
          reject(new OsiLiveError('OSI_INVALID_SIGNATURE', 'Invalid Sec-WebSocket-Accept digest.'));
          return;
        }

        resolve(new OsiLiveV2WsConnection(socket, rest, nodeCrypto));
      };

      socket.on('error', onError);
      socket.on('data', onData);
      socket.on('connect', () => {
        const req =
          `GET ${path} HTTP/1.1\r\n` +
          `Host: ${hostHeader}\r\n` +
          'Upgrade: websocket\r\n' +
          'Connection: Upgrade\r\n' +
          `Sec-WebSocket-Key: ${wsKey}\r\n` +
          'Sec-WebSocket-Version: 13\r\n' +
          '\r\n';
        socket.write(req);
      });
    });
  }
}
