import {
  FigureSceneIR,
  FigureSceneIRSchema,
  JOURNAL_PRESETS,
  JournalPresetId,
  OKABE_ITO_PALETTE,
} from '@pixelogy/data';
import { canonicalJson, sha256Hex } from '../utils/hash.js';

export const OSI_HANDOFF_V2_SCHEMA_VERSION = 'osi-handoff-v2' as const;
export const OSI_PANEL_SVG_V1_CONTRACT = 'osi.panel.svg/1' as const;
export const OSI_PANEL_SVG_RASTER_V1_CONTRACT = 'osi.panel.svg-raster/1' as const;

export const OSI_HANDOFF_V2_PAYLOAD_CONTRACTS = [
  'osi.panel.svg/1',
  'osi.panel.svg-raster/1',
  'osi.panel.png/1',
  'osi.table/1',
  'osi.plate/1',
  'osi.roi/1',
  'osi.design/1',
] as const;

export type OsiHandoffV2PayloadContract = (typeof OSI_HANDOFF_V2_PAYLOAD_CONTRACTS)[number];

export type OsiHandoffErrorCode =
  | 'HANDOFF_INVALID_ENVELOPE'
  | 'HANDOFF_NON_FINITE'
  | 'HANDOFF_UNSAFE_PATH'
  | 'HANDOFF_INVALID_DIGEST'
  | 'HANDOFF_SVG_FIREWALL'
  | 'HANDOFF_PAYLOAD_MISMATCH';

export class OsiHandoffError extends Error {
  readonly code: OsiHandoffErrorCode;

  constructor(code: OsiHandoffErrorCode, message: string) {
    super(message);
    this.name = 'OsiHandoffError';
    this.code = code;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export type OsiHandoffV2Calibration =
  | {
      status: 'measured' | 'bound';
      umPerPx: number;
      renderedWidthPx?: number;
      renderedHeightPx?: number;
      umPerExportedPx?: number;
    }
  | {
      status: 'refused';
      umPerPx: null;
      renderedWidthPx?: number;
      renderedHeightPx?: number;
    };

export interface OsiHandoffV2StyleContract {
  paletteId: string;
  fontFloorPt: number;
  journalPreset?: string;
}

export interface OsiHandoffV2Provenance {
  sourceSha256: string;
  rawInputSha256s: string[];
  reproScriptSha256?: string;
  runId?: string;
  designRef?: string;
}

export interface OsiHandoffV2Envelope {
  schemaVersion: 'osi-handoff-v2';
  handoffId: string;
  fromApp: string;
  toApp: string;
  payloadContract: OsiHandoffV2PayloadContract;
  mimeType: string;
  label: string;
  artifactId: string;
  fileName: string;
  sizeBytes: number;
  rawSha256: string;
  cleanSha256?: string;
  calibration?: OsiHandoffV2Calibration;
  styleContract?: OsiHandoffV2StyleContract;
  provenance: OsiHandoffV2Provenance;
  createdAtIso: string;
  consumedAtIso?: string;
}

const MAX_OSI_HANDOFF_BYTES = 512 * 1024 * 1024;
const UUID_LOWER_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const UUID_V7_LOWER_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const APP_SLUG_RE = /^[a-z0-9][a-z0-9-]{0,63}$/;
const MIME_TOKEN_RE = /^[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}$/;
const MIME_PARAM_KEY_RE = /^[A-Za-z0-9_.-]{1,64}$/;
const MIME_PARAM_VAL_RE = /^[ !#-<>-~]{1,256}$/; // printable ASCII 0x20..0x7E excluding ';' (0x3B) -> 0 backtracking!
const FILE_NAME_RE = /^[^.\\/:\x00-\x1f\x7f][^\\/:\x00-\x1f\x7f]*$/;
const SHA256_LOWER_RE = /^[0-9a-f]{64}$/;
const ISO_DATETIME_RE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
const CONTROL_CHAR_RE = /[\x00-\x1f\x7f-\x9f]/;

function isValidRfcMediaType(mime: string): boolean {
  if (mime.length === 0 || mime.length > 512) return false;
  const parts = mime.split(';');
  const head = parts[0]!;
  const slash = head.indexOf('/');
  if (slash <= 0 || head.indexOf('/', slash + 1) >= 0) return false;
  const typePart = head.slice(0, slash);
  const subPart = head.slice(slash + 1);
  if (!MIME_TOKEN_RE.test(typePart) || !MIME_TOKEN_RE.test(subPart)) return false;
  for (let i = 1; i < parts.length; i += 1) {
    const rawParam = parts[i]!.replace(/^ +/, '');
    const eq = rawParam.indexOf('=');
    if (eq <= 0) return false;
    const pKey = rawParam.slice(0, eq);
    const pVal = rawParam.slice(eq + 1);
    if (!MIME_PARAM_KEY_RE.test(pKey) || !MIME_PARAM_VAL_RE.test(pVal)) return false;
  }
  return true;
}

const textEncoder = new TextEncoder();
const textDecoderFatal = new TextDecoder('utf-8', { fatal: true });

const ALLOWED_ENVELOPE_KEYS = new Set([
  'schemaVersion',
  'handoffId',
  'fromApp',
  'toApp',
  'payloadContract',
  'mimeType',
  'label',
  'artifactId',
  'fileName',
  'sizeBytes',
  'rawSha256',
  'cleanSha256',
  'calibration',
  'styleContract',
  'provenance',
  'createdAtIso',
  'consumedAtIso',
]);

const ALLOWED_PROVENANCE_KEYS = new Set([
  'sourceSha256',
  'rawInputSha256s',
  'reproScriptSha256',
  'runId',
  'designRef',
]);

const ALLOWED_CALIBRATION_KEYS = new Set([
  'status',
  'umPerPx',
  'renderedWidthPx',
  'renderedHeightPx',
  'umPerExportedPx',
]);

const ALLOWED_STYLE_CONTRACT_KEYS = new Set([
  'paletteId',
  'fontFloorPt',
  'journalPreset',
]);

function randomBytes16(seed?: string): Uint8Array {
  const out = new Uint8Array(16);
  if (seed !== undefined) {
    const hex = sha256Hex(seed);
    for (let i = 0; i < 16; i += 1) {
      out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    }
    return out;
  }
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(out);
    return out;
  }
  const fallback = sha256Hex(`pixelogy-osi-uuid:${Date.now()}:${Math.random()}`);
  for (let i = 0; i < 16; i += 1) {
    out[i] = Number.parseInt(fallback.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function formatUuidBytes(bytes: Uint8Array): string {
  let hex = '';
  for (let i = 0; i < 16; i += 1) {
    hex += bytes[i]!.toString(16).padStart(2, '0');
  }
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

export function generateOsiUuidV4(seed?: string): string {
  const bytes = randomBytes16(seed !== undefined ? `osi-uuid-v4:${seed}` : undefined);
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  return formatUuidBytes(bytes);
}

export function generateOsiUuidV7(nowMs = Date.now(), seed?: string): string {
  const bytes = randomBytes16(seed !== undefined ? `osi-uuid-v7:${nowMs}:${seed}` : undefined);
  let rest = Math.max(0, Math.floor(nowMs));
  for (let i = 5; i >= 0; i -= 1) {
    bytes[i] = rest % 256;
    rest = Math.floor(rest / 256);
  }
  bytes[6] = (bytes[6]! & 0x0f) | 0x70;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  return formatUuidBytes(bytes);
}

/**
 * Exact parity with `osi-core/src/handoff.rs::has_absolute`:
 * rejects any string containing `\` or any whitespace-separated token starting
 * with `/`, `~/`, `<drive>:/`, or `file:` (case-insensitive).
 */
export function hasOsiAbsolutePathToken(value: unknown): boolean {
  if (typeof value === 'string') {
    if (value.includes('\\')) return true;
    const trimmed = value.trim();
    if (trimmed.length === 0) return false;
    for (const token of trimmed.split(/\s+/)) {
      if (
        token.startsWith('/') ||
        token.startsWith('~/') ||
        token.slice(1, 3) === ':/' ||
        /^file:/i.test(token)
      ) {
        return true;
      }
    }
    return false;
  }
  if (Array.isArray(value)) {
    return value.some((item) => hasOsiAbsolutePathToken(item));
  }
  if (value !== null && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    for (const k of Object.keys(obj)) {
      if (hasOsiAbsolutePathToken(obj[k])) return true;
    }
  }
  return false;
}

function stripLoneUtf16Surrogates(input: string): string {
  let out = '';
  for (let i = 0; i < input.length; i += 1) {
    const code = input.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < input.length ? input.charCodeAt(i + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        out += input[i]! + input[i + 1]!;
        i += 1;
      } else {
        out += ' ';
      }
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      out += ' ';
    } else {
      out += input[i]!;
    }
  }
  return out;
}

function truncateUtf16CodePointSafe(input: string, maxUnits: number): string {
  if (input.length <= maxUnits) return input;
  const sliced = input.slice(0, maxUnits);
  const last = sliced.charCodeAt(sliced.length - 1);
  if (last >= 0xd800 && last <= 0xdbff) {
    return sliced.slice(0, -1);
  }
  return sliced;
}

function sanitizeSingleLabelToken(rawToken: string): string {
  let cur = rawToken.replace(/\\/g, '/').trim();
  for (let iter = 0; iter < 32 && cur.length > 0; iter += 1) {
    if (cur === '/' || cur === '~' || cur === '~/') {
      return '-';
    }
    if (/^file:/i.test(cur)) {
      const stripped = cur.replace(/^(?:file:\/*)+/i, '');
      const segs = stripped.split('/').filter(Boolean);
      cur = segs.at(-1) ?? '';
      continue;
    }
    if (cur.startsWith('~/') || cur.startsWith('/') || /^[A-Za-z]:\//.test(cur)) {
      const withoutDrive = cur.replace(/^[A-Za-z]:\//, '/').replace(/^~\//, '/');
      const segs = withoutDrive.split('/').filter(Boolean);
      cur = segs.at(-1) ?? '';
      continue;
    }
    if (!hasOsiAbsolutePathToken(cur)) {
      return cur;
    }
    cur = cur.replace(/^[\\/~:]+/, '');
  }
  return cur.length > 0 && !hasOsiAbsolutePathToken(cur) ? cur : 'panel';
}

/**
 * Sanitize a human display label so it is NFC-normalized, free of C0/C1 control chars
 * and lone UTF-16 surrogates, <= 512 UTF-16 code units (never splitting a surrogate pair),
 * and guaranteed to satisfy `!hasOsiAbsolutePathToken(result)`.
 */
export function sanitizeOsiHandoffLabel(rawLabel: string, fallback = 'Pixelogy Panel'): string {
  const safeFallback =
    truncateUtf16CodePointSafe(
      stripLoneUtf16Surrogates(fallback)
        .normalize('NFC')
        .replace(/[\x00-\x1f\x7f-\x9f]/g, ' ')
        .trim(),
      512,
    ) || 'Pixelogy Panel';
  const cleaned = stripLoneUtf16Surrogates(rawLabel)
    .normalize('NFC')
    .replace(/[\x00-\x1f\x7f-\x9f]/g, ' ');
  const tokens = cleaned
    .split(/\s+/)
    .filter((t) => t.length > 0)
    .map((tok) => sanitizeSingleLabelToken(tok))
    .filter((t) => t.length > 0);
  const joined = truncateUtf16CodePointSafe(tokens.join(' ').trim(), 512).trim();
  if (joined.length === 0 || hasOsiAbsolutePathToken(joined)) {
    return hasOsiAbsolutePathToken(safeFallback) ? 'Pixelogy Panel' : safeFallback;
  }
  return joined;
}

/**
 * Build an honest `osi-handoff-v2` calibration block:
 * - `umPerPx == null` -> `{ status: 'refused', umPerPx: null }` (never fabricates `1.0`)
 * - finite `umPerPx > 0` -> `{ status: 'measured' | 'bound', umPerPx }`
 * - rejects `NaN`, `±Infinity`, or `<= 0` numbers cleanly.
 */
export function buildHonestOsiCalibration(params: {
  umPerPx: number | null | undefined;
  statusWhenCalibrated?: 'measured' | 'bound';
  renderedWidthPx?: number;
  renderedHeightPx?: number;
  umPerExportedPx?: number;
}): OsiHandoffV2Calibration {
  const dims: { renderedWidthPx?: number; renderedHeightPx?: number } = {};
  if (params.renderedWidthPx !== undefined) {
    if (!Number.isInteger(params.renderedWidthPx) || params.renderedWidthPx < 1) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `calibration.renderedWidthPx must be an integer >= 1, got ${String(params.renderedWidthPx)}.`,
      );
    }
    dims.renderedWidthPx = params.renderedWidthPx;
  }
  if (params.renderedHeightPx !== undefined) {
    if (!Number.isInteger(params.renderedHeightPx) || params.renderedHeightPx < 1) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `calibration.renderedHeightPx must be an integer >= 1, got ${String(params.renderedHeightPx)}.`,
      );
    }
    dims.renderedHeightPx = params.renderedHeightPx;
  }

  if (params.umPerPx === null || params.umPerPx === undefined) {
    if (params.umPerExportedPx !== undefined) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        'calibration.umPerExportedPx cannot be set when umPerPx is null (status: "refused").',
      );
    }
    return {
      status: 'refused',
      umPerPx: null,
      ...dims,
    };
  }

  if (typeof params.umPerPx !== 'number' || !Number.isFinite(params.umPerPx)) {
    throw new OsiHandoffError(
      'HANDOFF_NON_FINITE',
      `calibration.umPerPx must be a finite positive number or null, got ${String(params.umPerPx)}.`,
    );
  }
  if (params.umPerPx <= 0) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `calibration.umPerPx must be > 0 when calibrated, got ${params.umPerPx}.`,
    );
  }

  let exportedUm: { umPerExportedPx?: number } = {};
  if (params.umPerExportedPx !== undefined) {
    if (
      typeof params.umPerExportedPx !== 'number' ||
      !Number.isFinite(params.umPerExportedPx) ||
      params.umPerExportedPx <= 0
    ) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `calibration.umPerExportedPx must be a finite positive number (> 0), got ${String(params.umPerExportedPx)}.`,
      );
    }
    exportedUm = { umPerExportedPx: params.umPerExportedPx };
  }

  return {
    status: params.statusWhenCalibrated ?? 'measured',
    umPerPx: params.umPerPx,
    ...dims,
    ...exportedUm,
  };
}

// ===========================================================================
// Exact `osi-core::svg_firewall::sanitize_svg` AST Firewall & Canonicalizer
// ===========================================================================

const SVG_NS = 'http://www.w3.org/2000/svg';
const XLINK_NS = 'http://www.w3.org/1999/xlink';
const XML_NS = 'http://www.w3.org/XML/1998/namespace';
const MAX_SVG_DEPTH = 128;
const MAX_SVG_NODES = 500_000;
const MAX_USE_EXPANSION_NODES = 1_000_000;

const OSI_SVG_ELEMENTS = new Set([
  'svg',
  'g',
  'defs',
  'path',
  'rect',
  'line',
  'circle',
  'ellipse',
  'polygon',
  'polyline',
  'text',
  'tspan',
  'clipPath',
  'linearGradient',
  'radialGradient',
  'stop',
  'use',
  'image',
]);

const OSI_SVG_NON_VISUAL_INERT = new Set(['metadata', 'title', 'desc', 'style']);

const OSI_SVG_FORBIDDEN_ACTIVE_OR_UNSUPPORTED = new Set([
  'script',
  'animate',
  'animateTransform',
  'animateMotion',
  'animateColor',
  'set',
  'handler',
  'switch',
  'foreignObject',
  'filter',
  'mask',
  'pattern',
  'marker',
  'symbol',
  'textPath',
]);

const OSI_SVG_ATTRIBUTES = new Set([
  'viewBox',
  'preserveAspectRatio',
  'width',
  'height',
  'x',
  'y',
  'dx',
  'dy',
  'x1',
  'y1',
  'x2',
  'y2',
  'cx',
  'cy',
  'r',
  'rx',
  'ry',
  'fx',
  'fy',
  'fr',
  'points',
  'd',
  'transform',
  'fill',
  'opacity',
  'stroke',
  'stroke-width',
  'stroke-opacity',
  'fill-opacity',
  'fill-rule',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-miterlimit',
  'stroke-dasharray',
  'stroke-dashoffset',
  'font-size',
  'font-family',
  'font-style',
  'font-weight',
  'font-stretch',
  'font-variant',
  'text-anchor',
  'dominant-baseline',
  'alignment-baseline',
  'baseline-shift',
  'letter-spacing',
  'word-spacing',
  'text-decoration',
  'textLength',
  'lengthAdjust',
  'rotate',
  'writing-mode',
  'offset',
  'stop-color',
  'stop-opacity',
  'gradientUnits',
  'gradientTransform',
  'spreadMethod',
  'clip-path',
  'clip-rule',
  'clipPathUnits',
  'color',
  'display',
  'visibility',
  'overflow',
  'paint-order',
  'vector-effect',
  'shape-rendering',
  'text-rendering',
  'image-rendering',
]);

const OSI_SVG_CSS_ONLY = new Set([
  'font',
  'line-height',
  'white-space',
  'mix-blend-mode',
  'isolation',
  'font-variant-numeric',
  'font-feature-settings',
  'font-kerning',
  'text-transform',
  'background',
  'background-color',
]);

const OSI_SVG_HARMLESS_ATTRS = new Set([
  'id',
  'class',
  'role',
  'version',
  'baseProfile',
  'lang',
  'tabindex',
  'focusable',
  'cursor',
  'pointer-events',
  'user-select',
  'transition',
  'enable-background',
  'zoomAndPan',
  'contentScriptType',
  'contentStyleType',
  'shape-inside',
  'stroke-dashadjust',
]);

interface SvgAstAttr {
  name: string;
  prefix: string;
  localName: string;
  namespace?: string;
  value: string;
}

interface SvgAstText {
  kind: 'text';
  value: string;
}

interface SvgAstElement {
  kind: 'element';
  tag: string;
  prefix: string;
  localName: string;
  namespace?: string;
  attrs: SvgAstAttr[];
  children: Array<SvgAstElement | SvgAstText>;
}

/** Exact match for `osi-core/src/svg_firewall.rs::escape` (does NOT convert `'` to `&apos;`). */
function escapeOsiSvg(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** XML 1.0 Fifth Edition `Char` production matching Rust `roxmltree`. */
function isValidXml10CodePoint(cp: number): boolean {
  return (
    cp === 0x09 ||
    cp === 0x0a ||
    cp === 0x0d ||
    (cp >= 0x20 && cp <= 0xd7ff) ||
    (cp >= 0xe000 && cp <= 0xfffd) ||
    (cp >= 0x10000 && cp <= 0x10ffff)
  );
}

function assertValidXml10Text(str: string, context: string): void {
  for (let i = 0; i < str.length; i += 1) {
    const c = str.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      const low = i + 1 < str.length ? str.charCodeAt(i + 1) : 0;
      if (low < 0xdc00 || low > 0xdfff) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG ${context} contains unpaired UTF-16 high surrogate.`,
        );
      }
      const cp = 0x10000 + ((c - 0xd800) << 10) + (low - 0xdc00);
      if (!isValidXml10CodePoint(cp)) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG ${context} contains illegal XML 1.0 character U+${cp.toString(16).toUpperCase()}.`,
        );
      }
      i += 1;
    } else if (c >= 0xdc00 && c <= 0xdfff) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG ${context} contains unpaired UTF-16 low surrogate.`,
      );
    } else if (!isValidXml10CodePoint(c)) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG ${context} contains illegal XML 1.0 control/non-character U+${c.toString(16).padStart(4, '0').toUpperCase()}.`,
      );
    }
  }
}

function unescapeXmlEntities(raw: string): string {
  // Reject ANY bare/unescaped '&' or invalid XML entity reference (matching Rust roxmltree)
  let out = '';
  let last = 0;
  let amp = raw.indexOf('&', last);
  while (amp >= 0) {
    out += raw.slice(last, amp);
    const semi = raw.indexOf(';', amp + 1);
    if (semi < 0) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG contains bare unescaped "&" without terminating ";".',
      );
    }
    const token = raw.slice(amp + 1, semi);
    if (token.startsWith('#x') || token.startsWith('#X')) {
      const hex = token.slice(2);
      if (!/^[0-9a-fA-F]{1,6}$/.test(hex)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML hex character reference &${token};`);
      }
      const cp = Number.parseInt(hex, 16);
      if (!Number.isFinite(cp) || !isValidXml10CodePoint(cp)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML 1.0 hex character reference &${token};`);
      }
      out += String.fromCodePoint(cp);
    } else if (token.startsWith('#')) {
      const dec = token.slice(1);
      if (!/^\d{1,8}$/.test(dec)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML numeric character reference &${token};`);
      }
      const cp = Number.parseInt(dec, 10);
      if (!Number.isFinite(cp) || !isValidXml10CodePoint(cp)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML 1.0 numeric character reference &${token};`);
      }
      out += String.fromCodePoint(cp);
    } else if (token === 'amp') {
      out += '&';
    } else if (token === 'lt') {
      out += '<';
    } else if (token === 'gt') {
      out += '>';
    } else if (token === 'quot') {
      out += '"';
    } else if (token === 'apos') {
      out += "'";
    } else {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG contains bare "&" or unsupported XML entity "&${token};".`,
      );
    }
    last = semi + 1;
    amp = raw.indexOf('&', last);
  }
  out += raw.slice(last);
  return out;
}

function splitQName(qname: string): { prefix: string; localName: string } {
  const colon = qname.indexOf(':');
  if (colon < 0) return { prefix: '', localName: qname };
  return { prefix: qname.slice(0, colon), localName: qname.slice(colon + 1) };
}

function parseSvgXmlAst(svg: string): SvgAstElement {
  assertValidXml10Text(svg, 'document');
  if (svg.includes('<!ENTITY') || svg.includes('<!ATTLIST') || svg.includes('<!ELEMENT')) {
    throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG contains forbidden XML DTD ENTITY/ELEMENT declaration.');
  }

  const len = svg.length;
  let pos = 0;
  let nodeCount = 0;

  const skipWs = () => {
    while (pos < len && (svg[pos] === ' ' || svg[pos] === '\t' || svg[pos] === '\n' || svg[pos] === '\r')) {
      pos += 1;
    }
  };

  const skipDoctype = () => {
    pos += 9; // '<!DOCTYPE'
    let bracketDepth = 0;
    while (pos < len) {
      const ch = svg[pos]!;
      if (ch === '[' || ch === '<') {
        if (ch === '<') {
          throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG DOCTYPE internal subset markup is forbidden.');
        }
        bracketDepth += 1;
        pos += 1;
      } else if (ch === ']') {
        if (bracketDepth > 0) bracketDepth -= 1;
        pos += 1;
      } else if (ch === '"' || ch === "'") {
        pos += 1;
        const endQ = svg.indexOf(ch, pos);
        if (endQ < 0) throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated quote in DOCTYPE.');
        pos = endQ + 1;
      } else if (ch === '>' && bracketDepth === 0) {
        pos += 1;
        return;
      } else {
        pos += 1;
      }
    }
    throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated DOCTYPE declaration.');
  };

  // Optional leading XML declaration `<?xml ...?>`, comments, and inert bare DOCTYPE
  let sawXmlDecl = false;
  while (pos < len) {
    skipWs();
    if (svg.startsWith('<?xml', pos) && (pos + 5 < len && /[\s?]/.test(svg[pos + 5]!))) {
      if (sawXmlDecl) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Duplicate XML declaration in SVG.');
      }
      sawXmlDecl = true;
      const endDecl = svg.indexOf('?>', pos + 5);
      if (endDecl < 0) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated XML declaration.');
      }
      pos = endDecl + 2;
    } else if (svg.startsWith('<?', pos)) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG contains forbidden XML processing instruction.');
    } else if (svg.startsWith('<!--', pos)) {
      const endComment = svg.indexOf('-->', pos + 4);
      if (endComment < 0) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated XML comment.');
      }
      pos = endComment + 3;
    } else if (
      svg.slice(pos, pos + 9).toUpperCase() === '<!DOCTYPE' &&
      (pos + 9 < len && /[\s>]/.test(svg[pos + 9]!))
    ) {
      skipDoctype();
    } else {
      break;
    }
  }

  const readName = (): string => {
    const start = pos;
    while (pos < len && !/[\s/>=<"'?]/.test(svg[pos]!)) {
      pos += 1;
    }
    return svg.slice(start, pos);
  };

  const parseOpeningTag = (
    parentNs: ReadonlyMap<string, string>,
  ): { elem: SvgAstElement; selfClosing: boolean; nsMap: Map<string, string> } => {
    if (svg[pos] !== '<') {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Expected '<' at byte offset ${pos}.`);
    }
    pos += 1;
    const tag = readName();
    if (!tag || !/^[A-Za-z_][A-Za-z0-9_.:-]*$/.test(tag)) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML element name "${tag}".`);
    }
    nodeCount += 1;
    if (nodeCount > MAX_SVG_NODES) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG exceeds 500,000 XML node limit.');
    }
    const { prefix, localName } = splitQName(tag);
    if (prefix === 'xmlns' || localName.includes(':')) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML qualified name <${tag}>.`);
    }
    const rawAttrs: Array<{ name: string; prefix: string; localName: string; value: string }> = [];
    const seenAttrs = new Set<string>();
    let selfClosing = false;
    let closed = false;

    while (pos < len) {
      skipWs();
      if (svg.startsWith('/>', pos)) {
        pos += 2;
        selfClosing = true;
        closed = true;
        break;
      }
      if (svg[pos] === '>') {
        pos += 1;
        closed = true;
        break;
      }
      const attrName = readName();
      if (!attrName || !/^[A-Za-z_][A-Za-z0-9_.:-]*$/.test(attrName)) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `Invalid attribute syntax inside <${tag}> at offset ${pos}.`,
        );
      }
      if (seenAttrs.has(attrName)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Duplicate XML attribute "${attrName}" on <${tag}>.`);
      }
      seenAttrs.add(attrName);
      skipWs();
      if (svg[pos] !== '=') {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Attribute "${attrName}" on <${tag}> is missing '='.`);
      }
      pos += 1;
      skipWs();
      const quote = svg[pos];
      if (quote !== '"' && quote !== "'") {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Attribute "${attrName}" on <${tag}> must be quoted.`);
      }
      pos += 1;
      const valStart = pos;
      const valEnd = svg.indexOf(quote, valStart);
      if (valEnd < 0) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Unterminated attribute "${attrName}" on <${tag}>.`);
      }
      const rawVal = svg.slice(valStart, valEnd);
      if (rawVal.includes('<')) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Unescaped '<' inside attribute "${attrName}".`);
      }
      // XML 1.0 attribute value whitespace normalization (\r\n, \r, \n, \t -> space)
      const normVal = unescapeXmlEntities(rawVal.replace(/\r\n|\r|\n|\t/g, ' '));
      pos = valEnd + 1;
      const parts = splitQName(attrName);
      if (parts.localName.includes(':')) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Invalid XML attribute QName "${attrName}".`);
      }
      rawAttrs.push({
        name: attrName,
        prefix: parts.prefix,
        localName: parts.localName,
        value: normVal,
      });
    }

    if (!closed) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Unterminated opening tag <${tag}>.`);
    }

    // Resolve scoped XML Namespaces 1.0 bindings matching Rust roxmltree
    const nsMap = new Map<string, string>(parentNs);
    for (const a of rawAttrs) {
      if (a.name === 'xmlns') {
        if (a.value === '') {
          nsMap.delete('');
        } else {
          nsMap.set('', a.value);
        }
      } else if (a.prefix === 'xmlns') {
        if (a.localName === '' || a.value === '') {
          throw new OsiHandoffError(
            'HANDOFF_SVG_FIREWALL',
            `Invalid XML namespace declaration "${a.name}" on <${tag}>.`,
          );
        }
        nsMap.set(a.localName, a.value);
      }
    }

    let elemNs: string | undefined;
    if (prefix === '') {
      elemNs = nsMap.get('');
    } else {
      elemNs = nsMap.get(prefix);
      if (elemNs === undefined) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `Undeclared XML namespace prefix "${prefix}" on <${tag}>.`,
        );
      }
    }

    const attrs: SvgAstAttr[] = [];
    for (const a of rawAttrs) {
      if (a.name === 'xmlns' || a.prefix === 'xmlns') {
        attrs.push({ ...a, namespace: undefined });
        continue;
      }
      let attrNs: string | undefined;
      if (a.prefix !== '') {
        attrNs = nsMap.get(a.prefix);
        if (attrNs === undefined) {
          throw new OsiHandoffError(
            'HANDOFF_SVG_FIREWALL',
            `Undeclared XML namespace prefix "${a.prefix}" on attribute "${a.name}".`,
          );
        }
      }
      attrs.push({ ...a, namespace: attrNs });
    }

    return {
      elem: {
        kind: 'element',
        tag,
        prefix,
        localName,
        namespace: elemNs,
        attrs,
        children: [],
      },
      selfClosing,
      nsMap,
    };
  };

  if (pos >= len || svg[pos] !== '<') {
    throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Empty or non-XML SVG document.');
  }

  const initialNs = new Map<string, string>([['xml', XML_NS]]);
  const rootOpen = parseOpeningTag(initialNs);
  let rootElem = rootOpen.elem;

  if (!rootOpen.selfClosing) {
    const stack: Array<{ elem: SvgAstElement; nsMap: Map<string, string> }> = [
      { elem: rootElem, nsMap: rootOpen.nsMap },
    ];
    while (stack.length > 0) {
      if (stack.length > MAX_SVG_DEPTH + 1) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `SVG nesting exceeds maximum depth (${MAX_SVG_DEPTH}).`);
      }
      if (pos >= len) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `Unclosed XML element <${stack[stack.length - 1]!.elem.tag}>.`,
        );
      }
      const topFrame = stack[stack.length - 1]!;
      const top = topFrame.elem;
      if (svg.startsWith('</', pos)) {
        pos += 2;
        const closeName = readName();
        skipWs();
        if (pos >= len || svg[pos] !== '>') {
          throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `Malformed closing tag </${closeName}>.`);
        }
        pos += 1;
        if (closeName !== top.tag) {
          throw new OsiHandoffError(
            'HANDOFF_SVG_FIREWALL',
            `Mismatched closing tag </${closeName}> for <${top.tag}>.`,
          );
        }
        stack.pop();
        if (stack.length === 0) {
          rootElem = top;
          break;
        }
      } else if (svg.startsWith('<!--', pos)) {
        const endC = svg.indexOf('-->', pos + 4);
        if (endC < 0) throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated XML comment.');
        pos = endC + 3;
      } else if (svg.startsWith('<![CDATA[', pos)) {
        const endCd = svg.indexOf(']]>', pos + 9);
        if (endCd < 0) throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated CDATA section.');
        const cdText = svg.slice(pos + 9, endCd).replace(/\r\n|\r/g, '\n');
        if (cdText.length > 0) {
          top.children.push({ kind: 'text', value: cdText });
        }
        pos = endCd + 3;
      } else if (svg.startsWith('<?', pos)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG contains forbidden XML processing instruction.');
      } else if (svg.startsWith('<!', pos)) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG contains forbidden XML declaration inside body.');
      } else if (svg[pos] === '<') {
        const childOpen = parseOpeningTag(topFrame.nsMap);
        top.children.push(childOpen.elem);
        if (!childOpen.selfClosing) {
          stack.push({ elem: childOpen.elem, nsMap: childOpen.nsMap });
        }
      } else {
        const nextLt = svg.indexOf('<', pos);
        const endText = nextLt < 0 ? len : nextLt;
        const rawText = svg.slice(pos, endText);
        if (rawText.includes(']]>')) {
          throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Illegal "]]>" sequence in XML text node.');
        }
        const decoded = unescapeXmlEntities(rawText.replace(/\r\n|\r/g, '\n'));
        if (decoded.length > 0) {
          top.children.push({ kind: 'text', value: decoded });
        }
        pos = endText;
      }
    }
  }

  // Trailing whitespace and comments only
  while (pos < len) {
    skipWs();
    if (pos >= len) break;
    if (svg.startsWith('<!--', pos)) {
      const endC = svg.indexOf('-->', pos + 4);
      if (endC < 0) throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unterminated trailing XML comment.');
      pos = endC + 3;
    } else {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Unexpected trailing content after root </svg>.');
    }
  }

  return rootElem;
}

function isOsiLocalId(id: string): boolean {
  return id.length > 0 && /^[A-Za-z0-9_.-]+$/.test(id);
}

function isOsiHarmlessAttr(name: string, value: string): boolean {
  return (
    OSI_SVG_HARMLESS_ATTRS.has(name) ||
    name.startsWith('data-') ||
    name.startsWith('aria-') ||
    name.startsWith('-') ||
    ((name === 'filter' || name === 'mask' || name === 'marker' || name.startsWith('marker-')) &&
      value === 'none')
  );
}

const OSI_PAINT_URL_RE = /^url\(#([A-Za-z0-9_.-]+)\)( none)?$/;
const OSI_COLOR_FN_RE = /^(rgba?|hsla?)\([0-9 ,.%]+\)$/;
const OSI_NUMERIC_GEOM_ATTRS = new Set([
  'viewBox',
  'width',
  'height',
  'x',
  'y',
  'dx',
  'dy',
  'x1',
  'y1',
  'x2',
  'y2',
  'cx',
  'cy',
  'r',
  'rx',
  'ry',
  'fx',
  'fy',
  'fr',
  'points',
  'd',
  'opacity',
  'stroke-width',
  'stroke-opacity',
  'fill-opacity',
  'stroke-miterlimit',
  'stroke-dashoffset',
  'font-size',
  'textLength',
  'rotate',
  'offset',
  'stop-opacity',
]);

function isOsiSafeValue(name: string, value: string): boolean {
  if (
    /[\\:;@!<{}]/.test(value) ||
    CONTROL_CHAR_RE.test(value) ||
    value.includes('/*') ||
    (value.includes('/') && name !== 'font') ||
    (value.split('"').length - 1) % 2 !== 0 ||
    (value.split("'").length - 1) % 2 !== 0
  ) {
    return false;
  }
  if (OSI_NUMERIC_GEOM_ATTRS.has(name) && /\b(?:NaN|Infinity)\b/i.test(value)) {
    return false;
  }
  if (OSI_PAINT_URL_RE.test(value)) {
    return name === 'fill' || name === 'stroke' || name === 'clip-path';
  }
  const lower = value.toLowerCase();
  if (lower.includes('url') || lower.includes('expression')) {
    return false;
  }
  return (
    (!value.includes('(') && !value.includes(')')) ||
    name === 'transform' ||
    name === 'gradientTransform' ||
    OSI_COLOR_FN_RE.test(lower)
  );
}

function parseOsiDeclarations(css: string): string[] {
  const kept: string[] = [];
  for (const rawItem of css.split(';')) {
    const item = rawItem.trim();
    if (!item) continue;
    const colon = item.indexOf(':');
    if (colon < 0) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Malformed CSS declaration in SVG style.');
    }
    const name = item.slice(0, colon).trim().toLowerCase();
    const value = item
      .slice(colon + 1)
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .join(' ');
    if ((OSI_SVG_ATTRIBUTES.has(name) || OSI_SVG_CSS_ONLY.has(name)) && isOsiSafeValue(name, value)) {
      kept.push(`${name}: ${value}`);
    } else if (!isOsiHarmlessAttr(name, value)) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `Unsupported or unsafe CSS property "${name}" in SVG style.`,
      );
    }
  }
  return kept;
}

interface OsiCssRule {
  selector: string;
  specificity: number;
  css: string[];
}

function parseOsiStylesheet(css: string, rules: OsiCssRule[]): void {
  const simpleRe = /^(\*|[.#]?[A-Za-z][A-Za-z0-9_-]{0,127})$/;
  const len = css.length;
  let pos = 0;
  while (pos < len) {
    while (pos < len && (css[pos] === ' ' || css[pos] === '\t' || css[pos] === '\n' || css[pos] === '\r')) {
      pos += 1;
    }
    if (pos >= len) break;
    const openBrace = css.indexOf('{', pos);
    const closeBrace = openBrace >= 0 ? css.indexOf('}', openBrace + 1) : -1;
    if (openBrace < 0 || closeBrace < 0) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG <style> contains @-rules or unparseable CSS rejected by osi-core SVG firewall.',
      );
    }
    const selectorGroup = css.slice(pos, openBrace);
    if (selectorGroup.includes('}')) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG <style> contains unbalanced closing brace before selector block.',
      );
    }
    const bodyText = css.slice(openBrace + 1, closeBrace);
    if (bodyText.includes('{')) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG <style> contains nested CSS blocks (@media/@keyframes) rejected by osi-core SVG firewall.',
      );
    }
    const body = parseOsiDeclarations(bodyText);
    for (const rawSel of selectorGroup.split(',')) {
      const selector = rawSel.trim();
      if (!simpleRe.test(selector)) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `Unsupported complex CSS selector "${selector}" in SVG <style>.`,
        );
      }
      const specificity =
        selector[0] === '*' ? 0 : selector[0] === '.' ? 2 : selector[0] === '#' ? 3 : 1;
      rules.push({ selector, specificity, css: [...body] });
    }
    pos = closeBrace + 1;
  }
}

function getAttrValue(
  elem: SvgAstElement,
  localName: string,
  namespace?: string,
): string | undefined {
  for (const a of elem.attrs) {
    if (a.name === 'xmlns' || a.prefix === 'xmlns') continue;
    if (a.namespace === namespace && a.localName === localName) return a.value;
  }
  return undefined;
}

function matchesCssRule(rule: OsiCssRule, elem: SvgAstElement): boolean {
  if (rule.specificity === 0) return true;
  if (rule.specificity === 2) {
    const cls = getAttrValue(elem, 'class') ?? '';
    return cls.split(/\s+/).includes(rule.selector.slice(1));
  }
  if (rule.specificity === 3) {
    return getAttrValue(elem, 'id') === rule.selector.slice(1);
  }
  return elem.localName === rule.selector;
}

const B64_TABLE = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

function decodeBase64Std(input: string): Uint8Array | null {
  if (input.length === 0 || input.length % 4 !== 0) return null;
  const val = (c: number): number => {
    if (c >= 65 && c <= 90) return c - 65;
    if (c >= 97 && c <= 122) return c - 97 + 26;
    if (c >= 48 && c <= 57) return c - 48 + 52;
    if (c === 43) return 62;
    if (c === 47) return 63;
    return -1;
  };
  const out: number[] = [];
  const chunks = input.length / 4;
  for (let idx = 0; idx < chunks; idx += 1) {
    const isLast = idx + 1 === chunks;
    const off = idx * 4;
    const a = val(input.charCodeAt(off));
    const b = val(input.charCodeAt(off + 1));
    if (a < 0 || b < 0) return null;
    out.push((a << 2) | (b >> 4));
    const c2 = input.charCodeAt(off + 2);
    const c3 = input.charCodeAt(off + 3);
    if (c2 === 61) {
      if (!isLast || c3 !== 61) return null;
      break;
    }
    const c = val(c2);
    if (c < 0) return null;
    out.push(((b & 0x0f) << 4) | (c >> 2));
    if (c3 === 61) {
      if (!isLast) return null;
      break;
    }
    const d = val(c3);
    if (d < 0) return null;
    out.push(((c & 0x03) << 6) | d);
  }
  return Uint8Array.from(out);
}

function encodeBase64Std(bytes: Uint8Array): string {
  const parts: string[] = [];
  for (let i = 0; i < bytes.byteLength; i += 3) {
    const b0 = bytes[i]!;
    const has1 = i + 1 < bytes.byteLength;
    const has2 = i + 2 < bytes.byteLength;
    const b1 = has1 ? bytes[i + 1]! : 0;
    const b2 = has2 ? bytes[i + 2]! : 0;
    parts.push(
      B64_TABLE[b0 >> 2]!,
      B64_TABLE[((b0 & 0x03) << 4) | (b1 >> 4)]!,
      has1 ? B64_TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)]! : '=',
      has2 ? B64_TABLE[b2 & 0x3f]! : '=',
    );
  }
  return parts.join('');
}

const PNG_CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function pngCrc32(bytes: Uint8Array, start: number, end: number): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i += 1) {
    c = PNG_CRC32_TABLE[(c ^ bytes[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function sanitizePngBytes(bytes: Uint8Array): Uint8Array | null {
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (bytes.byteLength > 16 * 1024 * 1024 || bytes.byteLength < 33) return null;
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== sig[i]) return null;
  }
  const kept = new Set([
    'IHDR',
    'PLTE',
    'tRNS',
    'gAMA',
    'cHRM',
    'sRGB',
    'sBIT',
    'bKGD',
    'pHYs',
    'IDAT',
    'IEND',
  ]);
  const chunks: Uint8Array[] = [bytes.subarray(0, 8)];
  let total = 8;
  let pos = 8;
  let first = true;
  let sawIdat = false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  while (pos < bytes.byteLength) {
    if (pos + 12 > bytes.byteLength) return null;
    const len = dv.getUint32(pos, false);
    const end = pos + 12 + len;
    if (end > bytes.byteLength) return null;
    const kind = String.fromCharCode(
      bytes[pos + 4]!,
      bytes[pos + 5]!,
      bytes[pos + 6]!,
      bytes[pos + 7]!,
    );
    // Verify PNG chunk CRC-32 over chunk type + data (matching rust png::Decoder)
    const declaredCrc = dv.getUint32(pos + 8 + len, false);
    const actualCrc = pngCrc32(bytes, pos + 4, pos + 8 + len);
    if (declaredCrc !== actualCrc) return null;

    // Reject APNG animation chunks matching osi-core
    if (kind === 'acTL' || kind === 'fcTL' || kind === 'fdAT') return null;
    if (first) {
      if (kind !== 'IHDR' || len !== 13) return null;
      const w = dv.getUint32(pos + 8, false);
      const h = dv.getUint32(pos + 12, false);
      const bitDepth = bytes[pos + 16]!;
      const colorType = bytes[pos + 17]!;
      const channels =
        colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 3 ? 1 : colorType === 4 ? 2 : colorType === 6 ? 4 : 0;
      if (w === 0 || h === 0 || w > 65535 || h > 65535 || channels === 0) return null;
      const bytesPerRow = Math.ceil((w * channels * bitDepth) / 8) + 1;
      if (bytesPerRow * h > 32 * 1024 * 1024) return null;
      first = false;
    } else if (kind === 'IHDR') {
      return null;
    }
    if (kind === 'IDAT' && len > 0) sawIdat = true;
    if (kept.has(kind)) {
      const slice = bytes.subarray(pos, end);
      chunks.push(slice);
      total += slice.byteLength;
    }
    pos = end;
    if (kind === 'IEND') {
      if (len !== 0 || !sawIdat || pos !== bytes.byteLength) return null;
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    }
  }
  return null;
}

/** Exact port of `osi-core/src/svg_firewall.rs::sanitize_jpeg_bytes`. */
function sanitizeJpegBytes(bytes: Uint8Array): Uint8Array | null {
  if (bytes.byteLength > 16 * 1024 * 1024 || bytes.byteLength < 4) return null;
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;

  const chunks: Uint8Array[] = [new Uint8Array([0xff, 0xd8])];
  let total = 2;
  const pushBytes = (arr: Uint8Array) => {
    chunks.push(arr);
    total += arr.byteLength;
  };
  let pos = 2;
  let sawSof = false;
  let sawSos = false;

  while (pos < bytes.byteLength) {
    if (bytes[pos] !== 0xff) return null;
    while (pos < bytes.byteLength && bytes[pos] === 0xff) {
      pos += 1;
    }
    if (pos >= bytes.byteLength) return null;
    const marker = bytes[pos]!;
    pos += 1;
    if (marker === 0x00 || marker === 0xd8) return null;
    if (marker === 0xd9) {
      if (!sawSof || !sawSos || pos !== bytes.byteLength) return null;
      pushBytes(new Uint8Array([0xff, 0xd9]));
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    }
    if ((marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      pushBytes(new Uint8Array([0xff, marker]));
      continue;
    }
    if (pos + 2 > bytes.byteLength) return null;
    const segLen = (bytes[pos]! << 8) | bytes[pos + 1]!;
    if (segLen < 2 || pos + segLen > bytes.byteLength) return null;
    const segData = bytes.subarray(pos + 2, pos + segLen);
    if (
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf)
    ) {
      sawSof = true;
    }

    if (marker === 0xfe || (marker >= 0xe1 && marker <= 0xef)) {
      // Strip comment and APP1..APP15 (EXIF, XMP, IPTC, ICC, vendor metadata) segments.
      pos += segLen;
    } else if (marker === 0xe0) {
      // Keep only a clean 14-byte JFIF density header (with 0x0 thumbnail).
      if (
        segData.byteLength >= 14 &&
        segData[0] === 0x4a &&
        segData[1] === 0x46 &&
        segData[2] === 0x49 &&
        segData[3] === 0x46 &&
        segData[4] === 0x00
      ) {
        const jfif = new Uint8Array(18);
        jfif.set([0xff, 0xe0, 0x00, 0x10], 0);
        jfif.set(segData.subarray(0, 12), 4);
        jfif[16] = 0x00;
        jfif[17] = 0x00;
        pushBytes(jfif);
      }
      pos += segLen;
    } else if (marker === 0xda) {
      sawSos = true;
      pushBytes(new Uint8Array([0xff, marker]));
      pushBytes(bytes.subarray(pos, pos + segLen));
      pos += segLen;
      const scanStart = pos;
      while (pos < bytes.byteLength) {
        if (bytes[pos] !== 0xff) {
          pos += 1;
          continue;
        }
        const ffPos = pos;
        let look = pos + 1;
        while (look < bytes.byteLength && bytes[look] === 0xff) {
          look += 1;
        }
        if (look >= bytes.byteLength) return null;
        const nextMarker = bytes[look]!;
        if (nextMarker === 0x00 || (nextMarker >= 0xd0 && nextMarker <= 0xd7)) {
          pos = look + 1;
        } else {
          pos = ffPos;
          break;
        }
      }
      pushBytes(bytes.subarray(scanStart, pos));
    } else {
      pushBytes(new Uint8Array([0xff, marker]));
      pushBytes(bytes.subarray(pos, pos + segLen));
      pos += segLen;
    }
  }
  return null;
}

function sanitizeRasterDataUri(uri: string): string {
  const compact = uri.replace(/[ \t\r\n]+/g, '');
  if (compact.startsWith('data:image/png;base64,')) {
    const raw = decodeBase64Std(compact.slice('data:image/png;base64,'.length));
    const clean = raw ? sanitizePngBytes(raw) : null;
    if (!clean) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG <image> PNG data URI is malformed, animated, or exceeds 16 MiB.',
      );
    }
    return `data:image/png;base64,${encodeBase64Std(clean)}`;
  }
  if (compact.startsWith('data:image/jpeg;base64,')) {
    const raw = decodeBase64Std(compact.slice('data:image/jpeg;base64,'.length));
    const clean = raw ? sanitizeJpegBytes(raw) : null;
    if (!clean) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        'SVG <image> JPEG data URI is malformed or exceeds 16 MiB.',
      );
    }
    return `data:image/jpeg;base64,${encodeBase64Std(clean)}`;
  }
  throw new OsiHandoffError(
    'HANDOFF_SVG_FIREWALL',
    'SVG <image> href is forbidden or unsupported (osi.panel.svg/1 forbids raster <image> tags and external URLs).',
  );
}

export interface SanitizedOsiSvgResult {
  cleanSvg: string;
  rawSha256: string;
  cleanSha256: string;
  hasRaster: boolean;
}

/**
 * Validate and canonicalize an SVG document using the exact `osi-core::sanitize_svg` +
 * `osi-core::checked_svg` rules:
 * - Strictly refuses `<script>`, `<filter>`, `<foreignObject>`, `<switch>`, `<mask>`,
 *   `<pattern>`, `<marker>`, `<symbol>`, `<textPath>`, animations, `on*` event handlers,
 *   external URLs, `<!ENTITY`, XML processing instructions, and `<use>` cycles/bombs.
 * - Produces `cleanSvg` and `cleanSha256` matching `osi-core::sanitize_svg` byte-for-byte.
 */
export function sanitizeOsiSvg(svgInput: string | Uint8Array): SanitizedOsiSvgResult {
  const rawBytes =
    typeof svgInput === 'string' ? textEncoder.encode(svgInput) : svgInput;
  let svgText: string;
  try {
    svgText = typeof svgInput === 'string' ? svgInput : textDecoderFatal.decode(svgInput);
  } catch {
    throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'SVG payload is not valid UTF-8.');
  }

  const root = parseSvgXmlAst(svgText);
  if (root.localName !== 'svg' || (root.namespace !== undefined && root.namespace !== SVG_NS)) {
    throw new OsiHandoffError(
      'HANDOFF_SVG_FIREWALL',
      `SVG root element must be <svg> in "${SVG_NS}", received <${root.tag}>.`,
    );
  }

  const rules: OsiCssRule[] = [];
  const ids = new Map<string, SvgAstElement>();
  const duplicateIds = new Set<string>();
  const cleanImageUris = new WeakMap<SvgAstElement, string>();
  let hasRaster = false;

  const assertNoActivePayloadInDroppedSubtree = (subNode: SvgAstElement, depth: number): void => {
    if (depth > MAX_SVG_DEPTH) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `SVG exceeds maximum depth (${MAX_SVG_DEPTH}).`);
    }
    const lowerLocal = subNode.localName.toLowerCase();
    if (
      OSI_SVG_FORBIDDEN_ACTIVE_OR_UNSUPPORTED.has(subNode.localName) ||
      lowerLocal === 'script' ||
      lowerLocal === 'foreignobject' ||
      lowerLocal === 'filter' ||
      lowerLocal === 'iframe' ||
      lowerLocal === 'object' ||
      lowerLocal === 'embed' ||
      lowerLocal.startsWith('animate')
    ) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG contains forbidden element <${subNode.tag}>.`,
      );
    }
    for (const a of subNode.attrs) {
      if (a.name.toLowerCase().startsWith('on') || a.localName.toLowerCase().startsWith('on')) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG contains forbidden event handler attribute "${a.name}".`,
        );
      }
    }
    for (const ch of subNode.children) {
      if (ch.kind === 'element') {
        assertNoActivePayloadInDroppedSubtree(ch, depth + 1);
      }
    }
  };

  const inspectSubtree = (node: SvgAstElement, depth: number): void => {
    if (depth > MAX_SVG_DEPTH) {
      throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `SVG exceeds maximum depth (${MAX_SVG_DEPTH}).`);
    }

    // Non-SVG namespace elements: recursively refuse active/unsupported elements or event handlers, skip inert editor metadata
    if (node.namespace !== undefined && node.namespace !== SVG_NS) {
      assertNoActivePayloadInDroppedSubtree(node, depth);
      return;
    }

    const tag = node.localName;
    if (
      OSI_SVG_FORBIDDEN_ACTIVE_OR_UNSUPPORTED.has(tag) ||
      tag.toLowerCase() === 'script' ||
      tag.toLowerCase() === 'foreignobject' ||
      tag.toLowerCase() === 'filter'
    ) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG contains forbidden or unsupported element <${node.tag}>.`,
      );
    }

    if (OSI_SVG_NON_VISUAL_INERT.has(tag)) {
      assertNoActivePayloadInDroppedSubtree(node, depth);
      if (tag === 'style') {
        const cssText = node.children
          .filter((c): c is SvgAstText => c.kind === 'text')
          .map((c) => c.value)
          .join('');
        if (cssText.length > 0) {
          parseOsiStylesheet(cssText, rules);
        }
      }
      return;
    }

    if (tag !== 'a' && !OSI_SVG_ELEMENTS.has(tag)) {
      throw new OsiHandoffError(
        'HANDOFF_SVG_FIREWALL',
        `SVG contains unknown or unsupported element <${node.tag}>.`,
      );
    }

    for (const a of node.attrs) {
      const lowerFull = a.name.toLowerCase();
      const lowerLocal = a.localName.toLowerCase();
      if (lowerFull.startsWith('on') || lowerLocal.startsWith('on')) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG contains forbidden inline event handler "${a.name}".`,
        );
      }
      if (a.name === 'xmlns' || a.prefix === 'xmlns') {
        continue;
      }
      if (a.namespace !== undefined) {
        if (a.namespace === XML_NS && a.localName === 'space' && a.value === 'preserve') {
          continue;
        }
        if (a.namespace === XLINK_NS && a.localName === 'href') {
          if (tag !== 'use' && tag !== 'image' && tag !== 'a') {
            throw new OsiHandoffError(
              'HANDOFF_SVG_FIREWALL',
              `xlink:href is not permitted on <${tag}>.`,
            );
          }
          continue;
        }
        continue;
      }

      if (a.name === 'href') {
        if (tag !== 'use' && tag !== 'image' && tag !== 'a') {
          throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', `href is not permitted on <${tag}>.`);
        }
        continue;
      }
      if (a.name === 'style') {
        parseOsiDeclarations(a.value);
        continue;
      }
      if ((a.name === 'id' && isOsiLocalId(a.value)) || (OSI_SVG_ATTRIBUTES.has(a.name) && isOsiSafeValue(a.name, a.value))) {
        continue;
      }
      if (!isOsiHarmlessAttr(a.name, a.value)) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `Attribute "${a.name}" with value "${a.value}" on <${tag}> is rejected by osi-core SVG firewall.`,
        );
      }
    }

    if (tag === 'image') {
      const rawHref = getAttrValue(node, 'href') ?? getAttrValue(node, 'href', XLINK_NS) ?? '';
      cleanImageUris.set(node, sanitizeRasterDataUri(rawHref));
      hasRaster = true;
    }

    const idVal = getAttrValue(node, 'id');
    if (idVal !== undefined && isOsiLocalId(idVal)) {
      if (ids.has(idVal)) {
        duplicateIds.add(idVal);
      } else {
        ids.set(idVal, node);
      }
    }

    for (const child of node.children) {
      if (child.kind === 'element') {
        inspectSubtree(child, depth + 1);
      }
    }
  };

  inspectSubtree(root, 0);

  const sortedRules = rules
    .map((r, idx) => ({ r, idx }))
    .sort((a, b) => a.r.specificity - b.r.specificity || a.idx - b.idx)
    .map((x) => x.r);

  const countExpansion = (target: SvgAstElement): number => {
    let count = 0;
    const stack: SvgAstElement[] = [target];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      if (cur.localName === 'use') {
        return 0;
      }
      count += 1;
      for (const ch of cur.children) {
        if (ch.kind === 'element') stack.push(ch);
      }
    }
    return count;
  };

  const useCostCache = new WeakMap<SvgAstElement, number>();
  let totalUseNodes = 0;
  const out: string[] = [];

  const emit = (node: SvgAstElement, depth: number, parentLocalName?: string): void => {
    if (node.namespace !== undefined && node.namespace !== SVG_NS) return;
    const origTag = node.localName;
    if (OSI_SVG_NON_VISUAL_INERT.has(origTag)) return;

    const inText = parentLocalName === 'text' || parentLocalName === 'tspan';
    const name = origTag === 'a' ? (inText ? 'tspan' : 'g') : origTag;

    let resolvedHref: string | undefined;
    if (name === 'image') {
      resolvedHref = cleanImageUris.get(node);
      if (!resolvedHref) {
        throw new OsiHandoffError('HANDOFF_SVG_FIREWALL', 'Invalid <image> href.');
      }
    } else if (name === 'use') {
      const rawHref = getAttrValue(node, 'href') ?? getAttrValue(node, 'href', XLINK_NS) ?? '';
      const targetId = rawHref.startsWith('#') ? rawHref.slice(1) : '';
      if (!isOsiLocalId(targetId) || duplicateIds.has(targetId)) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG <use> href "${rawHref}" must reference a unique local "#id".`,
        );
      }
      const target = ids.get(targetId);
      if (!target || target === node) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG <use> target "#${targetId}" does not exist or references itself.`,
        );
      }
      let cost = useCostCache.get(target);
      if (cost === undefined) {
        cost = countExpansion(target);
        useCostCache.set(target, cost);
      }
      if (cost <= 0) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG <use> target "#${targetId}" nests another <use> (expansion bomb refused).`,
        );
      }
      totalUseNodes += cost;
      if (totalUseNodes > MAX_USE_EXPANSION_NODES) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          `SVG <use> expansion exceeds ${MAX_USE_EXPANSION_NODES} node limit.`,
        );
      }
      resolvedHref = rawHref;
    }

    out.push(`<${name}`);
    if (depth === 0) {
      out.push(` xmlns="${SVG_NS}" xmlns:xlink="${XLINK_NS}"`);
    }
    if (resolvedHref !== undefined) {
      out.push(` xlink:href="${resolvedHref}"`);
    }

    let inlineStyle = '';
    for (const a of node.attrs) {
      if (a.namespace === XML_NS && a.localName === 'space' && a.value === 'preserve') {
        out.push(' xml:space="preserve"');
        continue;
      }
      if (a.name === 'xmlns' || a.prefix === 'xmlns' || a.namespace !== undefined) {
        continue;
      }
      if (a.name === 'style') {
        inlineStyle = a.value;
      } else if (
        (a.name === 'id' && isOsiLocalId(a.value)) ||
        (OSI_SVG_ATTRIBUTES.has(a.name) && isOsiSafeValue(a.name, a.value))
      ) {
        out.push(` ${a.name}="${escapeOsiSvg(a.value)}"`);
      }
    }

    const css: string[] = [];
    for (const rule of sortedRules) {
      if (matchesCssRule(rule, node)) {
        css.push(...rule.css);
      }
    }
    if (inlineStyle.length > 0) {
      css.push(...parseOsiDeclarations(inlineStyle));
    }
    if (css.length > 0) {
      out.push(` style="${escapeOsiSvg(css.join('; '))}"`);
    }

    out.push('>');
    const keepText = name === 'text' || name === 'tspan';
    for (const child of node.children) {
      if (child.kind === 'element') {
        emit(child, depth + 1, origTag);
      } else if (keepText) {
        out.push(escapeOsiSvg(child.value));
      }
    }
    out.push(`</${name}>`);
  };

  emit(root, 0, undefined);
  const cleanSvg = out.join('');
  return {
    cleanSvg,
    rawSha256: sha256Hex(rawBytes),
    cleanSha256: sha256Hex(cleanSvg),
    hasRaster,
  };
}

// ===========================================================================
// `osi-handoff-v2` Strict Envelope Validator & RFC 8785 JCS Builder
// ===========================================================================

function assertPlainObject(val: unknown, label: string): Record<string, unknown> {
  if (val === null || typeof val !== 'object' || Array.isArray(val)) {
    throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', `${label} must be a plain JSON object.`);
  }
  const proto = Object.getPrototypeOf(val);
  if (proto !== null && proto !== Object.prototype) {
    throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', `${label} must be a plain JSON object.`);
  }
  return val as Record<string, unknown>;
}

function assertClosedKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  context: string,
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `Unknown property "${key}" in ${context} (additionalProperties: false).`,
      );
    }
  }
}

export function validateOsiHandoffV2Envelope(
  candidate: unknown,
  payloadBytes?: Uint8Array,
): OsiHandoffV2Envelope {
  const env = assertPlainObject(candidate, 'HandoffEnvelope');
  assertClosedKeys(env, ALLOWED_ENVELOPE_KEYS, 'HandoffEnvelope');

  // Verify RFC 8785 canonicalization succeeds (catches NaN, Infinity, lone surrogates anywhere)
  try {
    canonicalJson(env);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new OsiHandoffError(
      msg.includes('NaN') || msg.includes('Infinity') ? 'HANDOFF_NON_FINITE' : 'HANDOFF_INVALID_ENVELOPE',
      msg,
    );
  }

  if (env.schemaVersion !== OSI_HANDOFF_V2_SCHEMA_VERSION) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `schemaVersion must be "${OSI_HANDOFF_V2_SCHEMA_VERSION}", got ${JSON.stringify(env.schemaVersion)}.`,
    );
  }
  if (typeof env.handoffId !== 'string' || !UUID_LOWER_RE.test(env.handoffId)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `handoffId must be a lowercase canonical UUID, got ${JSON.stringify(env.handoffId)}.`,
    );
  }
  if (typeof env.fromApp !== 'string' || !APP_SLUG_RE.test(env.fromApp)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `fromApp must match ^[a-z0-9][a-z0-9-]{0,63}$, got ${JSON.stringify(env.fromApp)}.`,
    );
  }
  if (typeof env.toApp !== 'string' || !APP_SLUG_RE.test(env.toApp)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `toApp must match ^[a-z0-9][a-z0-9-]{0,63}$, got ${JSON.stringify(env.toApp)}.`,
    );
  }
  if (
    typeof env.payloadContract !== 'string' ||
    !(OSI_HANDOFF_V2_PAYLOAD_CONTRACTS as readonly string[]).includes(env.payloadContract)
  ) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `Unsupported payloadContract ${JSON.stringify(env.payloadContract)}.`,
    );
  }
  if (typeof env.mimeType !== 'string' || !isValidRfcMediaType(env.mimeType)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `Invalid RFC media type mimeType ${JSON.stringify(env.mimeType)}.`,
    );
  }
  if (
    typeof env.label !== 'string' ||
    env.label.length > 512 ||
    CONTROL_CHAR_RE.test(env.label) ||
    env.label.normalize('NFC') !== env.label
  ) {
    throw new OsiHandoffError(
      'HANDOFF_UNSAFE_PATH',
      'label must be an NFC-normalized string (<= 512 chars) with zero control characters.',
    );
  }
  if (typeof env.artifactId !== 'string' || !UUID_V7_LOWER_RE.test(env.artifactId)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `artifactId must be a lowercase RFC 9562 UUID v7, got ${JSON.stringify(env.artifactId)}.`,
    );
  }
  if (
    typeof env.fileName !== 'string' ||
    env.fileName.length === 0 ||
    env.fileName.length > 255 ||
    !FILE_NAME_RE.test(env.fileName) ||
    env.fileName.normalize('NFC') !== env.fileName ||
    env.fileName.endsWith(' ') ||
    env.fileName.endsWith('.') ||
    env.fileName.toLowerCase() === 'envelope.json' ||
    env.fileName.toLowerCase() === 'handoff.json'
  ) {
    throw new OsiHandoffError(
      'HANDOFF_UNSAFE_PATH',
      `Invalid or reserved handoff payload fileName ${JSON.stringify(env.fileName)}.`,
    );
  }
  if (
    typeof env.sizeBytes !== 'number' ||
    !Number.isInteger(env.sizeBytes) ||
    env.sizeBytes < 0 ||
    env.sizeBytes > MAX_OSI_HANDOFF_BYTES
  ) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `sizeBytes must be an integer in 0..${MAX_OSI_HANDOFF_BYTES}.`,
    );
  }
  if (typeof env.rawSha256 !== 'string' || !SHA256_LOWER_RE.test(env.rawSha256)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_DIGEST',
      `rawSha256 must be a lowercase 64-hex SHA-256 digest.`,
    );
  }
  if (typeof env.createdAtIso !== 'string' || !ISO_DATETIME_RE.test(env.createdAtIso)) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `createdAtIso must be an RFC 3339 date-time string, got ${JSON.stringify(env.createdAtIso)}.`,
    );
  }
  if (
    env.consumedAtIso !== undefined &&
    (typeof env.consumedAtIso !== 'string' || !ISO_DATETIME_RE.test(env.consumedAtIso))
  ) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      `consumedAtIso must be an RFC 3339 date-time string.`,
    );
  }

  // Provenance check
  const prov = assertPlainObject(env.provenance, 'provenance');
  assertClosedKeys(prov, ALLOWED_PROVENANCE_KEYS, 'provenance');
  if (typeof prov.sourceSha256 !== 'string' || !SHA256_LOWER_RE.test(prov.sourceSha256)) {
    throw new OsiHandoffError('HANDOFF_INVALID_DIGEST', 'provenance.sourceSha256 must be lowercase 64-hex SHA-256.');
  }
  if (
    !Array.isArray(prov.rawInputSha256s) ||
    prov.rawInputSha256s.some((h) => typeof h !== 'string' || !SHA256_LOWER_RE.test(h))
  ) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_DIGEST',
      'provenance.rawInputSha256s must be an array of lowercase 64-hex SHA-256 digests.',
    );
  }
  if (
    prov.reproScriptSha256 !== undefined &&
    (typeof prov.reproScriptSha256 !== 'string' || !SHA256_LOWER_RE.test(prov.reproScriptSha256))
  ) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_DIGEST',
      'provenance.reproScriptSha256 must be lowercase 64-hex SHA-256.',
    );
  }
  if (prov.runId !== undefined && (typeof prov.runId !== 'string' || prov.runId.length < 1)) {
    throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'provenance.runId must be a non-empty string.');
  }
  if (prov.designRef !== undefined && (typeof prov.designRef !== 'string' || prov.designRef.length < 1)) {
    throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'provenance.designRef must be a non-empty string.');
  }

  // Calibration check (`measured` | `bound` vs `refused`)
  if (env.calibration !== undefined) {
    const cal = assertPlainObject(env.calibration, 'calibration');
    assertClosedKeys(cal, ALLOWED_CALIBRATION_KEYS, 'calibration');
    if (cal.status !== 'measured' && cal.status !== 'bound' && cal.status !== 'refused') {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `calibration.status must be "measured", "bound", or "refused", got ${JSON.stringify(cal.status)}.`,
      );
    }
    if (cal.status === 'refused') {
      if (cal.umPerPx !== null) {
        throw new OsiHandoffError(
          'HANDOFF_INVALID_ENVELOPE',
          'calibration.umPerPx MUST be null when calibration.status is "refused".',
        );
      }
      if (cal.umPerExportedPx !== undefined) {
        throw new OsiHandoffError(
          'HANDOFF_INVALID_ENVELOPE',
          'calibration.umPerExportedPx MUST be omitted when calibration.status is "refused".',
        );
      }
    } else if (
      typeof cal.umPerPx !== 'number' ||
      !Number.isFinite(cal.umPerPx) ||
      cal.umPerPx <= 0
    ) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `calibration.umPerPx MUST be a positive finite number when calibration.status is "${cal.status}".`,
      );
    }
    if (
      cal.renderedWidthPx !== undefined &&
      (typeof cal.renderedWidthPx !== 'number' || !Number.isInteger(cal.renderedWidthPx) || cal.renderedWidthPx < 1)
    ) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'calibration.renderedWidthPx must be integer >= 1.');
    }
    if (
      cal.renderedHeightPx !== undefined &&
      (typeof cal.renderedHeightPx !== 'number' || !Number.isInteger(cal.renderedHeightPx) || cal.renderedHeightPx < 1)
    ) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'calibration.renderedHeightPx must be integer >= 1.');
    }
    if (
      cal.umPerExportedPx !== undefined &&
      (typeof cal.umPerExportedPx !== 'number' || !Number.isFinite(cal.umPerExportedPx) || cal.umPerExportedPx <= 0)
    ) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'calibration.umPerExportedPx must be > 0.');
    }
  }

  // Style contract check
  if (env.styleContract !== undefined) {
    const sc = assertPlainObject(env.styleContract, 'styleContract');
    assertClosedKeys(sc, ALLOWED_STYLE_CONTRACT_KEYS, 'styleContract');
    if (typeof sc.paletteId !== 'string' || sc.paletteId.length < 1) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'styleContract.paletteId must be non-empty.');
    }
    if (typeof sc.fontFloorPt !== 'number' || !Number.isFinite(sc.fontFloorPt) || sc.fontFloorPt < 7) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'styleContract.fontFloorPt must be >= 7.');
    }
    if (
      sc.journalPreset !== undefined &&
      (typeof sc.journalPreset !== 'string' || sc.journalPreset.length < 1)
    ) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', 'styleContract.journalPreset must be non-empty.');
    }
  }

  if (hasOsiAbsolutePathToken(env)) {
    throw new OsiHandoffError(
      'HANDOFF_UNSAFE_PATH',
      'HandoffEnvelope contains an absolute host path, backslash, file: URI, or standalone "/" token forbidden by osi-core.',
    );
  }

  // SVG contract <-> mimeType, .svg fileName & cleanSha256 consistency
  const isSvgContract = env.payloadContract.startsWith('osi.panel.svg');
  const baseMime = env.mimeType.split(';')[0]?.trim().toLowerCase() ?? '';
  const hasSvgExt = env.fileName.toLowerCase().endsWith('.svg');
  if (isSvgContract !== (baseMime === 'image/svg+xml') || isSvgContract !== hasSvgExt) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      'SVG payloads require an osi.panel.svg/* contract, image/svg+xml mimeType, and .svg fileName.',
    );
  }
  if (isSvgContract) {
    if (typeof env.cleanSha256 !== 'string' || !SHA256_LOWER_RE.test(env.cleanSha256)) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_DIGEST',
        `cleanSha256 is required and must be lowercase 64-hex SHA-256 for ${env.payloadContract}.`,
      );
    }
  } else if (env.cleanSha256 !== undefined) {
    if (typeof env.cleanSha256 !== 'string' || env.cleanSha256 !== env.rawSha256) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_DIGEST',
        'cleanSha256 on non-SVG payloads must be omitted or equal to rawSha256.',
      );
    }
  }

  if (payloadBytes !== undefined) {
    if (payloadBytes.byteLength !== env.sizeBytes) {
      throw new OsiHandoffError(
        'HANDOFF_PAYLOAD_MISMATCH',
        `Envelope sizeBytes (${env.sizeBytes}) does not match payload byte length (${payloadBytes.byteLength}).`,
      );
    }
    const actualRawSha = sha256Hex(payloadBytes);
    if (actualRawSha !== env.rawSha256) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_DIGEST',
        `Envelope rawSha256 (${env.rawSha256}) does not match payload SHA-256 (${actualRawSha}).`,
      );
    }
    if (isSvgContract) {
      const sanitized = sanitizeOsiSvg(payloadBytes);
      if (sanitized.hasRaster && env.payloadContract === OSI_PANEL_SVG_V1_CONTRACT) {
        throw new OsiHandoffError(
          'HANDOFF_SVG_FIREWALL',
          'osi.panel.svg/1 forbids embedded raster <image> elements; use pure vector or osi.panel.svg-raster/1.',
        );
      }
      if (sanitized.cleanSha256 !== env.cleanSha256) {
        throw new OsiHandoffError(
          'HANDOFF_INVALID_DIGEST',
          `Envelope cleanSha256 (${String(env.cleanSha256)}) does not match osi-core sanitized SVG SHA-256 (${sanitized.cleanSha256}).`,
        );
      }
    }
  }

  return env as unknown as OsiHandoffV2Envelope;
}

export interface BuildOsiSvgHandoffEnvelopeInput {
  svg: string | Uint8Array;
  fromApp?: string;
  toApp?: string;
  payloadContract?: 'osi.panel.svg/1' | 'osi.panel.svg-raster/1';
  label: string;
  sanitizeLabel?: boolean;
  fileName?: string;
  sourceSha256: string;
  rawInputSha256s?: string[];
  reproScriptSha256?: string;
  runId?: string;
  designRef?: string;
  umPerPx?: number | null;
  calibrationStatusWhenPresent?: 'measured' | 'bound';
  renderedWidthPx?: number;
  renderedHeightPx?: number;
  umPerExportedPx?: number;
  calibration?: OsiHandoffV2Calibration;
  styleContract?: OsiHandoffV2StyleContract;
  handoffId?: string;
  artifactId?: string;
  createdAtIso?: string;
}

export interface OsiPanelSvgHandoffBundle {
  svg: string;
  cleanSvg: string;
  rawSha256: string;
  cleanSha256: string;
  sizeBytes: number;
  envelope: OsiHandoffV2Envelope;
  envelopeCanonicalJson: string;
  envelopeSha256: string;
}

export function buildOsiPanelSvgHandoffBundle(
  input: BuildOsiSvgHandoffEnvelopeInput,
): OsiPanelSvgHandoffBundle {
  const payloadContract = input.payloadContract ?? OSI_PANEL_SVG_V1_CONTRACT;
  const rawBytes = typeof input.svg === 'string' ? textEncoder.encode(input.svg) : input.svg;
  const svgString = typeof input.svg === 'string' ? input.svg : textDecoderFatal.decode(input.svg);
  const sanitized = sanitizeOsiSvg(rawBytes);

  if (sanitized.hasRaster && payloadContract === OSI_PANEL_SVG_V1_CONTRACT) {
    throw new OsiHandoffError(
      'HANDOFF_SVG_FIREWALL',
      'osi.panel.svg/1 forbids embedded raster <image> elements; export pure vector or use osi.panel.svg-raster/1.',
    );
  }

  const sourceSha = input.sourceSha256.toLowerCase();
  const rawInputs = (input.rawInputSha256s ?? [sourceSha]).map((h) => h.toLowerCase());
  const calibration =
    input.calibration ??
    buildHonestOsiCalibration({
      umPerPx: input.umPerPx ?? null,
      statusWhenCalibrated: input.calibrationStatusWhenPresent ?? 'measured',
      renderedWidthPx: input.renderedWidthPx,
      renderedHeightPx: input.renderedHeightPx,
      umPerExportedPx: input.umPerExportedPx,
    });

  const styleContract: OsiHandoffV2StyleContract = input.styleContract ?? {
    paletteId: 'okabe-ito',
    fontFloorPt: 7,
  };

  const label =
    input.sanitizeLabel === false
      ? input.label.normalize('NFC')
      : sanitizeOsiHandoffLabel(input.label, 'Pixelogy Vector Panel');

  const envelopeCandidate: OsiHandoffV2Envelope = {
    schemaVersion: OSI_HANDOFF_V2_SCHEMA_VERSION,
    handoffId: input.handoffId ?? generateOsiUuidV4(),
    fromApp: (input.fromApp ?? 'pixelogy').toLowerCase(),
    toApp: (input.toApp ?? 'figsmith').toLowerCase(),
    payloadContract,
    mimeType: 'image/svg+xml',
    label,
    artifactId: input.artifactId ?? generateOsiUuidV7(),
    fileName: input.fileName ?? 'pixelogy-panel.svg',
    sizeBytes: rawBytes.byteLength,
    rawSha256: sanitized.rawSha256,
    cleanSha256: sanitized.cleanSha256,
    calibration,
    styleContract,
    provenance: {
      sourceSha256: sourceSha,
      rawInputSha256s: rawInputs,
      ...(input.reproScriptSha256 !== undefined
        ? { reproScriptSha256: input.reproScriptSha256.toLowerCase() }
        : {}),
      ...(input.runId !== undefined ? { runId: input.runId } : {}),
      ...(input.designRef !== undefined ? { designRef: input.designRef } : {}),
    },
    createdAtIso: input.createdAtIso ?? new Date().toISOString(),
  };

  const envelope = validateOsiHandoffV2Envelope(envelopeCandidate, rawBytes);
  const envelopeCanonicalJson = canonicalJson(envelope);
  const envelopeSha256 = sha256Hex(envelopeCanonicalJson);

  return {
    svg: svgString,
    cleanSvg: sanitized.cleanSvg,
    rawSha256: sanitized.rawSha256,
    cleanSha256: sanitized.cleanSha256,
    sizeBytes: rawBytes.byteLength,
    envelope,
    envelopeCanonicalJson,
    envelopeSha256,
  };
}

// ===========================================================================
// Spec-Locked Pure-Vector `osi.panel.svg/1` Renderers
// (1) Blot / Gel Densitometry Lane-Profile Vector Panel
// (2) FigureSceneIR Vector Panel Schematic
// ===========================================================================

export interface LaneProfileBandAnnotation {
  bandIndex: number;
  yCenterPx: number;
  yStartPx: number;
  yEndPx: number;
  peakIntensity: number;
  backgroundSubtractedDensity: number;
  snr?: number;
  lowSnr?: boolean;
  backgroundClippedFraction?: number;
  backgroundOversubtracted?: boolean;
  saturatedPixels?: number;
  estimatedMw?: number;
  mwUnit?: 'kDa' | 'bp';
}

export interface LaneProfileCurveSpec {
  laneIndex: number;
  label?: string;
  /** Raw 1D intensity profile along migration axis Y (`0..height-1`). */
  rawProfile: ArrayLike<number>;
  /** Optional per-row background baseline along migration axis Y (`0..height-1`). */
  baselineProfile?: ArrayLike<number>;
  bands?: LaneProfileBandAnnotation[];
  backgroundClippedFraction?: number;
}

export interface RenderBlotLaneProfileSvgInput {
  title: string;
  lanes: LaneProfileCurveSpec[];
  journalPreset?: JournalPresetId;
  widthPx?: number;
  laneRowHeightPx?: number;
  fontFloorPt?: number;
  yAxisUnitLabel?: string;
}

function fmtCoord(v: number): string {
  if (!Number.isFinite(v)) return '0';
  const rounded = Number(v.toFixed(2));
  return Object.is(rounded, -0) ? '0' : String(rounded);
}

/**
 * Render a pure-vector `osi.panel.svg/1` multi-lane densitometry profile figure.
 *
 * Emits canonical static SVG byte-identical to `osi-core::sanitize_svg` output
 * (`rawSha256 === cleanSha256`):
 * - Zero `<image>`, `<filter>`, `<script>`, `<foreignObject>`, `<style>`, or `<title>` elements
 * - Explicit closing tags (`<rect ...></rect>`) and zero inter-element whitespace
 * - Okabe-Ito colorblind-safe strokes + explicit text/shape QC badges (`LOW_BAND_SNR`, `BG_CLIP`, `SAT`)
 * - Font sizes strictly enforcing `>= 7pt` (`>= 9.33px` at 96 CSS px/in) floor
 */
export function renderBlotLaneProfileSvg(input: RenderBlotLaneProfileSvgInput): string {
  if (!Array.isArray(input.lanes) || input.lanes.length === 0) {
    throw new OsiHandoffError(
      'HANDOFF_INVALID_ENVELOPE',
      'renderBlotLaneProfileSvg requires at least 1 lane profile.',
    );
  }
  const presetId = input.journalPreset ?? 'nature';
  const preset = JOURNAL_PRESETS[presetId];
  if (input.fontFloorPt !== undefined && !Number.isFinite(input.fontFloorPt)) {
    throw new OsiHandoffError('HANDOFF_NON_FINITE', 'fontFloorPt must be finite.');
  }
  if (input.widthPx !== undefined) {
    if (typeof input.widthPx !== 'number' || !Number.isFinite(input.widthPx)) {
      throw new OsiHandoffError('HANDOFF_NON_FINITE', `widthPx must be finite, got ${String(input.widthPx)}.`);
    }
    if (input.widthPx <= 0) {
      throw new OsiHandoffError('HANDOFF_INVALID_ENVELOPE', `widthPx must be > 0, got ${input.widthPx}.`);
    }
  }
  if (input.laneRowHeightPx !== undefined) {
    if (typeof input.laneRowHeightPx !== 'number' || !Number.isFinite(input.laneRowHeightPx)) {
      throw new OsiHandoffError(
        'HANDOFF_NON_FINITE',
        `laneRowHeightPx must be finite, got ${String(input.laneRowHeightPx)}.`,
      );
    }
    if (input.laneRowHeightPx <= 0) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `laneRowHeightPx must be > 0, got ${input.laneRowHeightPx}.`,
      );
    }
  }
  const fontFloorPt = Math.max(7, preset.minFontPt, input.fontFloorPt ?? 7);
  if (!Number.isFinite(fontFloorPt)) {
    throw new OsiHandoffError('HANDOFF_NON_FINITE', 'fontFloorPt must be finite.');
  }
  // 1 pt = 96 / 72 = 1.3333 px in SVG user units
  const baseFontPx = Number((fontFloorPt * (96 / 72)).toFixed(2));
  const titleFontPx = Number(((fontFloorPt + 1.5) * (96 / 72)).toFixed(2));
  const fontStack = 'Arial, Helvetica, sans-serif';

  const width = Math.max(320, Math.min(2400, Math.round(input.widthPx ?? 560)));
  const rowH = Math.max(84, Math.min(360, Math.round(input.laneRowHeightPx ?? 104)));
  const headerH = 40;
  const footerH = 30;
  const height = headerH + input.lanes.length * rowH + footerH;

  const padLeft = 76;
  const padRight = 24;
  const plotW = Math.max(120, width - padLeft - padRight);

  // Global finite intensity ceiling across all lanes for locked comparison Y-scaling
  // (dynamically computed from data so float32 OD profiles with max < 1 are never squashed!)
  let globalMax = 0;
  let maxMigrationLen = 2;
  for (const lane of input.lanes) {
    if (!Number.isFinite(lane.laneIndex)) {
      throw new OsiHandoffError('HANDOFF_NON_FINITE', 'lane.laneIndex must be finite.');
    }
    if (
      lane.backgroundClippedFraction !== undefined &&
      !Number.isFinite(lane.backgroundClippedFraction)
    ) {
      throw new OsiHandoffError('HANDOFF_NON_FINITE', 'lane.backgroundClippedFraction must be finite.');
    }
    for (const band of lane.bands ?? []) {
      for (const [field, val] of [
        ['bandIndex', band.bandIndex],
        ['yCenterPx', band.yCenterPx],
        ['yStartPx', band.yStartPx],
        ['yEndPx', band.yEndPx],
        ['peakIntensity', band.peakIntensity],
        ['backgroundSubtractedDensity', band.backgroundSubtractedDensity],
        ['snr', band.snr],
        ['backgroundClippedFraction', band.backgroundClippedFraction],
        ['saturatedPixels', band.saturatedPixels],
        ['estimatedMw', band.estimatedMw],
      ] as const) {
        if (val !== undefined && (typeof val !== 'number' || !Number.isFinite(val))) {
          throw new OsiHandoffError(
            'HANDOFF_NON_FINITE',
            `Lane ${lane.laneIndex} band.${field} must be finite, got ${String(val)}.`,
          );
        }
      }
    }
    const len = lane.rawProfile.length;
    if (len < 2) {
      throw new OsiHandoffError(
        'HANDOFF_INVALID_ENVELOPE',
        `Lane ${lane.laneIndex} rawProfile must have >= 2 migration samples.`,
      );
    }
    if (len > maxMigrationLen) maxMigrationLen = len;
    for (let i = 0; i < len; i += 1) {
      const v = lane.rawProfile[i]!;
      if (!Number.isFinite(v)) {
        throw new OsiHandoffError(
          'HANDOFF_NON_FINITE',
          `Lane ${lane.laneIndex} rawProfile[${i}] is non-finite (${String(v)}).`,
        );
      }
      if (v > globalMax) globalMax = v;
      if (lane.baselineProfile && i < lane.baselineProfile.length) {
        const bv = lane.baselineProfile[i]!;
        if (!Number.isFinite(bv)) {
          throw new OsiHandoffError(
            'HANDOFF_NON_FINITE',
            `Lane ${lane.laneIndex} baselineProfile[${i}] is non-finite (${String(bv)}).`,
          );
        }
        if (bv > globalMax) globalMax = bv;
      }
    }
  }
  if (!(globalMax > 0)) {
    globalMax = 1;
  }

  const blueHex = OKABE_ITO_PALETTE[5]?.hex ?? '#0072B2'; // Okabe-Ito Blue (raw signal)
  const orangeHex = OKABE_ITO_PALETTE[1]?.hex ?? '#E69F00'; // Okabe-Ito Orange (baseline / low-SNR warning)
  const vermilionHex = OKABE_ITO_PALETTE[6]?.hex ?? '#D55E00'; // Okabe-Ito Vermilion (oversubtraction / saturation)
  const skyFillHex = OKABE_ITO_PALETTE[2]?.hex ?? '#56B4E9'; // Okabe-Ito Sky Blue (net band area)

  const safePanelTitle = sanitizeOsiHandoffLabel(input.title, 'Lane Densitometry Profile');
  const els: string[] = [];
  els.push(
    `<svg xmlns="${SVG_NS}" xmlns:xlink="${XLINK_NS}" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">`,
  );
  els.push(`<rect id="panel-bg" x="0" y="0" width="${width}" height="${height}" fill="#FFFFFF"></rect>`);
  els.push(
    `<text id="panel-title" x="${padLeft}" y="24" font-family="${fontStack}" font-size="${fmtCoord(titleFontPx)}" font-weight="bold" fill="#0F172A">${escapeOsiSvg(safePanelTitle)}</text>`,
  );

  for (let idx = 0; idx < input.lanes.length; idx += 1) {
    const lane = input.lanes[idx]!;
    const topY = headerH + idx * rowH + 8;
    const plotH = rowH - 22;
    const bottomY = topY + plotH;
    const n = lane.rawProfile.length;
    const xFor = (i: number) => padLeft + (i / Math.max(1, n - 1)) * plotW;
    const yFor = (val: number) => {
      const clamped = Math.max(0, Math.min(globalMax, val));
      return bottomY - (clamped / globalMax) * plotH;
    };

    els.push(`<g id="lane-${lane.laneIndex}">`);
    els.push(
      `<rect x="${padLeft}" y="${topY}" width="${plotW}" height="${plotH}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.75"></rect>`,
    );

    const rawLaneLabel =
      lane.label && lane.label.trim().length > 0 ? lane.label.trim() : `Lane ${lane.laneIndex}`;
    const laneLabel = sanitizeOsiHandoffLabel(rawLaneLabel, `Lane ${lane.laneIndex}`);
    els.push(
      `<text x="${padLeft - 8}" y="${fmtCoord(topY + plotH * 0.45)}" text-anchor="end" font-family="${fontStack}" font-size="${fmtCoord(baseFontPx)}" font-weight="bold" fill="#1E293B">${escapeOsiSvg(laneLabel)}</text>`,
    );

    // Highlight quantified band intervals and net area polygon
    for (const band of lane.bands ?? []) {
      const sIdx = Math.max(0, Math.min(n - 1, Math.floor(band.yStartPx)));
      const eIdx = Math.max(sIdx, Math.min(n - 1, Math.ceil(band.yEndPx)));
      const polyPts: string[] = [];
      for (let i = sIdx; i <= eIdx; i += 1) {
        polyPts.push(`${fmtCoord(xFor(i))},${fmtCoord(yFor(lane.rawProfile[i]!))}`);
      }
      for (let i = eIdx; i >= sIdx; i -= 1) {
        const baseV = lane.baselineProfile ? (lane.baselineProfile[i] ?? 0) : 0;
        const clampedBase = Math.min(lane.rawProfile[i]!, Math.max(0, baseV));
        polyPts.push(`${fmtCoord(xFor(i))},${fmtCoord(yFor(clampedBase))}`);
      }
      if (polyPts.length >= 4) {
        const isFlagged =
          Boolean(band.backgroundOversubtracted) ||
          (band.saturatedPixels ?? 0) > 0 ||
          Boolean(band.lowSnr);
        const fillHex = band.backgroundOversubtracted || (band.saturatedPixels ?? 0) > 0
          ? vermilionHex
          : band.lowSnr
            ? orangeHex
            : skyFillHex;
        els.push(
          `<polygon points="${polyPts.join(' ')}" fill="${fillHex}" fill-opacity="${isFlagged ? '0.32' : '0.24'}"></polygon>`,
        );
      }

      const cx = xFor(Math.max(0, Math.min(n - 1, band.yCenterPx)));
      const cy = yFor(Math.min(globalMax, Math.max(0, band.peakIntensity)));
      els.push(
        `<line x1="${fmtCoord(cx)}" y1="${topY}" x2="${fmtCoord(cx)}" y2="${bottomY}" stroke="#64748B" stroke-width="0.75" stroke-dasharray="2 2"></line>`,
      );

      // Shape + color CVD-safe peak marker: triangle/diamond for warnings, circle for clean band
      const badges: string[] = [];
      if (band.estimatedMw !== undefined && Number.isFinite(band.estimatedMw)) {
        badges.push(`${band.estimatedMw.toFixed(1)} ${band.mwUnit ?? 'kDa'}`);
      }
      if (band.snr !== undefined && Number.isFinite(band.snr)) {
        badges.push(`SNR ${band.snr.toFixed(1)}`);
      }
      if (band.lowSnr) badges.push('LOW_BAND_SNR');
      if (band.backgroundOversubtracted) badges.push('BG_CLIP');
      if ((band.saturatedPixels ?? 0) > 0) badges.push('SAT');

      if (band.backgroundOversubtracted || (band.saturatedPixels ?? 0) > 0) {
        const d = `${fmtCoord(cx)},${fmtCoord(cy - 4)} ${fmtCoord(cx + 4)},${fmtCoord(cy + 3)} ${fmtCoord(cx - 4)},${fmtCoord(cy + 3)}`;
        els.push(`<polygon points="${d}" fill="${vermilionHex}" stroke="#0F172A" stroke-width="0.6"></polygon>`);
      } else if (band.lowSnr) {
        const d = `${fmtCoord(cx)},${fmtCoord(cy - 4)} ${fmtCoord(cx + 4)},${fmtCoord(cy)} ${fmtCoord(cx)},${fmtCoord(cy + 4)} ${fmtCoord(cx - 4)},${fmtCoord(cy)}`;
        els.push(`<polygon points="${d}" fill="${orangeHex}" stroke="#0F172A" stroke-width="0.6"></polygon>`);
      } else {
        els.push(`<circle cx="${fmtCoord(cx)}" cy="${fmtCoord(cy)}" r="2.8" fill="${blueHex}"></circle>`);
      }

      if (badges.length > 0) {
        const lblX = Math.min(padLeft + plotW - 6, Math.max(padLeft + 6, cx + 5));
        const lblY = Math.max(topY + baseFontPx + 1, cy - 4);
        const anchor = cx > padLeft + plotW * 0.72 ? 'end' : 'start';
        els.push(
          `<text x="${fmtCoord(lblX)}" y="${fmtCoord(lblY)}" text-anchor="${anchor}" font-family="${fontStack}" font-size="${fmtCoord(baseFontPx)}" fill="#0F172A">${escapeOsiSvg(badges.join(' | '))}</text>`,
        );
      }
    }

    // Baseline polyline (when supplied)
    if (lane.baselineProfile && lane.baselineProfile.length >= 2) {
      const bPts: string[] = [];
      const bLen = Math.min(n, lane.baselineProfile.length);
      for (let i = 0; i < bLen; i += 1) {
        bPts.push(`${fmtCoord(xFor(i))},${fmtCoord(yFor(lane.baselineProfile[i]!))}`);
      }
      els.push(
        `<polyline points="${bPts.join(' ')}" fill="none" stroke="${orangeHex}" stroke-width="1.1" stroke-dasharray="3 2"></polyline>`,
      );
    }

    // Raw intensity profile polyline
    const rawPts: string[] = [];
    for (let i = 0; i < n; i += 1) {
      rawPts.push(`${fmtCoord(xFor(i))},${fmtCoord(yFor(lane.rawProfile[i]!))}`);
    }
    els.push(
      `<polyline points="${rawPts.join(' ')}" fill="none" stroke="${blueHex}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"></polyline>`,
    );

    if (
      lane.backgroundClippedFraction !== undefined &&
      Number.isFinite(lane.backgroundClippedFraction) &&
      lane.backgroundClippedFraction > 0
    ) {
      els.push(
        `<text x="${padLeft - 8}" y="${fmtCoord(topY + plotH * 0.45 + baseFontPx + 2)}" text-anchor="end" font-family="${fontStack}" font-size="${fmtCoord(baseFontPx)}" fill="${lane.backgroundClippedFraction >= 0.05 ? vermilionHex : '#475569'}">${escapeOsiSvg(`clip ${(lane.backgroundClippedFraction * 100).toFixed(1)}%`)}</text>`,
      );
    }

    els.push('</g>');
  }

  // Migration X-axis footer
  const axisY = height - 10;
  const unitText = input.yAxisUnitLabel ?? 'Raw ADU';
  const maxScaleText =
    globalMax >= 100
      ? String(Math.round(globalMax))
      : String(Number(globalMax.toPrecision(3)));
  els.push(
    `<text x="${fmtCoord(padLeft + plotW / 2)}" y="${axisY}" text-anchor="middle" font-family="${fontStack}" font-size="${fmtCoord(baseFontPx)}" fill="#334155">${escapeOsiSvg(`Migration Position (0..${maxMigrationLen - 1} px) - Locked Scale Max ${maxScaleText} ${unitText}`)}</text>`,
  );
  els.push('</svg>');

  return els.join('');
}

/**
 * Render a pure-vector `osi.panel.svg/1` schematic figure from a validated `FigureSceneIR`.
 *
 * Preserves exact physical geometry (`viewBox` in millimeters), journal-compliant panel
 * labels, structural vertical blot splice dividers, calibrated `kDa`/`bp` ticks, calibrated
 * scale bars (ONLY when `panel.scaleBar` is present — never fabricated when uncalibrated),
 * and PLOS `"X"` excluded-lane markers, with zero `<image>`/`<filter>`/`<script>` elements.
 */
export function renderFigureSceneVectorSvg(
  sceneInput: FigureSceneIR,
  options?: {
    panelUmPerPx?: Record<string, number>;
    panelSourceWidthPx?: Record<string, number>;
  },
): string {
  const scene = FigureSceneIRSchema.parse(sceneInput);
  const preset = JOURNAL_PRESETS[scene.journalPreset];
  // 1 pt = 0.352778 mm; enforce >= 7 pt minimum font floor
  const ptToMm = (pt: number) => pt * (25.4 / 72);
  const minFontMm = ptToMm(Math.max(7, preset.minFontPt));
  const labelFontMm = ptToMm(Math.max(8, preset.panelLabelPt));
  const fontStack = 'Arial, Helvetica, sans-serif';

  const w = scene.widthMm;
  const h = scene.heightMm;

  const els: string[] = [];
  els.push(
    `<svg xmlns="${SVG_NS}" xmlns:xlink="${XLINK_NS}" viewBox="0 0 ${fmtCoord(w)} ${fmtCoord(h)}" width="${fmtCoord(w)}mm" height="${fmtCoord(h)}mm">`,
  );
  els.push(
    `<g id="background"><rect x="0" y="0" width="${fmtCoord(w)}" height="${fmtCoord(h)}" fill="${escapeOsiSvg(scene.backgroundColorHex)}"></rect></g>`,
  );

  els.push('<g id="panels">');
  for (const panel of scene.panels) {
    const b = panel.boundsMm;
    const safeId = panel.panelId.replace(/[^A-Za-z0-9_.-]/g, '_');
    els.push(`<g id="panel-${safeId}">`);
    els.push(
      `<rect x="${fmtCoord(b.xMm)}" y="${fmtCoord(b.yMm)}" width="${fmtCoord(b.widthMm)}" height="${fmtCoord(b.heightMm)}" fill="#F8FAFC" stroke="#64748B" stroke-width="0.3"></rect>`,
    );

    // Structural non-removable vertical splice dividers
    if (panel.spliceMarkers && panel.spliceMarkers.length > 0) {
      els.push(`<g id="splice-${safeId}">`);
      for (const sm of panel.spliceMarkers) {
        const sx = b.xMm + sm.xOffsetMm;
        const y1 = b.yMm;
        const y2 = b.yMm + b.heightMm;
        if (sm.style === 'white_gap_2pt') {
          els.push(
            `<line x1="${fmtCoord(sx)}" y1="${fmtCoord(y1)}" x2="${fmtCoord(sx)}" y2="${fmtCoord(y2)}" stroke="#FFFFFF" stroke-width="${fmtCoord(ptToMm(2))}"></line>`,
          );
        } else if (sm.style === 'dashed_black_1pt') {
          els.push(
            `<line x1="${fmtCoord(sx)}" y1="${fmtCoord(y1)}" x2="${fmtCoord(sx)}" y2="${fmtCoord(y2)}" stroke="#000000" stroke-width="${fmtCoord(ptToMm(1))}" stroke-dasharray="1 0.8"></line>`,
          );
        } else {
          els.push(
            `<line x1="${fmtCoord(sx)}" y1="${fmtCoord(y1)}" x2="${fmtCoord(sx)}" y2="${fmtCoord(y2)}" stroke="#000000" stroke-width="${fmtCoord(ptToMm(1))}"></line>`,
          );
        }
      }
      els.push('</g>');
    }

    // Calibrated kDa / bp ticks (only when present on panel)
    if (panel.kdaTicks && panel.kdaTicks.length > 0) {
      els.push(`<g id="ticks-${safeId}">`);
      for (const tick of panel.kdaTicks) {
        const ty = b.yMm + tick.yOffsetMm;
        els.push(
          `<line x1="${fmtCoord(b.xMm - 1.2)}" y1="${fmtCoord(ty)}" x2="${fmtCoord(b.xMm)}" y2="${fmtCoord(ty)}" stroke="#0F172A" stroke-width="0.25"></line>`,
        );
        els.push(
          `<text x="${fmtCoord(b.xMm - 1.6)}" y="${fmtCoord(ty)}" text-anchor="end" dominant-baseline="middle" font-family="${fontStack}" font-size="${fmtCoord(minFontMm)}" fill="#0F172A">${escapeOsiSvg(`${tick.value} ${tick.unit}`)}</text>`,
        );
      }
      els.push('</g>');
    }

    // Calibrated scale bar: ONLY rendered when BOTH verified physical `um/px` calibration AND
    // explicit source FOV pixel width (`sourceCropPx.width` or `options.panelSourceWidthPx`) exist!
    // NEVER fabricates a 20%-width placeholder bar, NEVER infers FOV pixels from `effectiveDpi`,
    // and NEVER clamps `barW` without updating the physical length label to the exact 1:1 calibrated geometry.
    const optUm =
      options?.panelUmPerPx && Object.hasOwn(options.panelUmPerPx, panel.panelId)
        ? options.panelUmPerPx[panel.panelId]
        : undefined;
    const panelUm = optUm ?? panel.scaleBar?.physicalSizeUmPerPx;
    const optWidthPx =
      options?.panelSourceWidthPx && Object.hasOwn(options.panelSourceWidthPx, panel.panelId)
        ? options.panelSourceWidthPx[panel.panelId]
        : undefined;
    const cropWidthPx =
      panel.sourceCropPx?.width ??
      (typeof optWidthPx === 'number' && Number.isFinite(optWidthPx) && optWidthPx > 0
        ? optWidthPx
        : undefined);
    if (
      panel.scaleBar &&
      typeof panelUm === 'number' &&
      Number.isFinite(panelUm) &&
      panelUm > 0 &&
      typeof cropWidthPx === 'number' &&
      Number.isFinite(cropWidthPx) &&
      cropWidthPx > 0
    ) {
      const sb = panel.scaleBar;
      const fovUm = cropWidthPx * panelUm;
      const minBarMm = 1.5;
      const maxBarMm = b.widthMm - 3;
      if (!(fovUm > 0) || !Number.isFinite(fovUm) || maxBarMm < minBarMm) {
        throw new OsiHandoffError(
          'HANDOFF_INVALID_ENVELOPE',
          `Panel "${panel.panelId}" dimensions (${b.widthMm} mm) cannot physically accommodate a calibrated scale bar.`,
        );
      }

      const reqBarUm =
        sb.unit === 'nm'
          ? sb.physicalLength / 1000
          : sb.unit === 'mm'
            ? sb.physicalLength * 1000
            : sb.physicalLength;
      const exactReqBarW = b.widthMm * (reqBarUm / fovUm);

      let chosenBarW: number;
      let chosenDisplayLen: number;
      let chosenDisplayUnit: 'nm' | 'um' | 'mm';

      if (exactReqBarW >= minBarMm && exactReqBarW <= maxBarMm) {
        chosenBarW = Number(exactReqBarW.toFixed(4));
        chosenDisplayLen = sb.physicalLength;
        chosenDisplayUnit = sb.unit === 'um' ? 'um' : sb.unit;
      } else {
        // Select a clean 1 / 2 / 5 * 10^k calibrated length whose exact physical bar width fits in [minBarMm, maxBarMm]
        const minAllowedUm = fovUm * (minBarMm / b.widthMm);
        const maxAllowedUm = fovUm * (maxBarMm / b.widthMm);
        const clampedTargetUm = Math.min(maxAllowedUm, Math.max(minAllowedUm, reqBarUm));
        const minExp = Math.max(-6, Math.floor(Math.log10(minAllowedUm)) - 1);
        const maxExp = Math.min(8, Math.ceil(Math.log10(maxAllowedUm)) + 1);

        const candidatesUm: number[] = [];
        for (let exp = minExp; exp <= maxExp; exp += 1) {
          const base = Math.pow(10, exp);
          for (const mult of [1, 2, 5]) {
            const cUm = Number((mult * base).toPrecision(12));
            if (!(cUm > 0) || !Number.isFinite(cUm)) continue;
            const cMm = b.widthMm * (cUm / fovUm);
            if (cMm >= minBarMm && cMm <= maxBarMm) {
              candidatesUm.push(cUm);
            }
          }
        }
        if (candidatesUm.length === 0) {
          throw new OsiHandoffError(
            'HANDOFF_INVALID_ENVELOPE',
            `Panel "${panel.panelId}" FOV (${fovUm.toFixed(3)} um across ${b.widthMm} mm) has no representable 1/2/5 scale bar in [${minBarMm}, ${maxBarMm}] mm.`,
          );
        }
        let bestUm = candidatesUm[0]!;
        let bestLogDiff = Number.POSITIVE_INFINITY;
        for (const cand of candidatesUm) {
          const diff = Math.abs(Math.log10(cand / clampedTargetUm));
          if (diff < bestLogDiff) {
            bestLogDiff = diff;
            bestUm = cand;
          }
        }
        chosenBarW = Number((b.widthMm * (bestUm / fovUm)).toFixed(4));
        if (bestUm < 1) {
          chosenDisplayLen = Number((bestUm * 1000).toPrecision(6));
          chosenDisplayUnit = 'nm';
        } else if (bestUm >= 1000) {
          chosenDisplayLen = Number((bestUm / 1000).toPrecision(6));
          chosenDisplayUnit = 'mm';
        } else {
          chosenDisplayLen = Number(bestUm.toPrecision(6));
          chosenDisplayUnit = 'um';
        }
      }

      const barH = Math.max(0.4, sb.barHeightMm);
      const sbFontMm = ptToMm(Math.max(7, sb.fontPt));
      let bx: number;
      let by: number;
      let labelY: number;
      if (sb.position === 'external_below') {
        bx = b.xMm + b.widthMm - chosenBarW;
        by = b.yMm + b.heightMm + 1.2;
        labelY = by + barH + sbFontMm + 0.6;
      } else {
        bx = sb.position.includes('left') ? b.xMm + 1.5 : b.xMm + b.widthMm - chosenBarW - 1.5;
        by = sb.position.includes('top') ? b.yMm + 1.5 : b.yMm + b.heightMm - barH - 1.5;
        labelY = by - 0.6;
      }
      const barHex = sb.colorHex.toUpperCase() === '#FFFFFF' ? '#0F172A' : sb.colorHex;
      els.push(`<g id="scalebar-${safeId}">`);
      els.push(
        `<rect x="${fmtCoord(bx)}" y="${fmtCoord(by)}" width="${String(chosenBarW)}" height="${fmtCoord(barH)}" fill="${escapeOsiSvg(barHex)}"></rect>`,
      );
      if (sb.showLabel) {
        els.push(
          `<text x="${fmtCoord(bx + chosenBarW / 2)}" y="${fmtCoord(labelY)}" text-anchor="middle" font-family="${fontStack}" font-size="${fmtCoord(sbFontMm)}" fill="${escapeOsiSvg(barHex)}">${escapeOsiSvg(`${chosenDisplayLen} ${chosenDisplayUnit}`)}</text>`,
        );
      }
      els.push('</g>');
    }

    // Panel label (a, b, ... or A, B, ...)
    const labelY = Math.max(labelFontMm, b.yMm - 1.2);
    els.push(
      `<text x="${fmtCoord(b.xMm)}" y="${fmtCoord(labelY)}" font-family="${fontStack}" font-size="${fmtCoord(labelFontMm)}" font-weight="bold" fill="#000000">${escapeOsiSvg(panel.label)}</text>`,
    );

    els.push('</g>');
  }
  els.push('</g>');

  if (scene.annotations && scene.annotations.length > 0) {
    els.push('<g id="annotations">');
    for (const ann of scene.annotations) {
      if (ann.kind === 'text') {
        const fMm = ptToMm(Math.max(7, ann.fontPt));
        const safeAnnText = hasOsiAbsolutePathToken(ann.text)
          ? sanitizeOsiHandoffLabel(ann.text, 'Annotation')
          : ann.text;
        els.push(
          `<text x="${fmtCoord(ann.xMm)}" y="${fmtCoord(ann.yMm)}" font-family="${fontStack}" font-size="${fmtCoord(fMm)}" font-weight="${ann.bold ? 'bold' : 'normal'}" fill="${escapeOsiSvg(ann.colorHex)}">${escapeOsiSvg(safeAnnText)}</text>`,
        );
      } else if (ann.kind === 'excluded_lane_x') {
        const fMm = ptToMm(Math.max(7, ann.fontPt));
        els.push(
          `<text x="${fmtCoord(ann.xMm)}" y="${fmtCoord(ann.yMm)}" text-anchor="middle" font-family="${fontStack}" font-size="${fmtCoord(fMm)}" font-weight="bold" fill="${escapeOsiSvg(ann.colorHex)}">X</text>`,
        );
      } else if (ann.kind === 'rect') {
        const r = ann.boundsMm;
        els.push(
          `<rect x="${fmtCoord(r.xMm)}" y="${fmtCoord(r.yMm)}" width="${fmtCoord(r.widthMm)}" height="${fmtCoord(r.heightMm)}" fill="none" stroke="${escapeOsiSvg(ann.strokeHex)}" stroke-width="${fmtCoord(ptToMm(ann.strokePt))}"${ann.dashed ? ' stroke-dasharray="1.2 0.8"' : ''}></rect>`,
        );
      } else if (ann.kind === 'line') {
        els.push(
          `<line x1="${fmtCoord(ann.x1Mm)}" y1="${fmtCoord(ann.y1Mm)}" x2="${fmtCoord(ann.x2Mm)}" y2="${fmtCoord(ann.y2Mm)}" stroke="${escapeOsiSvg(ann.colorHex)}" stroke-width="${fmtCoord(ptToMm(ann.strokePt))}"${ann.dashed ? ' stroke-dasharray="1.2 0.8"' : ''}></line>`,
        );
        if (ann.arrowHead) {
          const dx = ann.x2Mm - ann.x1Mm;
          const dy = ann.y2Mm - ann.y1Mm;
          const dist = Math.hypot(dx, dy);
          if (dist > 1e-6) {
            const ux = dx / dist;
            const uy = dy / dist;
            const headLen = Math.max(0.8, ptToMm(ann.strokePt) * 3);
            const headHalfW = headLen * 0.45;
            const bx = ann.x2Mm - ux * headLen;
            const by = ann.y2Mm - uy * headLen;
            const p1 = `${fmtCoord(ann.x2Mm)},${fmtCoord(ann.y2Mm)}`;
            const p2 = `${fmtCoord(bx - uy * headHalfW)},${fmtCoord(by + ux * headHalfW)}`;
            const p3 = `${fmtCoord(bx + uy * headHalfW)},${fmtCoord(by - ux * headHalfW)}`;
            els.push(`<polygon points="${p1} ${p2} ${p3}" fill="${escapeOsiSvg(ann.colorHex)}"></polygon>`);
          }
        }
      }
    }
    els.push('</g>');
  }

  els.push('</svg>');
  return els.join('');
}
