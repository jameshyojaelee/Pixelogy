import { z } from 'zod';
import {
  AiCopilotProposal,
  AiCopilotProposalSchema,
  AiEffortLevel,
  AiProviderConfig,
  AiProviderConfigSchema,
  BIOSUITE_PORTS,
  JournalPresetId,
  PrivacyTier,
  RecipeStep,
  RecipeStepSchema,
  RecipeV1,
  RecipeV1Schema,
  isForbiddenRetouchOp,
  isPixelEgressAllowed,
} from '@pixelogy/data';
import {
  CLI_EFFORT_OPTIONS,
  DIRECT_API_EFFORT_OPTIONS,
  normalizeEffortForOptions,
} from './models.js';
import { FirewallViolationError } from '../commands.js';
import { computeOptimalScaleBar } from '../figure-composer.js';
import { sha256Hex } from '../utils/hash.js';

// ---------------------------------------------------------------------------
// Constants & Privacy Shield Errors
// ---------------------------------------------------------------------------

export const DEFAULT_LOCAL_BRIDGE_URL = `http://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`;
export const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';
export const MIN_LOCAL_NUM_CTX = 16384;

export class PrivacyPixelRedactedError extends Error {
  readonly code = 'PRIVACY_PIXEL_REDACTED' as const;
  readonly privacyTier: PrivacyTier;

  constructor(message: string, privacyTier: PrivacyTier) {
    super(message);
    this.name = 'PrivacyPixelRedactedError';
    this.privacyTier = privacyTier;
  }
}

export class PrivacyAirgapError extends Error {
  readonly code = 'AIRGAPPED_NETWORK_BLOCKED' as const;
  readonly targetUrl?: string;

  constructor(message: string, targetUrl?: string) {
    super(message);
    this.name = 'PrivacyAirgapError';
    this.targetUrl = targetUrl;
  }
}

// ---------------------------------------------------------------------------
// Privacy Shield & PHI Metadata Redaction
// ---------------------------------------------------------------------------

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);

export function isLoopbackUrl(urlString: string): boolean {
  try {
    const parsed = new URL(urlString);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }
    return LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

const PHI_KEY_PATTERNS = [
  /patient/i,
  /birth/i,
  /dob/i,
  /mrn/i,
  /ssn/i,
  /operator/i,
  /acquisition[_-]?date/i,
  /institution/i,
  /hospital/i,
  /physician/i,
  /clinician/i,
  /subject/i,
  /accession/i,
  /file[_-]?name/i,
  /original[_-]?name/i,
  /source[_-]?file/i,
  /medical[_-]?record/i,
  /case[_-]?id/i,
];

const PATH_KEY_PATTERNS = [/file[_-]?path/i, /sample[_-]?path/i, /source[_-]?path/i, /^uri$/i];

const EMBEDDED_IMAGE_DATA_URI_RE =
  /data:(?:image\/[a-zA-Z0-9.+-]+|application\/octet-stream)(?:;[a-zA-Z0-9=._+-]+)*;base64,[A-Za-z0-9+/=\s]{8,}/i;

// Matches Rust `prompt_contains_embedded_pixels` base64 image-magic prefixes (64+ contiguous b64 chars):
// PNG (`iVBORw0KGgo`), JPEG (`/9j/4`), TIFF LE/BE (`SUkqA`, `TU0AK`), BigTIFF LE (`SUkrA`),
// GIF87a/89a (`R0lGOD`), WebP (`UklGR`), Zeiss CZI (`WklTUkFXRklM`).
const EMBEDDED_RAW_IMAGE_BASE64_MAGICS = [
  'ivborw0kggo',
  '/9j/4',
  'sukqa',
  'tu0ak',
  'sukra',
  'r0lgod',
  'uklgr',
  'wkltukfxrklm',
] as const;

function hashFilenamePreservingExt(filename: string): string {
  const omeMatch = filename.match(/(\.ome\.tiff?)$/i);
  const extMatch = omeMatch ?? filename.match(/(\.[a-zA-Z0-9]{1,8})$/);
  const ext = extMatch ? extMatch[1]!.toLowerCase() : '';
  const stem = ext ? filename.slice(0, -ext.length) : filename;
  const stemHash = sha256Hex(stem || filename).slice(0, 8);
  return `file_${stemHash}${ext}`;
}

function redactSingleFullPath(rawPath: string): string | null {
  const trimmed = rawPath.trim();
  if (!trimmed || trimmed.includes('\n') || trimmed.includes('\r')) return null;

  // file:///... URI (including spaces or percent-encoded characters)
  if (/^file:\/\/\//i.test(trimmed)) {
    const withoutScheme = trimmed.replace(/^file:\/\//i, '');
    const normalized = withoutScheme.replace(/\\/g, '/');
    const lastSlash = normalized.lastIndexOf('/');
    if (lastSlash > 0 && lastSlash < normalized.length - 1) {
      const dirPart = normalized.slice(0, lastSlash);
      const filePart = normalized.slice(lastSlash + 1);
      return `dir_${sha256Hex(dirPart).slice(0, 8)}/${hashFilenamePreservingExt(filePart)}`;
    }
    return `file_${sha256Hex(trimmed).slice(0, 8)}`;
  }

  // Whole-string UNC path (\\server\share\...\file with spaces)
  if (/^\\\\[^\\]+\\[^\\]+/.test(trimmed) && !/\s\\\\/.test(trimmed)) {
    const lastSlash = trimmed.lastIndexOf('\\');
    if (lastSlash > 2 && lastSlash < trimmed.length - 1) {
      const dirPart = trimmed.slice(0, lastSlash);
      const filePart = trimmed.slice(lastSlash + 1);
      return `dir_${sha256Hex(dirPart).slice(0, 8)}/${hashFilenamePreservingExt(filePart)}`;
    }
  }

  // Whole-string Windows drive path (C:\Users\John Doe\scan 01.tif)
  if (/^[A-Za-z]:\\/.test(trimmed) && !/\s[A-Za-z]:\\/.test(trimmed)) {
    const lastSlash = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'));
    if (lastSlash >= 2 && lastSlash < trimmed.length - 1) {
      const dirPart = trimmed.slice(0, lastSlash);
      const filePart = trimmed.slice(lastSlash + 1);
      return `dir_${sha256Hex(dirPart).slice(0, 8)}/${hashFilenamePreservingExt(filePart)}`;
    }
  }

  // Whole-string POSIX absolute path (/Users/John Doe/Patient_123/scan 01.tif)
  if (trimmed.startsWith('/') && !trimmed.startsWith('//') && !/\s\//.test(trimmed)) {
    const lastSlash = trimmed.lastIndexOf('/');
    if (lastSlash > 0 && lastSlash < trimmed.length - 1) {
      const dirPart = trimmed.slice(0, lastSlash);
      const filePart = trimmed.slice(lastSlash + 1);
      return `dir_${sha256Hex(dirPart).slice(0, 8)}/${hashFilenamePreservingExt(filePart)}`;
    }
  }

  return null;
}

function redactLocalPath(value: string): string {
  // Handle whole-string file:///, UNC, Windows, or POSIX paths (including paths with spaces)
  const wholeRedacted = redactSingleFullPath(value);
  if (wholeRedacted !== null) {
    return wholeRedacted;
  }

  let out = value;

  // 0. file:/// URIs anywhere inside strings
  out = out.replace(/file:\/\/\/[^\s"'`<>|)\]},]+/gi, (match) => {
    return redactSingleFullPath(match) ?? `file_${sha256Hex(match).slice(0, 8)}`;
  });

  // 1. UNC paths (\\server\share\...\filename.ext) anywhere inside strings
  out = out.replace(
    /(\\\\[^\s"'`<>|\\]+\\[^\s"'`<>|\\]+(?:\\[^\s"'`<>|\\]+)*)\\([^\s"'`<>|\\]+)/g,
    (_m, dirPart: string, filePart: string) => {
      const dirHash = sha256Hex(dirPart).slice(0, 8);
      return `dir_${dirHash}/${hashFilenamePreservingExt(filePart)}`;
    },
  );

  // 2. Windows drive paths (C:\Users\...\filename.ext) anywhere inside strings
  out = out.replace(
    /\b([A-Za-z]:\\(?:[^\s"'`<>|\\]+\\)*)([^\s"'`<>|\\]+)/g,
    (_m, dirWithSlash: string, filePart: string) => {
      const dirPart = dirWithSlash.replace(/[\\/]+$/, '');
      const dirHash = sha256Hex(dirPart).slice(0, 8);
      return `dir_${dirHash}/${hashFilenamePreservingExt(filePart)}`;
    },
  );

  // 3. POSIX absolute paths (/Users/..., /private/var/..., /tmp/..., etc.) anywhere inside strings
  //    Avoids matching http(s):// URL paths by requiring start-of-string or a non-path delimiter before '/'.
  out = out.replace(
    /(^|[\s"'(\[{=,;:])(\/(?:[^\s"'`<>|)\]},;/]+\/)+)([^\s"'`<>|)\]},;/]+)/g,
    (_m, prefix: string, dirWithSlash: string, filePart: string) => {
      const dirPart = dirWithSlash.replace(/\/+$/, '');
      const dirHash = sha256Hex(dirPart).slice(0, 8);
      return `${prefix}dir_${dirHash}/${hashFilenamePreservingExt(filePart)}`;
    },
  );

  return out;
}

function stringContainsEmbeddedImagePayload(text: string): boolean {
  if (EMBEDDED_IMAGE_DATA_URI_RE.test(text)) {
    return true;
  }
  const lower = text.toLowerCase();
  if (lower.includes('data:image/') || lower.includes('data:application/octet-stream;base64,')) {
    return true;
  }
  for (const magic of EMBEDDED_RAW_IMAGE_BASE64_MAGICS) {
    let searchFrom = 0;
    while (searchFrom < lower.length) {
      const pos = lower.indexOf(magic, searchFrom);
      if (pos < 0) break;
      let run = 0;
      for (let i = pos; i < lower.length && run < 64; i += 1) {
        const ch = lower.charCodeAt(i);
        const isB64 =
          (ch >= 0x30 && ch <= 0x39) || // 0-9
          (ch >= 0x61 && ch <= 0x7a) || // a-z
          ch === 0x2b || // +
          ch === 0x2f || // /
          ch === 0x3d || // =
          ch === 0x0a || // \n
          ch === 0x0d; // \r
        if (!isB64) break;
        run += 1;
      }
      if (run >= 64) {
        return true;
      }
      searchFrom = pos + 1;
    }
  }
  return false;
}

function containsEmbeddedImageDataUri(value: unknown): boolean {
  if (typeof value === 'string') {
    return stringContainsEmbeddedImagePayload(value);
  }
  if (Array.isArray(value)) {
    return value.some((item) => containsEmbeddedImageDataUri(item));
  }
  if (value !== null && typeof value === 'object') {
    return Object.values(value as Record<string, unknown>).some((v) =>
      containsEmbeddedImageDataUri(v),
    );
  }
  return false;
}

/**
 * Recursively scrubs clinical PHI tags and hashes absolute directory prefixes & filename stems
 * for `metrics_only_redaction` and `airgapped_local_only` modes.
 */
export function scrubPhiMetadata<T>(input: T): T {
  if (typeof input === 'string') {
    return redactLocalPath(input) as unknown as T;
  }
  if (Array.isArray(input)) {
    return input.map((item) => scrubPhiMetadata(item)) as unknown as T;
  }
  if (input !== null && typeof input === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, val] of Object.entries(input as Record<string, unknown>)) {
      if (PHI_KEY_PATTERNS.some((re) => re.test(key))) {
        out[key] = '[REDACTED_PHI]';
      } else if (typeof val === 'string' && PATH_KEY_PATTERNS.some((re) => re.test(key))) {
        if (/^https?:\/\//i.test(val.trim())) {
          out[key] = val;
        } else {
          const redacted = redactLocalPath(val);
          out[key] = redacted === val ? hashFilenamePreservingExt(val) : redacted;
        }
      } else {
        out[key] = scrubPhiMetadata(val);
      }
    }
    return out as T;
  }
  return input;
}

export interface PrivacyCheckRequest {
  privacyTier: PrivacyTier;
  provider: AiProviderConfig;
  targetUrl?: string;
  hasPixelAttachment: boolean;
}

/**
 * Server- and client-side enforcement of the 3-Tier Privacy Shield:
 * - `open_local_default`: zero telemetry; allows user-selected providers & previews
 * - `metrics_only_redaction`: blocks raw pixel attachments to any non-local provider (`PRIVACY_PIXEL_REDACTED`)
 *   and enforces loopback + visionCapable on `local_endpoint`
 * - `airgapped_local_only`: blocks ALL non-loopback network requests (`AIRGAPPED_NETWORK_BLOCKED`),
 *   including direct cloud APIs and cloud-backed subscription CLIs (`claude`/`codex`/`gemini`)
 */
export function enforcePrivacyShield(req: PrivacyCheckRequest): void {
  const { privacyTier, provider, targetUrl, hasPixelAttachment } = req;

  if (privacyTier === 'airgapped_local_only') {
    if (provider.mode !== 'local_endpoint') {
      throw new PrivacyAirgapError(
        `Air-gapped privacy shield blocks provider mode "${provider.mode}". Only verified loopback local endpoints (Ollama/LM Studio/vLLM) are permitted under airgapped_local_only.`,
        targetUrl,
      );
    }
    if (!isLoopbackUrl(provider.baseUrl)) {
      throw new PrivacyAirgapError(
        `Air-gapped privacy shield rejected non-loopback local_endpoint URL "${provider.baseUrl}".`,
        provider.baseUrl,
      );
    }
    if (targetUrl && !isLoopbackUrl(targetUrl)) {
      throw new PrivacyAirgapError(
        `Air-gapped privacy shield blocked non-loopback network request to "${targetUrl}".`,
        targetUrl,
      );
    }
    if (hasPixelAttachment && (!provider.visionCapable || !isPixelEgressAllowed(privacyTier, provider))) {
      throw new PrivacyPixelRedactedError(
        `Local endpoint "${provider.model}" is not marked visionCapable; raw pixel attachment blocked.`,
        privacyTier,
      );
    }
    return;
  }

  if (privacyTier === 'metrics_only_redaction') {
    if (provider.mode === 'local_endpoint') {
      if (!isLoopbackUrl(provider.baseUrl)) {
        throw new PrivacyAirgapError(
          `Privacy shield rejected non-loopback local_endpoint URL "${provider.baseUrl}" under metrics_only_redaction.`,
          provider.baseUrl,
        );
      }
      if (targetUrl && !isLoopbackUrl(targetUrl)) {
        throw new PrivacyAirgapError(
          `Privacy shield blocked non-loopback local_endpoint target "${targetUrl}" under metrics_only_redaction.`,
          targetUrl,
        );
      }
      if (hasPixelAttachment && !provider.visionCapable) {
        throw new PrivacyPixelRedactedError(
          `PRIVACY_PIXEL_REDACTED: Local endpoint "${provider.model}" is not marked visionCapable; raw pixel attachment blocked.`,
          privacyTier,
        );
      }
    }
    if (hasPixelAttachment && !isPixelEgressAllowed(privacyTier, provider)) {
      throw new PrivacyPixelRedactedError(
        `PRIVACY_PIXEL_REDACTED: Raw pixel attachments are hard-blocked under metrics_only_redaction for provider mode "${provider.mode}". Transmit numeric summaries/recipes only or switch to a loopback local vision endpoint.`,
        privacyTier,
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Token-Budgeted 512px Annotated Preview Metadata Builder
// ---------------------------------------------------------------------------

export interface AnnotatedPreviewInput {
  rawWidthPx: number;
  rawHeightPx: number;
  maxDimPx?: 512 | 768 | 1024;
  bitDepth: 8 | 12 | 14 | 16 | 32;
  displayMinAdu: number;
  displayMaxAdu: number;
  lutName?: string;
  saturatedFraction: number;
  physicalSizeUmPerPx?: number;
  channelName?: string;
}

export interface VisionTokenEstimate {
  openaiHighDetail: number;
  anthropicClaude: number;
  googleGemini: number;
}

export interface AnnotatedPreviewMeta {
  rawWidthPx: number;
  rawHeightPx: number;
  previewWidthPx: number;
  previewHeightPx: number;
  maxDimPx: 512 | 768 | 1024;
  scaleFactor: number;
  footerHeightPx: number;
  lutRampLabel: string;
  lutName: string;
  saturationOverlay: {
    enabled: boolean;
    saturatedFraction: number;
    saturatedPercentLabel: string;
    clipHighlightHex: string;
  };
  scaleBar?: {
    physicalLength: number;
    unit: 'nm' | 'um' | 'mm';
    barWidthPreviewPx: number;
    label: string;
  };
  coordinateTicks: {
    xTicksRawPx: number[];
    yTicksRawPx: number[];
  };
  estimatedVisionTokens: VisionTokenEstimate;
  previewToRawPx: (previewX: number, previewY: number) => { xPx: number; yPx: number };
  rawToPreviewPx: (rawX: number, rawY: number) => { xPx: number; yPx: number };
}

export function estimateVisionTokens(widthPx: number, heightPx: number): VisionTokenEstimate {
  // OpenAI high-detail: fit within 2048x2048, scale short side <= 768, 85 + 170 * 512px tiles
  let oW = widthPx;
  let oH = heightPx;
  if (Math.max(oW, oH) > 2048) {
    const s = 2048 / Math.max(oW, oH);
    oW *= s;
    oH *= s;
  }
  if (Math.min(oW, oH) > 768) {
    const s = 768 / Math.min(oW, oH);
    oW *= s;
    oH *= s;
  }
  const openaiTiles = Math.ceil(oW / 512) * Math.ceil(oH / 512);
  const openaiHighDetail = 85 + 170 * openaiTiles;

  // Anthropic Claude: (W * H) / 750
  const anthropicClaude = Math.ceil((widthPx * heightPx) / 750);

  // Google Gemini: 258 * ceil(W / 768) * ceil(H / 768)
  const googleGemini = 258 * Math.ceil(widthPx / 768) * Math.ceil(heightPx / 768);

  return { openaiHighDetail, anthropicClaude, googleGemini };
}

function buildLinearTicks(maxVal: number, divisions = 4): number[] {
  const ticks: number[] = [];
  for (let i = 0; i <= divisions; i += 1) {
    ticks.push(Math.round((maxVal * i) / divisions));
  }
  return ticks;
}

/**
 * Builds calibration-anchored, token-budgeted preview metadata (defaulting to `512px`
 * max dimension = ~255 OpenAI / ~350 Claude / 258 Gemini tokens) with exact raw<->preview
 * coordinate mapping so VLMs never hallucinate physical scale or coordinates.
 */
export function buildAnnotatedPreviewMeta(input: AnnotatedPreviewInput): AnnotatedPreviewMeta {
  if (input.rawWidthPx <= 0 || input.rawHeightPx <= 0) {
    throw new RangeError('rawWidthPx and rawHeightPx must be positive integers.');
  }
  const maxDimPx = input.maxDimPx ?? 512;
  const maxRaw = Math.max(input.rawWidthPx, input.rawHeightPx);
  const scaleFactor = Math.min(1, maxDimPx / maxRaw);
  const previewWidthPx = Math.max(1, Math.round(input.rawWidthPx * scaleFactor));
  const previewHeightPx = Math.max(1, Math.round(input.rawHeightPx * scaleFactor));

  let scaleBar: AnnotatedPreviewMeta['scaleBar'];
  if (input.physicalSizeUmPerPx && input.physicalSizeUmPerPx > 0) {
    const opt = computeOptimalScaleBar(previewWidthPx, input.rawWidthPx, input.physicalSizeUmPerPx);
    scaleBar = {
      physicalLength: opt.scaleBar.physicalLength,
      unit: opt.scaleBar.unit,
      barWidthPreviewPx: Math.max(4, Math.round(opt.barWidthMm)),
      label: `${opt.scaleBar.physicalLength} ${opt.scaleBar.unit === 'um' ? 'µm' : opt.scaleBar.unit}`,
    };
  }

  const lutName = input.lutName ?? 'grayscale';
  const chPrefix = input.channelName ? `${input.channelName}: ` : '';
  const lutRampLabel = `${chPrefix}${Math.round(input.displayMinAdu)} – ${Math.round(input.displayMaxAdu)} ADU (${input.bitDepth}-bit linear, ${lutName})`;

  return {
    rawWidthPx: input.rawWidthPx,
    rawHeightPx: input.rawHeightPx,
    previewWidthPx,
    previewHeightPx,
    maxDimPx,
    scaleFactor,
    footerHeightPx: 36,
    lutRampLabel,
    lutName,
    saturationOverlay: {
      enabled: true,
      saturatedFraction: input.saturatedFraction,
      saturatedPercentLabel: `${(input.saturatedFraction * 100).toFixed(2)}% clipped`,
      clipHighlightHex: '#FF00FF',
    },
    scaleBar,
    coordinateTicks: {
      xTicksRawPx: buildLinearTicks(input.rawWidthPx, 4),
      yTicksRawPx: buildLinearTicks(input.rawHeightPx, 4),
    },
    estimatedVisionTokens: estimateVisionTokens(previewWidthPx, previewHeightPx),
    previewToRawPx: (previewX: number, previewY: number) => ({
      xPx: Number((previewX / scaleFactor).toFixed(2)),
      yPx: Number((previewY / scaleFactor).toFixed(2)),
    }),
    rawToPreviewPx: (rawX: number, rawY: number) => ({
      xPx: Number((rawX * scaleFactor).toFixed(2)),
      yPx: Number((rawY * scaleFactor).toFixed(2)),
    }),
  };
}

// ---------------------------------------------------------------------------
// Deterministic RecipeV1 & HITL Proposal Parser
// ---------------------------------------------------------------------------

export interface ParsedAiProposalResult {
  recipe?: RecipeV1;
  proposal?: AiCopilotProposal;
  rawJson: unknown;
}

function extractJsonBlock(text: string): string {
  const trimmed = text.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    return fenced[1].trim();
  }
  const firstBrace = trimmed.indexOf('{');
  const lastBrace = trimmed.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }
  return trimmed;
}

const AI_FORBIDDEN_RETOUCH_BASENAMES = [
  'clone_stamp',
  'healing_brush',
  'spot_healing',
  'content_aware',
  'local_dodge_burn',
  'eraser',
  'genai_inpaint',
] as const;

function isAiProposalOpForbidden(op: string): boolean {
  const trimmed = op.trim();
  const lower = trimmed.toLowerCase();
  const stripped = lower.replace(/^(?:display|retouch)\./, '');
  if (
    isForbiddenRetouchOp(trimmed) ||
    isForbiddenRetouchOp(stripped) ||
    lower.startsWith('display.') ||
    lower.startsWith('retouch.')
  ) {
    return true;
  }
  if (stripped === 'patch' || /(?:^|[._-])patch(?:$|[._-])/.test(stripped)) {
    return true;
  }
  return AI_FORBIDDEN_RETOUCH_BASENAMES.some(
    (forbidden) => stripped === forbidden || stripped.includes(forbidden),
  );
}

function assertNoForbiddenOpsInRecipeCandidate(candidate: Record<string, unknown>): void {
  const steps = candidate['steps'];
  if (!Array.isArray(steps)) return;
  for (const step of steps) {
    if (step && typeof step === 'object' && typeof (step as Record<string, unknown>)['op'] === 'string') {
      const op = String((step as Record<string, unknown>)['op']);
      if (isAiProposalOpForbidden(op)) {
        throw new FirewallViolationError(
          `AI proposal attempted forbidden operation "${op}" inside RecipeV1.`,
          { op },
        );
      }
    }
  }
}

/**
 * Deterministically parses LLM output into a validated `RecipeV1` and/or `AiCopilotProposal`:
 * - Rejects any hallucinated forbidden retouching or `display.*` op (`FirewallViolationError`)
 * - Strictly enforces HITL `status: "proposed"` and strips forged human review fields
 */
export function parseAiRecipeProposal(rawResponseText: string): ParsedAiProposalResult {
  const jsonText = extractJsonBlock(rawResponseText);
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(
      `Failed to parse AI response as JSON: ${err instanceof Error ? err.message : String(err)}`,
    );
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('AI response JSON must be an object containing a RecipeV1 and/or AiCopilotProposal.');
  }

  const obj = parsed as Record<string, unknown>;
  let recipe: RecipeV1 | undefined;
  let proposal: AiCopilotProposal | undefined;

  // Case 1: Direct RecipeV1 object
  if (obj['schemaVersion'] === 'bioimg-recipe-v1') {
    assertNoForbiddenOpsInRecipeCandidate(obj);
    recipe = RecipeV1Schema.parse(obj);
  }

  // Case 2: Direct AiCopilotProposal object
  if (typeof obj['proposalId'] === 'string' && typeof obj['targetAssetId'] === 'string') {
    if (obj['proposedRecipeStep'] && typeof obj['proposedRecipeStep'] === 'object') {
      const stepOp = (obj['proposedRecipeStep'] as Record<string, unknown>)['op'];
      if (typeof stepOp === 'string' && isAiProposalOpForbidden(stepOp)) {
        throw new FirewallViolationError(
          `AI proposal attempted forbidden operation "${stepOp}".`,
          { op: stepOp },
        );
      }
    }
    // Always enforce status = 'proposed' and strip any LLM-forged HITL review audit fields!
    proposal = AiCopilotProposalSchema.parse({
      ...obj,
      status: 'proposed',
      reviewedAt: undefined,
      reviewedBy: undefined,
      humanEditNote: undefined,
    });
  }

  // Case 3: Envelope `{ recipe?: ..., proposal?: ... }`
  if (obj['recipe'] && typeof obj['recipe'] === 'object') {
    const rc = obj['recipe'] as Record<string, unknown>;
    assertNoForbiddenOpsInRecipeCandidate(rc);
    recipe = RecipeV1Schema.parse(rc);
  }
  if (obj['proposal'] && typeof obj['proposal'] === 'object') {
    const propObj = obj['proposal'] as Record<string, unknown>;
    if (propObj['proposedRecipeStep'] && typeof propObj['proposedRecipeStep'] === 'object') {
      const stepOp = (propObj['proposedRecipeStep'] as Record<string, unknown>)['op'];
      if (typeof stepOp === 'string' && isAiProposalOpForbidden(stepOp)) {
        throw new FirewallViolationError(
          `AI proposal attempted forbidden operation "${stepOp}".`,
          { op: stepOp },
        );
      }
    }
    proposal = AiCopilotProposalSchema.parse({
      ...propObj,
      status: 'proposed',
      reviewedAt: undefined,
      reviewedBy: undefined,
      humanEditNote: undefined,
    });
  }

  if (!recipe && !proposal) {
    throw new Error(
      'AI response JSON did not match RecipeV1 or AiCopilotProposal schema.',
    );
  }

  return { recipe, proposal, rawJson: parsed };
}

// ---------------------------------------------------------------------------
// Local Model Probing & Personal Subscription CLI Bridge Probing
// ---------------------------------------------------------------------------

export type FetchLike = (
  input: string | URL,
  init?: RequestInit,
) => Promise<{
  ok: boolean;
  status: number;
  statusText: string;
  json(): Promise<unknown>;
  text(): Promise<string>;
}>;

export interface LocalModelInfo {
  name: string;
  visionCapable: boolean;
  sizeBytes?: number;
  recommendedNumCtx: number;
}

export interface LocalProbeResult {
  reachable: boolean;
  runtime: 'ollama' | 'lm_studio' | 'vllm';
  baseUrl: string;
  models: LocalModelInfo[];
  error?: string;
}

export interface PersonalCliBridgeStatus {
  reachable: boolean;
  bridgeUrl: string;
  detectedClis: Array<{
    cli: 'claude' | 'codex' | 'gemini' | 'ollama';
    installed: boolean;
    version?: string;
    path?: string;
    binaryPath?: string | null;
    authenticatedHint?: 'likely_signed_in' | 'needs_login' | 'unknown';
    allowedUnderCurrentPrivacy?: boolean;
    blockedReason?: string;
  }>;
  error?: string;
}

const VISION_MODEL_HINT = /(vl|vision|gemma3|gemma-3|llava|minicpm-v|pixtral|qwen2\.5vl|qwen3-vl|moondream)/i;

export async function probeLocalModels(
  options: {
    runtime?: 'ollama' | 'lm_studio' | 'vllm';
    baseUrl?: string;
    fetchImpl?: FetchLike;
  } = {},
): Promise<LocalProbeResult> {
  const runtime = options.runtime ?? 'ollama';
  const baseUrl = (options.baseUrl ?? DEFAULT_OLLAMA_URL).replace(/\/+$/, '');
  if (!isLoopbackUrl(baseUrl)) {
    throw new PrivacyAirgapError(
      `Local model probe requires a loopback URL (127.0.0.1 / localhost / [::1]); received "${baseUrl}".`,
      baseUrl,
    );
  }

  const fetchFn = options.fetchImpl ?? (globalThis.fetch as unknown as FetchLike);
  const endpoint = runtime === 'ollama' ? `${baseUrl}/api/tags` : `${baseUrl}/v1/models`;

  try {
    const res = await fetchFn(endpoint, { method: 'GET', redirect: 'error' });
    if (!res.ok) {
      return { reachable: false, runtime, baseUrl, models: [], error: `HTTP ${res.status} ${res.statusText}` };
    }
    const body = (await res.json()) as {
      models?: Array<{ name?: string; size?: number }>;
      data?: Array<{ id?: string }>;
    };
    const rawList =
      runtime === 'ollama'
        ? (body.models ?? []).map((m) => ({ name: m.name ?? '', sizeBytes: m.size }))
        : (body.data ?? []).map((m) => ({ name: m.id ?? '', sizeBytes: undefined }));

    const models: LocalModelInfo[] = rawList
      .filter((m) => m.name.length > 0)
      .map((m) => ({
        name: m.name,
        visionCapable: VISION_MODEL_HINT.test(m.name),
        sizeBytes: m.sizeBytes,
        recommendedNumCtx: MIN_LOCAL_NUM_CTX,
      }));

    return { reachable: true, runtime, baseUrl, models };
  } catch (err) {
    return {
      reachable: false,
      runtime,
      baseUrl,
      models: [],
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export async function probePersonalCliBridge(options: {
  bridgeBaseUrl?: string;
  bearerToken?: string;
  fetchImpl?: FetchLike;
} = {}): Promise<PersonalCliBridgeStatus> {
  const baseUrl = (options.bridgeBaseUrl ?? DEFAULT_LOCAL_BRIDGE_URL).replace(/\/+$/, '');
  if (!isLoopbackUrl(baseUrl)) {
    throw new PrivacyAirgapError(
      `Personal subscription CLI bridge must bind strictly to loopback; rejected "${baseUrl}".`,
      baseUrl,
    );
  }
  const fetchFn = options.fetchImpl ?? (globalThis.fetch as unknown as FetchLike);
  const headers: Record<string, string> = {};
  if (options.bearerToken) {
    headers['Authorization'] = `Bearer ${options.bearerToken}`;
  }

  try {
    const res = await fetchFn(`${baseUrl}/api/ai-cli/status`, { method: 'GET', headers, redirect: 'error' });
    if (!res.ok) {
      return {
        reachable: false,
        bridgeUrl: baseUrl,
        detectedClis: [],
        error: `HTTP ${res.status} ${res.statusText}`,
      };
    }
    const data = (await res.json()) as {
      clis?: PersonalCliBridgeStatus['detectedClis'];
      detectedClis?: PersonalCliBridgeStatus['detectedClis'];
      tools?: Array<{
        tool?: string;
        available?: boolean;
        resolved_path?: string | null;
        version?: string | null;
        authenticated_hint?: boolean;
        auth_hint?: string;
      }>;
    };
    const VALID_CLIS = new Set(['claude', 'codex', 'gemini', 'ollama']);
    const normalizeAuthHint = (
      rawHint?: string,
      boolHint?: boolean,
    ): 'likely_signed_in' | 'needs_login' | 'unknown' => {
      if (rawHint === 'likely_signed_in' || rawHint === 'needs_login' || rawHint === 'unknown') {
        return rawHint;
      }
      if (boolHint === true) return 'likely_signed_in';
      return 'unknown';
    };

    const detectedClis: PersonalCliBridgeStatus['detectedClis'] =
      data.detectedClis ??
      data.clis ??
      (Array.isArray(data.tools)
        ? data.tools
            .filter((t): t is NonNullable<typeof t> & { tool: 'claude' | 'codex' | 'gemini' | 'ollama' } =>
              typeof t?.tool === 'string' && VALID_CLIS.has(t.tool),
            )
            .map((t) => ({
              cli: t.tool,
              installed: Boolean(t.available),
              version: typeof t.version === 'string' ? t.version : undefined,
              path: typeof t.resolved_path === 'string' ? t.resolved_path : undefined,
              binaryPath: typeof t.resolved_path === 'string' ? t.resolved_path : null,
              authenticatedHint: normalizeAuthHint(t.auth_hint, t.authenticated_hint),
            }))
        : []);

    return {
      reachable: true,
      bridgeUrl: baseUrl,
      detectedClis,
    };
  } catch (err) {
    return {
      reachable: false,
      bridgeUrl: baseUrl,
      detectedClis: [],
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

// ---------------------------------------------------------------------------
// Unified Personal AI Subscription & Local AI Client
// ---------------------------------------------------------------------------

export interface PixelogyAiClientOptions {
  provider: AiProviderConfig;
  /** Active workspace privacy tier; always takes the MORE restrictive tier if stricter than provider.privacyTier */
  privacyTier?: PrivacyTier;
  /** Loopback URL for Pixelogy's Personal Subscription CLI Bridge (`http://127.0.0.1:47851`) */
  cliBridgeBaseUrl?: string;
  /** Owner-only `0600` bearer token from `~/.pixelogy/mcp-token` or `desktop-runtime.json` */
  cliBridgeToken?: string;
  /** Direct user-supplied API key (never logged or serialized) */
  apiKey?: string;
  /** Injectable fetch implementation for deterministic unit tests */
  fetchImpl?: FetchLike;
}

export interface AiCompletionRequest {
  prompt: string;
  systemPrompt?: string;
  /** Optional scrubbed numeric/acquisition context (auto-scrubbed in metrics_only/airgapped tiers) */
  metadataContext?: Record<string, unknown>;
  /** Optional base64 PNG preview (hard-blocked under `metrics_only_redaction` for non-local providers) */
  imagePreviewBase64?: string;
  imagePreviewMimeType?: 'image/png' | 'image/jpeg';
  /** Optional local image path attached for Personal CLI Bridge (e.g. local `ollama` vision) */
  imagePath?: string;
  /** Optional dry-run flag for Personal CLI Bridge policy validation without executing subprocess */
  dryRun?: boolean;
  previewMeta?: AnnotatedPreviewMeta;
  temperature?: number;
  maxTokens?: number;
}

export interface AiCompletionResponse {
  text: string;
  providerMode: AiProviderConfig['mode'];
  model: string;
  privacyTier: PrivacyTier;
  pixelBlockSent: boolean;
  phiScrubbed: boolean;
  effectiveNumCtx?: number;
  endpointUrl: string;
  parsedProposal?: ParsedAiProposalResult;
}

const PRIVACY_RANK: Record<PrivacyTier, number> = {
  open_local_default: 0,
  metrics_only_redaction: 1,
  airgapped_local_only: 2,
};

function stricterPrivacyTier(a: PrivacyTier, b: PrivacyTier): PrivacyTier {
  return PRIVACY_RANK[a] >= PRIVACY_RANK[b] ? a : b;
}

export class PixelogyAiClient {
  private readonly provider: AiProviderConfig;
  private readonly privacyTier: PrivacyTier;
  private readonly cliBridgeBaseUrl: string;
  private readonly cliBridgeToken?: string;
  private readonly apiKey?: string;
  private readonly fetchFn: FetchLike;

  constructor(options: PixelogyAiClientOptions) {
    this.provider = AiProviderConfigSchema.parse(options.provider);
    this.privacyTier = options.privacyTier
      ? stricterPrivacyTier(options.privacyTier, this.provider.privacyTier)
      : this.provider.privacyTier;
    this.cliBridgeBaseUrl = (options.cliBridgeBaseUrl ?? DEFAULT_LOCAL_BRIDGE_URL).replace(/\/+$/, '');
    this.cliBridgeToken = options.cliBridgeToken;
    this.apiKey = options.apiKey;
    this.fetchFn = options.fetchImpl ?? (globalThis.fetch as unknown as FetchLike);
  }

  getEffectivePrivacyTier(): PrivacyTier {
    return this.privacyTier;
  }

  getProviderConfig(): AiProviderConfig {
    return this.provider;
  }

  async complete(request: AiCompletionRequest): Promise<AiCompletionResponse> {
    const hasExplicitImageBlock = Boolean(request.imagePreviewBase64);
    const hasImagePathAttachment = Boolean(request.imagePath && request.imagePath.trim().length > 0);
    const hasEmbeddedPixelUri =
      containsEmbeddedImageDataUri(request.prompt) ||
      containsEmbeddedImageDataUri(request.systemPrompt) ||
      containsEmbeddedImageDataUri(request.metadataContext) ||
      containsEmbeddedImageDataUri(request.previewMeta);
    const hasPixelAttachment = hasExplicitImageBlock || hasImagePathAttachment || hasEmbeddedPixelUri;
    const phiScrubbed = this.privacyTier !== 'open_local_default';

    const safePrompt = phiScrubbed ? scrubPhiMetadata(request.prompt) : request.prompt;
    const safeSystemPrompt =
      request.systemPrompt !== undefined
        ? phiScrubbed
          ? scrubPhiMetadata(request.systemPrompt)
          : request.systemPrompt
        : undefined;
    const safeMetadata = request.metadataContext
      ? phiScrubbed
        ? scrubPhiMetadata(request.metadataContext)
        : request.metadataContext
      : undefined;

    const contextBlock = safeMetadata
      ? `\n\n[Metadata Context]\n${JSON.stringify(safeMetadata)}`
      : '';
    const rawPreviewAnchor = request.previewMeta
      ? `\n\n[Preview Calibration: ${request.previewMeta.previewWidthPx}x${request.previewMeta.previewHeightPx}px from ${request.previewMeta.rawWidthPx}x${request.previewMeta.rawHeightPx}px; ${request.previewMeta.lutRampLabel}; ${request.previewMeta.saturationOverlay.saturatedPercentLabel}${request.previewMeta.scaleBar ? `; scaleBar=${request.previewMeta.scaleBar.label}` : ''}]`
      : '';
    const previewAnchor = phiScrubbed ? scrubPhiMetadata(rawPreviewAnchor) : rawPreviewAnchor;
    const fullPrompt = `${safePrompt}${previewAnchor}${contextBlock}`;
    const effectiveRequest: AiCompletionRequest = {
      ...request,
      prompt: safePrompt,
      systemPrompt: safeSystemPrompt,
      metadataContext: safeMetadata,
    };

    if (this.provider.mode === 'mcp_host_connector') {
      enforcePrivacyShield({
        privacyTier: this.privacyTier,
        provider: this.provider,
        targetUrl: this.provider.endpointUrl,
        hasPixelAttachment,
      });
      throw new Error(
        `Provider mode "mcp_host_connector" (${this.provider.host}) is host-initiated via MCP STDIO/HTTP; invoke tools from the host or switch to cli_subscription_bridge / local_endpoint / direct_api.`,
      );
    }

    if (this.provider.mode === 'cli_subscription_bridge') {
      return this.callPersonalCliBridge(
        fullPrompt,
        effectiveRequest,
        hasPixelAttachment,
        hasExplicitImageBlock,
        phiScrubbed,
      );
    }

    if (this.provider.mode === 'local_endpoint') {
      return this.callLocalEndpoint(
        fullPrompt,
        effectiveRequest,
        hasPixelAttachment,
        hasExplicitImageBlock,
        phiScrubbed,
      );
    }

    return this.callDirectApi(
      fullPrompt,
      effectiveRequest,
      hasPixelAttachment,
      hasExplicitImageBlock,
      phiScrubbed,
    );
  }

  /**
   * Convenience method requesting a structured `RecipeV1` / `AiCopilotProposal`
   * and deterministically parsing & firewall-checking the result.
   */
  async requestRecipeProposal(request: AiCompletionRequest): Promise<AiCompletionResponse> {
    const systemPrompt =
      request.systemPrompt ??
      'You are a scientific bio-imaging copilot for Pixelogy. Return ONLY valid JSON matching RecipeV1 or AiCopilotProposal. Never propose pixel-retouching tools (clone stamp, healing brush, GenAI inpaint) or display.* nodes in quant_dag. All overlay/recipe proposals MUST use status "proposed".';
    const response = await this.complete({ ...request, systemPrompt });
    response.parsedProposal = parseAiRecipeProposal(response.text);
    return response;
  }

  private async callPersonalCliBridge(
    fullPrompt: string,
    request: AiCompletionRequest,
    hasPixelAttachment: boolean,
    hasExplicitImageBlock: boolean,
    phiScrubbed: boolean,
  ): Promise<AiCompletionResponse> {
    if (this.provider.mode !== 'cli_subscription_bridge') {
      throw new Error('Internal mode mismatch');
    }
    const endpointUrl = `${this.cliBridgeBaseUrl}/api/ai-cli`;
    enforcePrivacyShield({
      privacyTier: this.privacyTier,
      provider: this.provider,
      targetUrl: endpointUrl,
      hasPixelAttachment,
    });
    if (!isLoopbackUrl(endpointUrl)) {
      throw new PrivacyAirgapError(
        `Personal CLI bridge must strictly target loopback; rejected "${endpointUrl}".`,
        endpointUrl,
      );
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.cliBridgeToken) {
      headers['Authorization'] = `Bearer ${this.cliBridgeToken}`;
    }

    const bodyPayload: Record<string, unknown> = {
      tool: this.provider.cli,
      prompt: fullPrompt,
      privacy_tier: this.privacyTier,
      has_image_attachment: hasPixelAttachment,
      dry_run: request.dryRun ?? false,
    };
    if (this.provider.model !== undefined) {
      bodyPayload['model'] = this.provider.model;
    }
    if (this.provider.cli !== 'ollama' && this.provider.effort) {
      const normalizedEffort = normalizeEffortForOptions(
        CLI_EFFORT_OPTIONS[this.provider.cli],
        this.provider.effort,
      );
      if (normalizedEffort !== 'default') {
        bodyPayload['effort'] = normalizedEffort;
      }
    }
    if (request.systemPrompt !== undefined) {
      bodyPayload['system_prompt'] = request.systemPrompt;
    }
    if (request.imagePath !== undefined) {
      bodyPayload['image_path'] = request.imagePath;
    }
    if (hasExplicitImageBlock) {
      bodyPayload['imagePreviewBase64'] = request.imagePreviewBase64;
      bodyPayload['imagePreviewMimeType'] = request.imagePreviewMimeType ?? 'image/png';
    }

    const res = await this.fetchFn(endpointUrl, {
      method: 'POST',
      headers,
      redirect: 'error',
      body: JSON.stringify(bodyPayload),
    });
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(
        formatRedactedHttpError(
          `Personal CLI bridge (${this.provider.cli})`,
          res.status,
          errText,
          [this.cliBridgeToken, this.apiKey],
        ),
      );
    }
    const json = (await res.json()) as {
      text?: string;
      stdout?: string;
      output?: string;
      content?: string;
      model?: string;
      executed?: boolean;
      exit_code?: number | null;
      stderr?: string;
    };
    if (json.executed && json.exit_code !== 0) {
      const codeLabel =
        json.exit_code === null || json.exit_code === undefined ? 'unknown' : String(json.exit_code);
      const rawStderr =
        typeof json.stderr === 'string' && json.stderr.trim().length > 0
          ? redactAiSecrets(json.stderr.trim(), [this.cliBridgeToken, this.apiKey]).slice(0, 300)
          : '';
      const stderrDetail = rawStderr.length > 0 ? `: ${rawStderr}` : '';
      throw new Error(
        `Personal CLI bridge (${this.provider.cli}) exited with code ${codeLabel}${stderrDetail}`,
      );
    }
    const imageAttachmentTransmitted =
      Boolean(request.imagePath && request.imagePath.trim().length > 0) && json.executed !== false;
    return {
      text: json.text ?? json.stdout ?? json.output ?? json.content ?? '',
      providerMode: 'cli_subscription_bridge',
      model: json.model ?? this.provider.model ?? this.provider.cli,
      privacyTier: this.privacyTier,
      pixelBlockSent: imageAttachmentTransmitted,
      phiScrubbed,
      endpointUrl,
    };
  }

  private async callLocalEndpoint(
    fullPrompt: string,
    request: AiCompletionRequest,
    hasPixelAttachment: boolean,
    hasExplicitImageBlock: boolean,
    phiScrubbed: boolean,
  ): Promise<AiCompletionResponse> {
    if (this.provider.mode !== 'local_endpoint') {
      throw new Error('Internal mode mismatch');
    }
    const baseUrl = this.provider.baseUrl.replace(/\/+$/, '');
    const effectiveNumCtx = Math.max(MIN_LOCAL_NUM_CTX, this.provider.numCtx ?? MIN_LOCAL_NUM_CTX);

    if (this.provider.runtime === 'ollama') {
      const endpointUrl = `${baseUrl}/api/chat`;
      enforcePrivacyShield({
        privacyTier: this.privacyTier,
        provider: this.provider,
        targetUrl: endpointUrl,
        hasPixelAttachment,
      });

      const messages: Array<Record<string, unknown>> = [];
      if (request.systemPrompt) {
        messages.push({ role: 'system', content: request.systemPrompt });
      }
      const userMsg: Record<string, unknown> = { role: 'user', content: fullPrompt };
      if (hasExplicitImageBlock) {
        userMsg['images'] = [request.imagePreviewBase64];
      }
      messages.push(userMsg);

      const res = await this.fetchFn(endpointUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        redirect: 'error',
        body: JSON.stringify({
          model: this.provider.model,
          stream: false,
          messages,
          options: {
            num_ctx: effectiveNumCtx,
            temperature: request.temperature ?? 0.1,
          },
        }),
      });
      if (!res.ok) {
        throw new Error(
          formatRedactedHttpError('Local Ollama request', res.status, await res.text(), [
            this.cliBridgeToken,
            this.apiKey,
          ]),
        );
      }
      const data = (await res.json()) as { message?: { content?: string }; response?: string };
      return {
        text: data.message?.content ?? data.response ?? '',
        providerMode: 'local_endpoint',
        model: this.provider.model,
        privacyTier: this.privacyTier,
        pixelBlockSent: hasPixelAttachment,
        phiScrubbed,
        effectiveNumCtx,
        endpointUrl,
      };
    }

    // LM Studio / vLLM OpenAI-compatible local endpoint
    const endpointUrl = `${baseUrl}/v1/chat/completions`;
    enforcePrivacyShield({
      privacyTier: this.privacyTier,
      provider: this.provider,
      targetUrl: endpointUrl,
      hasPixelAttachment,
    });

    const userContent: unknown = hasExplicitImageBlock
      ? [
          { type: 'text', text: fullPrompt },
          {
            type: 'image_url',
            image_url: {
              url: `data:${request.imagePreviewMimeType ?? 'image/png'};base64,${request.imagePreviewBase64}`,
            },
          },
        ]
      : fullPrompt;

    const messages: Array<Record<string, unknown>> = [];
    if (request.systemPrompt) {
      messages.push({ role: 'system', content: request.systemPrompt });
    }
    messages.push({ role: 'user', content: userContent });

    const res = await this.fetchFn(endpointUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      redirect: 'error',
      body: JSON.stringify({
        model: this.provider.model,
        messages,
        temperature: request.temperature ?? 0.1,
        max_tokens: request.maxTokens ?? 2048,
      }),
    });
    if (!res.ok) {
      throw new Error(
        formatRedactedHttpError(
          `Local ${this.provider.runtime} request`,
          res.status,
          await res.text(),
          [this.cliBridgeToken, this.apiKey],
        ),
      );
    }
    const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    return {
      text: data.choices?.[0]?.message?.content ?? '',
      providerMode: 'local_endpoint',
      model: this.provider.model,
      privacyTier: this.privacyTier,
      pixelBlockSent: hasPixelAttachment,
      phiScrubbed,
      effectiveNumCtx,
      endpointUrl,
    };
  }

  private async callDirectApi(
    fullPrompt: string,
    request: AiCompletionRequest,
    hasPixelAttachment: boolean,
    hasExplicitImageBlock: boolean,
    phiScrubbed: boolean,
  ): Promise<AiCompletionResponse> {
    if (this.provider.mode !== 'direct_api') {
      throw new Error('Internal mode mismatch');
    }

    const endpointUrl = this.resolveDirectEndpointUrl(this.provider);
    enforcePrivacyShield({
      privacyTier: this.privacyTier,
      provider: this.provider,
      targetUrl: endpointUrl,
      hasPixelAttachment,
    });

    const envKey =
      this.provider.apiKeyEnvVar && typeof process !== 'undefined'
        ? process.env[this.provider.apiKeyEnvVar]
        : undefined;
    const key = this.apiKey ?? envKey;
    if (!key) {
      throw new Error(
        `Missing API key for direct_api provider "${this.provider.provider}". Provide apiKey or set ${this.provider.apiKeyEnvVar ?? 'provider env var'}.`,
      );
    }

    const mime = request.imagePreviewMimeType ?? 'image/png';
    const normalizedEffort: AiEffortLevel = normalizeEffortForOptions(
      DIRECT_API_EFFORT_OPTIONS[this.provider.provider],
      this.provider.effort,
    );

    if (this.provider.provider === 'anthropic') {
      const contentBlocks: Array<Record<string, unknown>> = [];
      if (hasExplicitImageBlock) {
        contentBlocks.push({
          type: 'image',
          source: { type: 'base64', media_type: mime, data: request.imagePreviewBase64 },
        });
      }
      contentBlocks.push({ type: 'text', text: fullPrompt });

      const anthropicBody: Record<string, unknown> = {
        model: this.provider.model,
        max_tokens:
          normalizedEffort === 'default'
            ? (request.maxTokens ?? 2048)
            : Math.max(request.maxTokens ?? 2048, 8192),
        system: request.systemPrompt,
        messages: [{ role: 'user', content: contentBlocks }],
      };
      if (normalizedEffort !== 'default') {
        anthropicBody['thinking'] = { type: 'adaptive' };
        anthropicBody['output_config'] = { effort: normalizedEffort };
      }

      const res = await this.fetchFn(endpointUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': key,
          'anthropic-version': '2023-06-01',
        },
        redirect: 'error',
        body: JSON.stringify(anthropicBody),
      });
      if (!res.ok) {
        throw new Error(
          formatRedactedHttpError('Anthropic API', res.status, await res.text(), [
            key,
            this.cliBridgeToken,
          ]),
        );
      }
      const data = (await res.json()) as { content?: Array<{ type?: string; text?: string }> };
      const text = (data.content ?? [])
        .filter((b) => b.type === 'text' && typeof b.text === 'string')
        .map((b) => b.text)
        .join('\n');
      return {
        text,
        providerMode: 'direct_api',
        model: this.provider.model,
        privacyTier: this.privacyTier,
        pixelBlockSent: hasPixelAttachment,
        phiScrubbed,
        endpointUrl,
      };
    }

    if (this.provider.provider === 'gemini') {
      const parts: Array<Record<string, unknown>> = [];
      if (hasExplicitImageBlock) {
        parts.push({ inline_data: { mime_type: mime, data: request.imagePreviewBase64 } });
      }
      parts.push({ text: fullPrompt });

      const body: Record<string, unknown> = {
        contents: [{ role: 'user', parts }],
      };
      if (request.systemPrompt) {
        body['systemInstruction'] = { parts: [{ text: request.systemPrompt }] };
      }
      if (normalizedEffort !== 'default') {
        const gemini25Budgets: Record<Exclude<AiEffortLevel, 'default'>, number> = {
          minimal: 512,
          low: 1024,
          medium: 4096,
          high: 8192,
          xhigh: 16384,
          max: 24576,
        };
        const thinkingConfig = /^gemini-2\.5-/i.test(this.provider.model)
          ? { thinkingBudget: gemini25Budgets[normalizedEffort] }
          : { thinkingLevel: normalizedEffort.toUpperCase() };
        body['generationConfig'] = { thinkingConfig };
      }

      const res = await this.fetchFn(endpointUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': key,
        },
        redirect: 'error',
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        throw new Error(
          formatRedactedHttpError('Gemini API', res.status, await res.text(), [
            key,
            this.cliBridgeToken,
          ]),
        );
      }
      const data = (await res.json()) as {
        candidates?: Array<{ content?: { parts?: Array<{ text?: string; thought?: boolean }> } }>;
      };
      const partsOut = data.candidates?.[0]?.content?.parts ?? [];
      const nonThought = partsOut
        .filter((p) => !p.thought && typeof p.text === 'string')
        .map((p) => p.text ?? '')
        .join('\n');
      const text = nonThought || partsOut.map((p) => p.text ?? '').join('\n');
      return {
        text,
        providerMode: 'direct_api',
        model: this.provider.model,
        privacyTier: this.privacyTier,
        pixelBlockSent: hasPixelAttachment,
        phiScrubbed,
        endpointUrl,
      };
    }

    // OpenAI & OpenRouter (OpenAI-compatible chat/completions)
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${key}`,
    };
    if (this.provider.provider === 'openrouter') {
      headers['X-Title'] = 'Pixelogy';
    }
    const userContent: unknown = hasExplicitImageBlock
      ? [
          { type: 'text', text: fullPrompt },
          { type: 'image_url', image_url: { url: `data:${mime};base64,${request.imagePreviewBase64}` } },
        ]
      : fullPrompt;

    const messages: Array<Record<string, unknown>> = [];
    if (request.systemPrompt) {
      messages.push({ role: 'system', content: request.systemPrompt });
    }
    messages.push({ role: 'user', content: userContent });

    const openaiBody: Record<string, unknown> = {
      model: this.provider.model,
      messages,
      temperature: request.temperature ?? 0.1,
      max_tokens: request.maxTokens ?? 2048,
    };
    if (this.provider.provider === 'openai' && normalizedEffort !== 'default') {
      openaiBody['reasoning_effort'] = normalizedEffort;
    }

    const res = await this.fetchFn(endpointUrl, {
      method: 'POST',
      headers,
      redirect: 'error',
      body: JSON.stringify(openaiBody),
    });
    if (!res.ok) {
      throw new Error(
        formatRedactedHttpError(`${this.provider.provider} API`, res.status, await res.text(), [
          key,
          this.cliBridgeToken,
        ]),
      );
    }
    const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    return {
      text: data.choices?.[0]?.message?.content ?? '',
      providerMode: 'direct_api',
      model: this.provider.model,
      privacyTier: this.privacyTier,
      pixelBlockSent: hasPixelAttachment,
      phiScrubbed,
      endpointUrl,
    };
  }

  private resolveDirectEndpointUrl(
    provider: Extract<AiProviderConfig, { mode: 'direct_api' }>,
  ): string {
    if (provider.baseUrl) {
      return validateDirectApiEndpointUrl(provider.baseUrl);
    }
    switch (provider.provider) {
      case 'anthropic':
        return 'https://api.anthropic.com/v1/messages';
      case 'openai':
        return 'https://api.openai.com/v1/chat/completions';
      case 'gemini':
        return `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(provider.model)}:generateContent`;
      case 'openrouter':
        return 'https://openrouter.ai/api/v1/chat/completions';
    }
  }
}

const MAX_AI_HTTP_ERROR_SNIPPET = 300;

/**
 * Redacts literal & URL-encoded secrets, API key prefixes (`sk-`, `sk-ant-`, `AIza`, `ghp_`,
 * `github_pat_`, `ntn_`, `secret_`, `xoxb-`), `Bearer` tokens, and `x-api-key`/`api_key`
 * headers/assignments from HTTP error bodies and CLI subprocess output (P0-PX-3).
 */
export function redactAiSecrets(
  text: string,
  knownSecrets: Array<string | undefined> = [],
): string {
  let out = text;
  for (const raw of knownSecrets) {
    if (typeof raw !== 'string') continue;
    const trimmed = raw.trim();
    if (trimmed.length < 4) continue;
    out = out.split(trimmed).join('[REDACTED]');
    const encoded = encodeURIComponent(trimmed);
    if (encoded !== trimmed) {
      out = out.split(encoded).join('[REDACTED]');
    }
  }
  out = out.replace(/\b(Bearer)\s+[A-Za-z0-9._~+/=-]{6,}/gi, '$1 [REDACTED]');
  out = out.replace(/\b(x-api-key|x-goog-api-key)\s*[:=]\s*[^\s"',;]+/gi, '$1: [REDACTED]');
  out = out.replace(
    /\b(openai_api_key|anthropic_api_key|gemini_api_key|google_api_key|openrouter_api_key|api_key|apikey|access_token)\s*([:=])\s*("[^"]*"|'[^']*'|[^\s"',;]+)/gi,
    '$1$2[REDACTED]',
  );
  out = out.replace(/\bsk-ant-[A-Za-z0-9_-]{8,}/g, '[REDACTED]');
  out = out.replace(/\bsk-proj-[A-Za-z0-9_-]{8,}/g, '[REDACTED]');
  out = out.replace(/\bsk-[A-Za-z0-9_-]{16,}/g, '[REDACTED]');
  out = out.replace(/\bAIza[0-9A-Za-z_-]{20,}/g, '[REDACTED]');
  out = out.replace(/\b(?:ghp_|github_pat_|ntn_|secret_|xox[baprs]-)[A-Za-z0-9_-]{10,}/g, '[REDACTED]');
  return out;
}

function formatRedactedHttpError(
  label: string,
  status: number,
  rawBody: string,
  knownSecrets: Array<string | undefined>,
): string {
  const scrubbed = redactAiSecrets(rawBody, knownSecrets).replace(/\s+/g, ' ').trim();
  const truncated =
    scrubbed.length > MAX_AI_HTTP_ERROR_SNIPPET
      ? `${scrubbed.slice(0, MAX_AI_HTTP_ERROR_SNIPPET)}…`
      : scrubbed;
  return `${label} failed with HTTP ${status}: ${truncated}`;
}

function isDisallowedRemoteDirectHost(hostname: string): boolean {
  const raw = hostname.trim().toLowerCase().replace(/^\[|\]$/g, '');
  if (
    raw === '0.0.0.0' ||
    raw === '::' ||
    raw === '0:0:0:0:0:0:0:0' ||
    raw === 'metadata.google.internal' ||
    raw.endsWith('.internal')
  ) {
    return true;
  }
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(raw);
  if (ipv4) {
    const a = Number(ipv4[1]);
    const b = Number(ipv4[2]);
    const c = Number(ipv4[3]);
    const d = Number(ipv4[4]);
    if ([a, b, c, d].some((o) => o < 0 || o > 255)) return true;
    if (a === 127) return false; // loopback handled separately
    // Cloud metadata / link-local 169.254.0.0/16, private RFC-1918, CGNAT 100.64/10, 0.0.0.0/8
    if (
      a === 0 ||
      a === 10 ||
      a === 169 && b === 254 ||
      a === 192 && b === 168 ||
      a === 172 && b >= 16 && b <= 31 ||
      a === 100 && b >= 64 && b <= 127
    ) {
      return true;
    }
  }
  if (raw.includes(':')) {
    if (raw === '::1' || raw === '0:0:0:0:0:0:0:1') return false;
    if (
      raw.startsWith('fe8') ||
      raw.startsWith('fe9') ||
      raw.startsWith('fea') ||
      raw.startsWith('feb') ||
      raw.startsWith('fc') ||
      raw.startsWith('fd') ||
      raw.startsWith('::ffff:169.254.') ||
      raw.startsWith('::ffff:10.') ||
      raw.startsWith('::ffff:192.168.') ||
      raw.startsWith('::ffff:0.')
    ) {
      return true;
    }
  }
  return false;
}

export function validateDirectApiEndpointUrl(rawUrl: string): string {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(`INVALID_DIRECT_API_URL: Malformed direct_api baseUrl "${rawUrl}".`);
  }
  if (parsed.username || parsed.password) {
    throw new Error('INVALID_DIRECT_API_URL: Embedded credentials in direct_api baseUrl are forbidden.');
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '::1';
  if (parsed.protocol === 'http:') {
    if (!isLoopback) {
      throw new Error(
        `INSECURE_DIRECT_API_URL: Cleartext HTTP direct_api baseUrl "${rawUrl}" is forbidden for non-loopback hosts (use https://).`,
      );
    }
  } else if (parsed.protocol !== 'https:') {
    throw new Error(
      `INVALID_DIRECT_API_URL: Unsupported protocol "${parsed.protocol}" in direct_api baseUrl.`,
    );
  }
  if (!isLoopback && isDisallowedRemoteDirectHost(host)) {
    throw new Error(
      `SSRF_BLOCKED_DIRECT_API_URL: Refusing private, link-local, or cloud-metadata direct_api endpoint "${rawUrl}".`,
    );
  }
  return parsed.toString();
}

// ---------------------------------------------------------------------------
// Structured Scientific Copilot Context, Turn Parser & 6 Workflow Prompts
// ---------------------------------------------------------------------------

export const COPILOT_ACTION_KINDS = [
  'apply_lut',
  'set_detector_ceiling',
  'run_blot_lanes',
  'run_coloc',
  'run_histology',
  'run_segmentation',
  'run_reviewer2_audit',
  'apply_recipe',
  'export_python',
  'export_ijm',
  'handoff_sigcurve',
  'handoff_flowcyto',
] as const;

export const CopilotProposedActionKindSchema = z.enum(COPILOT_ACTION_KINDS);
export type CopilotProposedActionKind = z.infer<typeof CopilotProposedActionKindSchema>;

export const CopilotActionRiskLevelSchema = z.enum([
  'safe_display',
  'quant_param',
  'hitl_overlay',
  'export_handoff',
]);
export type CopilotActionRiskLevel = z.infer<typeof CopilotActionRiskLevelSchema>;

export const CopilotProposedActionSchema = z.object({
  actionId: z.string().min(1),
  kind: CopilotProposedActionKindSchema,
  title: z.string().min(1),
  rationale: z.string().min(1),
  riskLevel: CopilotActionRiskLevelSchema.default('quant_param'),
  status: z.literal('proposed').default('proposed'),
  payload: z.record(z.string(), z.unknown()).default({}),
  recipeStep: RecipeStepSchema.optional(),
});
export type CopilotProposedAction = z.infer<typeof CopilotProposedActionSchema>;

export const CopilotReadOnlyToolRequestSchema = z.object({
  tool: z.enum([
    'detect_lanes',
    'run_audit',
    'compute_coloc',
    'inspect_roi',
    'transpile_recipe',
    'check_bit_ceiling',
  ]),
  args: z.record(z.string(), z.unknown()).default({}),
});
export type CopilotReadOnlyToolRequest = z.infer<typeof CopilotReadOnlyToolRequestSchema>;

export const CopilotDraftTextSchema = z.object({
  kind: z.enum(['methods', 'figure_legend', 'rebuttal']),
  journalPreset: z.string().min(1).optional(),
  text: z.string().min(1),
  unverifiedPlaceholders: z.array(z.string()).default([]),
});
export type CopilotDraftText = z.infer<typeof CopilotDraftTextSchema>;

export const CopilotTurnResponseV1Schema = z.object({
  schemaVersion: z.literal('copilot-turn-v1').default('copilot-turn-v1'),
  summary: z.string().min(1),
  severity: z.enum(['info', 'warn', 'critical']).default('info'),
  followUps: z.array(z.string().min(1)).default([]),
  toolRequests: z.array(CopilotReadOnlyToolRequestSchema).default([]),
  proposedActions: z.array(CopilotProposedActionSchema).default([]),
  draftText: CopilotDraftTextSchema.optional(),
  recipeProposal: RecipeV1Schema.optional(),
  parsedFrom: z.enum(['structured_json', 'markdown_fallback']).default('structured_json'),
});
export type CopilotTurnResponseV1 = z.infer<typeof CopilotTurnResponseV1Schema>;

export interface CopilotRoiSummary {
  id: string;
  kind: string;
  label?: string;
  x: number;
  y: number;
  w: number;
  h: number;
  mean: number;
  peak: number;
  sum: number;
  isSaturated?: boolean;
  saturatedFraction?: number;
  zScore?: number;
  mwEstimate?: number;
  mwUnit?: 'kDa' | 'bp';
}

export interface CopilotAuditFindingSummary {
  ruleId: string;
  severity: 'error' | 'warning' | 'info' | 'pass';
  title?: string;
  message: string;
  remediation?: string;
}

export interface CopilotContextPack {
  modality: string;
  journalPreset?: JournalPresetId | string;
  biologicalReplicateN?: number;
  asset: {
    assetId?: string;
    filename?: string;
    uri?: string;
    dimensions: { x: number; y: number; z?: number; c?: number; t?: number };
    declaredBitDepth?: number;
    detectorCeiling?: number;
    pixelSizeUm?: number | null;
    sha256?: string;
    activeChannel?: string;
    activeChannelIndex?: number;
    activeZ?: number;
    projection?: string;
    displayOnly?: {
      min?: number;
      max?: number;
      gamma?: number;
      lut?: string;
      invert?: boolean;
      hiloEnabled?: boolean;
    };
    metadata?: Record<string, unknown>;
  };
  histogram?: {
    min: number;
    max: number;
    mean: number;
    std?: number;
    p01?: number;
    p05?: number;
    p50?: number;
    p95?: number;
    p99?: number;
    p999?: number;
    saturatedPixelCount: number;
    saturatedFraction: number;
    dynamicRangeUtilization?: number;
    estimatedSnr?: number;
    polarityHint?: 'dark_on_light' | 'bright_on_dark' | 'unknown';
  };
  quantSnapshot?: {
    blot?: Record<string, unknown>;
    fluorescence?: Record<string, unknown>;
    spatial?: Record<string, unknown>;
    histology?: Record<string, unknown>;
    assay?: Record<string, unknown>;
  };
  rois?: CopilotRoiSummary[];
  selectedRoiIndex?: number;
  audit?: {
    journalPreset: string;
    passed: boolean;
    errors: number;
    warnings: number;
    findings: CopilotAuditFindingSummary[];
  };
  recipeSteps?: Array<{
    stepId: string;
    op: string;
    params?: Record<string, unknown>;
  }>;
}

export type CopilotWorkflowMode =
  | 'diagnose'
  | 'resolve_finding'
  | 'draft_methods'
  | 'analysis_coach'
  | 'explain_roi'
  | 'nl_recipe'
  | 'general';

export interface CopilotDraftMethodsOptions {
  kind: 'methods' | 'figure_legend' | 'rebuttal';
  journalPreset?: JournalPresetId | string;
  targetFinding?: CopilotAuditFindingSummary;
  reviewerComment?: string;
}

export interface CopilotPromptBundle {
  mode: CopilotWorkflowMode;
  privacyTier: PrivacyTier;
  phiScrubbed: boolean;
  systemPrompt: string;
  userPrompt: string;
  sanitizedContext: CopilotContextPack;
}

const DEFAULT_RISK_FOR_KIND: Record<CopilotProposedActionKind, CopilotActionRiskLevel> = {
  apply_lut: 'safe_display',
  set_detector_ceiling: 'quant_param',
  run_blot_lanes: 'hitl_overlay',
  run_coloc: 'quant_param',
  run_histology: 'quant_param',
  run_segmentation: 'hitl_overlay',
  run_reviewer2_audit: 'safe_display',
  apply_recipe: 'quant_param',
  export_python: 'export_handoff',
  export_ijm: 'export_handoff',
  handoff_sigcurve: 'export_handoff',
  handoff_flowcyto: 'export_handoff',
};

function sanitizeContextFilename(filename: string | undefined, scrub: boolean): string | undefined {
  if (!filename || !scrub) return filename;
  const base = filename.replace(/\\/g, '/').split('/').pop() ?? filename;
  const dotIdx = base.lastIndexOf('.');
  const ext = dotIdx > 0 ? base.slice(dotIdx) : '';
  return `file_${sha256Hex(base).slice(0, 8)}${ext}`;
}

export function sanitizeCopilotContext(
  context: CopilotContextPack,
  privacyTier: PrivacyTier,
): CopilotContextPack {
  if (privacyTier === 'open_local_default') {
    return context;
  }
  const scrubbed = scrubPhiMetadata(context);
  return {
    ...scrubbed,
    asset: {
      ...scrubbed.asset,
      filename: sanitizeContextFilename(context.asset.filename, true),
    },
  };
}

function summarizeContextForPrompt(context: CopilotContextPack): string {
  const { asset, histogram, quantSnapshot, audit, rois, recipeSteps } = context;
  const compact: Record<string, unknown> = {
    modality: context.modality,
    journalPreset: context.journalPreset ?? audit?.journalPreset ?? 'nature',
    biologicalReplicateN:
      context.biologicalReplicateN !== undefined
        ? context.biologicalReplicateN
        : 'UNKNOWN (DO NOT HALLUCINATE; emit [N = ? biological replicates])',
    asset: {
      assetId: asset.assetId,
      filename: asset.filename,
      dimensions: asset.dimensions,
      declaredBitDepth: asset.declaredBitDepth,
      detectorCeiling: asset.detectorCeiling,
      pixelSizeUm: asset.pixelSizeUm ?? 'uncalibrated',
      sha256: asset.sha256,
      activeChannel: asset.activeChannel,
      activeZ: asset.activeZ,
      projection: asset.projection,
      displayOnly: asset.displayOnly,
    },
  };
  if (histogram) compact['histogram'] = histogram;
  if (quantSnapshot) compact['quantSnapshot'] = quantSnapshot;
  if (rois && rois.length > 0) {
    compact['rois'] = rois.slice(0, 24);
    compact['selectedRoiIndex'] = context.selectedRoiIndex;
  }
  if (audit) compact['audit'] = audit;
  if (recipeSteps && recipeSteps.length > 0) compact['recipeSteps'] = recipeSteps;
  return JSON.stringify(compact, null, 2);
}

/**
 * Builds a concise, deterministic scientific system prompt grounded in real Pixelogy
 * measurements, SHA-256 provenance, active Privacy Shield tier, and non-negotiable
 * scientific integrity firewalls.
 */
export function buildCopilotSystemPrompt(
  context: CopilotContextPack,
  mode: CopilotWorkflowMode | string,
  privacyTier: PrivacyTier,
): string {
  const safeContext = sanitizeCopilotContext(context, privacyTier);
  const sha = safeContext.asset.sha256 ?? 'unhashed';
  const repRule =
    safeContext.biologicalReplicateN !== undefined
      ? `Verified biological replicate count N = ${safeContext.biologicalReplicateN}. Cite this exact N and never conflate single cells/ROIs with biological replicates.`
      : 'Biological replicate count N is UNKNOWN. You MUST NEVER hallucinate or invent a biological replicate count N — always write the explicit placeholder `[N = ? biological replicates]`.';

  const privacyNote =
    privacyTier === 'airgapped_local_only'
      ? 'Privacy Tier: AIRGAPPED_LOCAL_ONLY (loopback local model only; zero cloud egress; PHI/paths redacted).'
      : privacyTier === 'metrics_only_redaction'
        ? 'Privacy Tier: METRICS_ONLY_REDACTION (zero raw pixels transmitted; paths/PHI scrubbed; reason strictly from numeric diagnostics).'
        : 'Privacy Tier: OPEN_LOCAL_DEFAULT (local-first; zero telemetry).';

  return [
    `You are Pixelogy Scientific Bio-Imaging Copilot (workflow mode: ${mode}).`,
    privacyNote,
    '',
    'NON-NEGOTIABLE SCIENTIFIC & SAFETY RULES:',
    `1. Ground every numeric claim strictly in the Ground-Truth Measurements below (Raw SHA-256: ${sha}). Never fabricate numbers, p-values, or calibration units.`,
    `2. ${repRule}`,
    '3. Raw sensor pixel buffers are immutable. Display LUT/contrast/gamma settings belong ONLY to display_dag and must NEVER enter quantitative RecipeV1 steps.',
    '4. NEVER propose destructive pixel-retouching tools (clone_stamp, healing_brush, patch, content_aware_fill, local_dodge_burn, eraser, genai_inpaint).',
    '5. NEVER waive or dismiss Reviewer #2 ERROR/WARNING findings (INT-001..INT-011) or unlock shared DisplayGroup contrast without human GUI sign-off.',
    '6. Every proposedAction MUST use `"status": "proposed"` for human scientist review.',
    '',
    'OUTPUT FORMAT:',
    'Respond with a fenced ```json block conforming to CopilotTurnResponseV1:',
    '```json',
    '{',
    '  "schemaVersion": "copilot-turn-v1",',
    '  "summary": "Concise plain-English scientific interpretation citing exact measured numbers.",',
    '  "severity": "info | warn | critical",',
    '  "followUps": ["2-3 specific next questions"],',
    '  "proposedActions": [',
    '    {',
    '      "actionId": "act_1",',
    `      "kind": "${COPILOT_ACTION_KINDS.join(' | ')}",`,
    '      "title": "Action button label",',
    '      "rationale": "Why this scientific step is recommended",',
    '      "riskLevel": "safe_display | quant_param | hitl_overlay | export_handoff",',
    '      "status": "proposed",',
    '      "payload": {}',
    '    }',
    '  ],',
    '  "draftText": { "kind": "methods | figure_legend | rebuttal", "journalPreset": "nature", "text": "...", "unverifiedPlaceholders": [] }',
    '}',
    '```',
    '',
    'GROUND-TRUTH CONTEXT PACK (deterministic Pixelogy Rust/WASM diagnostics):',
    summarizeContextForPrompt(safeContext),
  ].join('\n');
}

function unwrapClaudeEnvelopeIfNeeded(rawText: string): string {
  const trimmed = rawText.trim();
  if (!trimmed.startsWith('{')) return rawText;
  try {
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    if (
      obj &&
      typeof obj === 'object' &&
      !Array.isArray(obj) &&
      typeof obj['result'] === 'string' &&
      (obj['type'] === 'result' || obj['subtype'] === 'success' || 'session_id' in obj)
    ) {
      return obj['result'];
    }
  } catch {
    // Not a single JSON envelope
  }
  return rawText;
}

function validateAndNormalizeProposedAction(
  raw: unknown,
  idx: number,
): CopilotProposedAction | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }
  const obj = raw as Record<string, unknown>;
  const kindParsed = CopilotProposedActionKindSchema.safeParse(obj['kind']);
  if (!kindParsed.success) {
    return null;
  }
  const kind = kindParsed.data;

  // Inspect optional recipeStep for forbidden ops (throws FirewallViolationError immediately!)
  let recipeStep: RecipeStep | undefined;
  if (obj['recipeStep'] && typeof obj['recipeStep'] === 'object' && !Array.isArray(obj['recipeStep'])) {
    const stepObj = obj['recipeStep'] as Record<string, unknown>;
    if (typeof stepObj['op'] === 'string' && isAiProposalOpForbidden(stepObj['op'])) {
      throw new FirewallViolationError(
        `Copilot proposed action "${kind}" attempted forbidden operation "${stepObj['op']}".`,
        { kind, op: stepObj['op'] },
      );
    }
    const parsedStep = RecipeStepSchema.safeParse(stepObj);
    if (parsedStep.success) {
      recipeStep = parsedStep.data;
    }
  }

  const payload =
    obj['payload'] && typeof obj['payload'] === 'object' && !Array.isArray(obj['payload'])
      ? (obj['payload'] as Record<string, unknown>)
      : {};

  // Inspect apply_recipe payloads for forbidden ops, Display->Quant violations, and full RecipeV1Schema compliance
  if (kind === 'apply_recipe') {
    const hasNestedRecipe =
      payload['recipe'] !== undefined &&
      payload['recipe'] !== null &&
      typeof payload['recipe'] === 'object' &&
      !Array.isArray(payload['recipe']);
    const recipeCandidate = hasNestedRecipe
      ? (payload['recipe'] as Record<string, unknown>)
      : payload;
    assertNoForbiddenOpsInRecipeCandidate(recipeCandidate);
    const validatedRecipe = RecipeV1Schema.parse(recipeCandidate);
    if (hasNestedRecipe) {
      payload['recipe'] = validatedRecipe;
    } else {
      Object.assign(payload, validatedRecipe);
    }
  }

  const riskParsed = CopilotActionRiskLevelSchema.safeParse(obj['riskLevel']);
  return CopilotProposedActionSchema.parse({
    actionId:
      typeof obj['actionId'] === 'string' && obj['actionId'].trim().length > 0
        ? obj['actionId'].trim()
        : `act_${idx + 1}`,
    kind,
    title:
      typeof obj['title'] === 'string' && obj['title'].trim().length > 0
        ? obj['title'].trim()
        : kind,
    rationale:
      typeof obj['rationale'] === 'string' && obj['rationale'].trim().length > 0
        ? obj['rationale'].trim()
        : 'Suggested by Pixelogy Copilot for human review.',
    riskLevel: riskParsed.success ? riskParsed.data : DEFAULT_RISK_FOR_KIND[kind],
    status: 'proposed', // Always enforce HITL proposed status regardless of LLM output
    payload,
    recipeStep,
  });
}

function extractPlaceholdersFromText(text: string): string[] {
  const matches = text.match(/\[[^\]]*\?[^\]]*\]/g);
  return matches ? Array.from(new Set(matches)) : [];
}

/**
 * Tolerantly parses Copilot LLM output into `CopilotTurnResponseV1`:
 * - Unwraps accidental Claude CLI JSON result envelopes
 * - Extracts structured JSON action cards, `draftText`, and `recipeProposal`
 * - Strictly enforces Display->Quant & forbidden-retouch firewalls (`FirewallViolationError`)
 * - Always coerces proposed action status to `"proposed"`
 * - Degrades cleanly to plain prose (`parsedFrom: "markdown_fallback"`) when no JSON block is returned
 */
export function parseCopilotTurnResponse(rawText: string): CopilotTurnResponseV1 {
  const unwrapped = unwrapClaudeEnvelopeIfNeeded(rawText).trim();
  if (unwrapped.length === 0) {
    return CopilotTurnResponseV1Schema.parse({
      schemaVersion: 'copilot-turn-v1',
      summary: 'No response text was returned by the AI model.',
      severity: 'warn',
      followUps: [],
      toolRequests: [],
      proposedActions: [],
      parsedFrom: 'markdown_fallback',
    });
  }

  // Extract fenced JSON block or top-level JSON object
  const fencedMatch = unwrapped.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const proseOutsideFence = fencedMatch
    ? unwrapped.replace(fencedMatch[0], '').trim()
    : '';
  const candidateJson = fencedMatch?.[1]
    ? fencedMatch[1].trim()
    : extractJsonBlock(unwrapped);

  let parsedObj: unknown;
  try {
    parsedObj = JSON.parse(candidateJson);
  } catch {
    // Graceful fallback to plain Markdown prose when LLM didn't emit JSON
    return CopilotTurnResponseV1Schema.parse({
      schemaVersion: 'copilot-turn-v1',
      summary: unwrapped,
      severity: 'info',
      followUps: [],
      toolRequests: [],
      proposedActions: [],
      parsedFrom: 'markdown_fallback',
    });
  }

  if (!parsedObj || typeof parsedObj !== 'object' || Array.isArray(parsedObj)) {
    return CopilotTurnResponseV1Schema.parse({
      schemaVersion: 'copilot-turn-v1',
      summary: unwrapped,
      severity: 'info',
      followUps: [],
      toolRequests: [],
      proposedActions: [],
      parsedFrom: 'markdown_fallback',
    });
  }

  const obj = parsedObj as Record<string, unknown>;

  // If LLM emitted a bare RecipeV1 object directly, validate through firewall and wrap as apply_recipe action
  if (obj['schemaVersion'] === 'bioimg-recipe-v1') {
    const validated = parseAiRecipeProposal(candidateJson);
    const recipe = validated.recipe!;
    return CopilotTurnResponseV1Schema.parse({
      schemaVersion: 'copilot-turn-v1',
      summary: proseOutsideFence || `Compiled RecipeV1 "${recipe.name}" (${recipe.steps.length} deterministic steps).`,
      severity: 'info',
      followUps: ['Preview DAG steps before applying', 'Export standalone Python or ImageJ macro'],
      toolRequests: [],
      proposedActions: [
        {
          actionId: 'act_apply_recipe',
          kind: 'apply_recipe',
          title: `Apply recipe: ${recipe.name}`,
          rationale: 'Firewall-validated deterministic RecipeV1 ready for human approval.',
          riskLevel: 'quant_param',
          status: 'proposed',
          payload: { recipe },
        },
      ],
      recipeProposal: recipe,
      parsedFrom: 'structured_json',
    });
  }

  // Validate optional recipeProposal field (throws FirewallViolationError on forbidden ops!)
  let recipeProposal: RecipeV1 | undefined;
  if (obj['recipeProposal'] && typeof obj['recipeProposal'] === 'object') {
    const rc = obj['recipeProposal'] as Record<string, unknown>;
    assertNoForbiddenOpsInRecipeCandidate(rc);
    const parsedRecipe = RecipeV1Schema.safeParse(rc);
    if (parsedRecipe.success) {
      recipeProposal = parsedRecipe.data;
    }
  }

  // Validate proposedActions (throws FirewallViolationError on forbidden ops!)
  const proposedActions: CopilotProposedAction[] = [];
  if (Array.isArray(obj['proposedActions'])) {
    for (let i = 0; i < obj['proposedActions'].length; i += 1) {
      const normalized = validateAndNormalizeProposedAction(obj['proposedActions'][i], i);
      if (normalized) {
        proposedActions.push(normalized);
      }
    }
  }

  // Validate read-only toolRequests
  const toolRequests: CopilotReadOnlyToolRequest[] = [];
  if (Array.isArray(obj['toolRequests'])) {
    for (const rawReq of obj['toolRequests']) {
      const parsedReq = CopilotReadOnlyToolRequestSchema.safeParse(rawReq);
      if (parsedReq.success) {
        toolRequests.push(parsedReq.data);
      }
    }
  }

  // Validate optional draftText (Methods / Figure Legend / Rebuttal)
  let draftText: CopilotDraftText | undefined;
  if (obj['draftText'] && typeof obj['draftText'] === 'object' && !Array.isArray(obj['draftText'])) {
    const dt = obj['draftText'] as Record<string, unknown>;
    const rawDraftBody = typeof dt['text'] === 'string' ? dt['text'].trim() : '';
    if (rawDraftBody.length > 0) {
      const kind =
        dt['kind'] === 'figure_legend' || dt['kind'] === 'rebuttal' ? dt['kind'] : 'methods';
      const declaredPlaceholders = Array.isArray(dt['unverifiedPlaceholders'])
        ? dt['unverifiedPlaceholders'].filter((p): p is string => typeof p === 'string')
        : [];
      const detectedPlaceholders = extractPlaceholdersFromText(rawDraftBody);
      draftText = CopilotDraftTextSchema.parse({
        kind,
        journalPreset: typeof dt['journalPreset'] === 'string' ? dt['journalPreset'] : undefined,
        text: rawDraftBody,
        unverifiedPlaceholders: Array.from(
          new Set([...declaredPlaceholders, ...detectedPlaceholders]),
        ),
      });
    }
  }

  const rawSummary =
    typeof obj['summary'] === 'string' && obj['summary'].trim().length > 0
      ? obj['summary'].trim()
      : proseOutsideFence || draftText?.text || '';

  // If the JSON object doesn't look like a CopilotTurnResponse at all, degrade cleanly to markdown fallback
  if (
    rawSummary.length === 0 &&
    proposedActions.length === 0 &&
    toolRequests.length === 0 &&
    !draftText &&
    !recipeProposal
  ) {
    return CopilotTurnResponseV1Schema.parse({
      schemaVersion: 'copilot-turn-v1',
      summary: unwrapped,
      severity: 'info',
      followUps: [],
      toolRequests: [],
      proposedActions: [],
      parsedFrom: 'markdown_fallback',
    });
  }

  const severity =
    obj['severity'] === 'warn' || obj['severity'] === 'critical' ? obj['severity'] : 'info';
  const followUps = Array.isArray(obj['followUps'])
    ? obj['followUps'].filter((f): f is string => typeof f === 'string' && f.trim().length > 0)
    : [];

  return CopilotTurnResponseV1Schema.parse({
    schemaVersion: 'copilot-turn-v1',
    summary: rawSummary || 'Structured Copilot recommendations ready for review.',
    severity,
    followUps,
    toolRequests,
    proposedActions,
    draftText,
    recipeProposal,
    parsedFrom: 'structured_json',
  });
}

// ---------------------------------------------------------------------------
// 6 High-Value Scientific Workflow Prompt Builders (Auto-Scrubbed for Privacy)
// ---------------------------------------------------------------------------

/**
 * Workflow 1: Auto-Triage — "Diagnose My Image"
 * Screens 12/14-bit hidden ceilings, saturation, polarity mismatch, SNR, calibration & pseudoreplication.
 */
export function buildDiagnoseImagePrompt(
  context: CopilotContextPack,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const sanitizedContext = sanitizeCopilotContext(context, privacyTier);
  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'diagnose', privacyTier);
  const userPrompt = [
    'Perform an immediate scientific pre-analysis triage ("Diagnose My Image") on the active dataset using the Ground-Truth Context Pack:',
    '1. Check for hidden 12-bit (4095) or 14-bit (16383) ceilings inside 16-bit containers and any saturated pixels (INT-001).',
    '2. Check dynamic range utilization, estimated SNR, and display polarity (e.g., chemiluminescent dark-on-light vs fluorescence bright-on-dark).',
    '3. Verify physical µm/px pixel calibration (INT-006) and biological replicate grouping (INT-010).',
    '4. Emit concrete proposedActions (such as set_detector_ceiling, apply_lut, run_reviewer2_audit) with exact parameter payloads.',
  ].join('\n');

  return {
    mode: 'diagnose',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}

/**
 * Workflow 2: "Resolve Reviewer #2 Finding" (Deep-linked from INT-001..INT-011 audit rows)
 */
export function buildResolveFindingPrompt(
  context: CopilotContextPack,
  finding: CopilotAuditFindingSummary,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const sanitizedContext = sanitizeCopilotContext(context, privacyTier);
  const safeFinding: CopilotAuditFindingSummary = phiScrubbed
    ? scrubPhiMetadata(finding)
    : finding;
  const journal = sanitizedContext.journalPreset ?? sanitizedContext.audit?.journalPreset ?? 'nature';

  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'resolve_finding', privacyTier);
  const userPrompt = [
    `Help resolve Reviewer #2 integrity finding ${safeFinding.ruleId} (severity: ${safeFinding.severity}) for journal preset "${journal}":`,
    `- Finding title: ${safeFinding.title ?? safeFinding.ruleId}`,
    `- Auditor message: ${safeFinding.message}`,
    ...(safeFinding.remediation ? [`- Engine hint: ${safeFinding.remediation}`] : []),
    '',
    'Explain:',
    '1. The exact journal editorial policy behind this rule and why it matters scientifically.',
    '2. Concrete remediation steps (NEVER suggest silently waiving the flag; human GUI sign-off or re-acquisition is required).',
    '3. Emit proposedActions to fix display/analysis parameters (e.g., apply_lut for CVD-safe Magenta/Cyan, run_blot_lanes with TPN, run_reviewer2_audit) and, if applicable, a compliant `draftText` legend disclosure.',
  ].join('\n');

  return {
    mode: 'resolve_finding',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}

/**
 * Workflow 3: "Draft Publication Methods, Figure Legend & Rebuttal Paragraph"
 */
export function buildDraftMethodsPrompt(
  context: CopilotContextPack,
  options: CopilotDraftMethodsOptions,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const sanitizedContext = sanitizeCopilotContext(context, privacyTier);
  const journal = options.journalPreset ?? sanitizedContext.journalPreset ?? sanitizedContext.audit?.journalPreset ?? 'nature';
  const safeTargetFinding =
    options.targetFinding && phiScrubbed
      ? scrubPhiMetadata(options.targetFinding)
      : options.targetFinding;
  const safeReviewerComment =
    options.reviewerComment && phiScrubbed
      ? scrubPhiMetadata(options.reviewerComment)
      : options.reviewerComment;

  const kindInstruction =
    options.kind === 'figure_legend'
      ? `Draft a publication-ready Figure Legend formatted for "${journal}" (include calibrated scale bar units, linear gamma=1.0 statement, any non-adjacent lane splice disclosures, and exact biological replicate N or [N = ? biological replicates] placeholder).`
      : options.kind === 'rebuttal'
        ? `Draft a polite, rigorous Reviewer Rebuttal paragraph formatted for "${journal}" citing SHA-256 raw provenance, deterministic Rust/WASM computation, and exact quantitative controls.`
        : `Draft a publication-ready Quantitative Image Analysis Methods section formatted for "${journal}" (Nature Reporting Summary / Cell STAR Methods / QUAREP-LiMi compliant, citing exact algorithms, parameters, PRNG chacha8 seed, and SHA-256 provenance).`;

  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'draft_methods', privacyTier);
  const userPrompt = [
    kindInstruction,
    ...(safeTargetFinding
      ? [`Address finding ${safeTargetFinding.ruleId}: ${safeTargetFinding.message}`]
      : []),
    ...(safeReviewerComment ? [`Reviewer comment to address: ${safeReviewerComment}`] : []),
    '',
    'CRITICAL: Place the draft inside `draftText` (`kind`, `journalPreset`, `text`, `unverifiedPlaceholders`). Never invent biological replicate N, antibody catalog numbers, or microscope objectives that are absent from the Context Pack—mark missing values with explicit `[... ?]` placeholders.',
  ].join('\n');

  return {
    mode: 'draft_methods',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}

/**
 * Workflow 4: Interactive Analysis Coach — "What Should I Run Next?"
 */
export function buildAnalysisCoachPrompt(
  context: CopilotContextPack,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const sanitizedContext = sanitizeCopilotContext(context, privacyTier);
  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'analysis_coach', privacyTier);

  const completedOps = (sanitizedContext.recipeSteps ?? []).map((s) => s.op);
  const userPrompt = [
    `Act as an Interactive Analysis Coach for modality "${sanitizedContext.modality}".`,
    completedOps.length > 0
      ? `Steps already completed in this session: ${completedOps.join(' -> ')}.`
      : 'No quantitative steps have been run yet in this session.',
    '',
    'Recommend the next 2-4 scientifically rigorous steps tailored to this modality:',
    '- Blot & Gel: Viterbi lanes -> background subtraction -> TPN normalization (warn on HKP for JBC) -> MW ladder calibration -> Reviewer #2 preflight -> SigCurve handoff.',
    '- Fluorescence: channel pair selection -> Costes PSF-block colocalization -> biological-replicate SuperPlot handoff to SigCurve (never pool single cells as independent n).',
    '- Histology: Ruifrok-Johnston H-DAB optical density deconvolution + H-score vs H&E nuclear/stroma ratio.',
    '- Multiplex Spatial IF: nuclear segmentation -> tissue-mask edge-corrected Ripley K / Besag L -> FlowCyto FCS 3.1 handoff with spatial gate back-sync.',
    '- Colony / Spheroid / Wound: rim erosion tuning -> PE/SF or closure kinetics -> SigCurve handoff.',
    'Include 1-click proposedActions for each recommended next step.',
  ].join('\n');

  return {
    mode: 'analysis_coach',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}

/**
 * Workflow 5: Interactive ROI / Outlier Explainer — "Explain This Band / Cell / Curve"
 */
export function buildExplainRoiPrompt(
  context: CopilotContextPack,
  roiIndex: number,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const contextWithSelection: CopilotContextPack = {
    ...context,
    selectedRoiIndex: roiIndex,
  };
  const sanitizedContext = sanitizeCopilotContext(contextWithSelection, privacyTier);
  const rois = sanitizedContext.rois ?? [];
  const selected = rois[roiIndex];

  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'explain_roi', privacyTier);
  const userPrompt = selected
    ? [
        `Explain selected ROI/Lane/Well #${roiIndex} (${selected.label ?? selected.id}, kind=${selected.kind}) relative to the ${rois.length} total ROIs in the Ground-Truth Context Pack:`,
        `- Selected stats: mean=${selected.mean}, peak=${selected.peak}, sum=${selected.sum}, saturated=${Boolean(selected.isSaturated)}${selected.zScore !== undefined ? `, zScore=${selected.zScore}` : ''}${selected.mwEstimate !== undefined ? `, MW=${selected.mwEstimate} ${selected.mwUnit ?? 'kDa'}` : ''}.`,
        'Compare against sibling ROIs/lanes, check for detector saturation compression, partial digest / outlier behavior, or spatial clustering, and propose concrete follow-up checks in `proposedActions`.',
      ].join('\n')
    : [
        `The user requested an ROI explanation for index ${roiIndex}, but no ROI exists at that index (${rois.length} ROIs available).`,
        'Guide the user on selecting or auto-detecting an ROI/lane first and emit an appropriate proposedAction (e.g., run_blot_lanes or run_segmentation).',
      ].join('\n');

  return {
    mode: 'explain_roi',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}

/**
 * Workflow 6: Natural-Language Recipe & Python/IJM Assistant
 */
export function buildNlRecipePrompt(
  context: CopilotContextPack,
  userInstruction: string,
  privacyTier: PrivacyTier = 'open_local_default',
): CopilotPromptBundle {
  const phiScrubbed = privacyTier !== 'open_local_default';
  const sanitizedContext = sanitizeCopilotContext(context, privacyTier);
  const safeInstruction = phiScrubbed
    ? scrubPhiMetadata(userInstruction)
    : userInstruction;

  const systemPrompt = buildCopilotSystemPrompt(sanitizedContext, 'nl_recipe', privacyTier);
  const userPrompt = [
    `Compile the scientist's plain-English workflow request into a deterministic, firewall-safe RecipeV1 inside \`recipeProposal\` plus proposedActions (\`apply_recipe\`, \`export_python\`, \`export_ijm\`):`,
    `Request: "${safeInstruction}"`,
    '',
    'Requirements:',
    '- Use schemaVersion "bioimg-recipe-v1", determinism.prng "chacha8", and only valid BioImageCommandOp steps.',
    '- NEVER include display.* or retouch.* operations in quant_dag steps.',
    '- If the user asks for code export, include export_python and/or export_ijm in proposedActions.',
  ].join('\n');

  return {
    mode: 'nl_recipe',
    privacyTier,
    phiScrubbed,
    systemPrompt,
    userPrompt,
    sanitizedContext,
  };
}
