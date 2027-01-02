import { Worker as NodeWorker } from 'node:worker_threads';
import { performance } from 'node:perf_hooks';
import {
  LOCAL_COPY_MUTATED_WARNING,
  PixelogyPluginManifestSchema,
  PluginOutputSchema,
  PluginResultSchema,
  RawPlaneViewSchema,
  computeRawPlaneSha256,
  computeRawPlaneSha256Async,
  createImmutableRawPlaneView,
  type PixelogyPluginDefinition,
  type PixelogyPluginManifest,
  type PixelogyPluginManifestInput,
  type PluginParameterSpec,
  type PluginResult,
  type RawPlaneView,
} from './schema.js';

export const DEFAULT_PLUGIN_TIMEOUT_MS = 5_000;
export const DEFAULT_MAX_OUTPUT_BYTES = 2 * 1024 * 1024; // 2 MiB
export const DEFAULT_MAX_MEMORY_MB = 128;

export const MIN_PLUGIN_TIMEOUT_MS = 10;
export const MAX_PLUGIN_TIMEOUT_MS = 60_000;
export const MIN_MAX_OUTPUT_BYTES = 1024;
export const MAX_MAX_OUTPUT_BYTES = 64 * 1024 * 1024;
export const MIN_MAX_MEMORY_MB = 16;
export const MAX_MAX_MEMORY_MB = 1024;

function validateSandboxLimits(options: SandboxExecutionOptions): {
  timeoutMs: number;
  maxOutputBytes: number;
  maxMemoryMb: number;
} {
  const timeoutMs = options.timeoutMs ?? DEFAULT_PLUGIN_TIMEOUT_MS;
  const maxOutputBytes = options.maxOutputBytes ?? DEFAULT_MAX_OUTPUT_BYTES;
  const maxMemoryMb = options.maxMemoryMb ?? DEFAULT_MAX_MEMORY_MB;

  if (
    !Number.isFinite(timeoutMs) ||
    timeoutMs < MIN_PLUGIN_TIMEOUT_MS ||
    timeoutMs > MAX_PLUGIN_TIMEOUT_MS
  ) {
    throw new PluginValidationError(
      `timeoutMs must be a finite number between ${MIN_PLUGIN_TIMEOUT_MS} and ${MAX_PLUGIN_TIMEOUT_MS}`,
    );
  }
  if (
    !Number.isFinite(maxOutputBytes) ||
    !Number.isInteger(maxOutputBytes) ||
    maxOutputBytes < MIN_MAX_OUTPUT_BYTES ||
    maxOutputBytes > MAX_MAX_OUTPUT_BYTES
  ) {
    throw new PluginValidationError(
      `maxOutputBytes must be an integer between ${MIN_MAX_OUTPUT_BYTES} and ${MAX_MAX_OUTPUT_BYTES}`,
    );
  }
  if (
    !Number.isFinite(maxMemoryMb) ||
    maxMemoryMb < MIN_MAX_MEMORY_MB ||
    maxMemoryMb > MAX_MAX_MEMORY_MB
  ) {
    throw new PluginValidationError(
      `maxMemoryMb must be a finite number between ${MIN_MAX_MEMORY_MB} and ${MAX_MAX_MEMORY_MB}`,
    );
  }

  return { timeoutMs, maxOutputBytes, maxMemoryMb };
}

/**
 * Pure-JS, CSP-safe structural validator run BEFORE interpolating plugin source into
 * a wrapper IIFE (no host-thread `new Function` / `'unsafe-eval'` required):
 * 1. Ensures balanced `{}`, `()`, `[]` outside strings, templates, comments, and regexes
 *    so unbalanced tokens (`}); ... (() => {`) can never break out of a wrapper IIFE.
 * 2. Rejects dynamic `import(...)` expressions in plugin source.
 * Full JavaScript syntax validation occurs inside the isolated worker runtime.
 */
function assertPluginSourceSafe(normalizedSource: string): void {
  const stack: string[] = [];
  const len = normalizedSource.length;
  let i = 0;
  let prevTokenType: 'value' | 'operator' | 'keyword' = 'operator';

  const REGEX_PRECEDING_KEYWORDS = new Set([
    'return',
    'case',
    'throw',
    'in',
    'of',
    'typeof',
    'void',
    'delete',
    'new',
    'yield',
    'await',
    'else',
    'do',
  ]);

  const isIdentStart = (ch: string) =>
    (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_' || ch === '$';
  const isIdentPart = (ch: string) => isIdentStart(ch) || (ch >= '0' && ch <= '9');

  const skipWsAndComments = (startIdx: number): number => {
    let idx = startIdx;
    while (idx < len) {
      const c = normalizedSource[idx]!;
      if (c === ' ' || c === '\t' || c === '\r' || c === '\n') {
        idx += 1;
        continue;
      }
      if (c === '/' && normalizedSource[idx + 1] === '/') {
        idx += 2;
        while (idx < len && normalizedSource[idx] !== '\n') idx += 1;
        continue;
      }
      if (c === '/' && normalizedSource[idx + 1] === '*') {
        idx += 2;
        const close = normalizedSource.indexOf('*/', idx);
        if (close === -1) {
          throw new PluginSandboxError('Plugin syntax validation failed: unterminated block comment');
        }
        idx = close + 2;
        continue;
      }
      break;
    }
    return idx;
  };

  while (i < len) {
    const ch = normalizedSource[i]!;

    // Whitespace
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      i += 1;
      continue;
    }

    // Line comment
    if (ch === '/' && normalizedSource[i + 1] === '/') {
      i += 2;
      while (
        i < len &&
        normalizedSource[i] !== '\n' &&
        normalizedSource[i] !== '\r' &&
        normalizedSource[i] !== '\u2028' &&
        normalizedSource[i] !== '\u2029'
      ) {
        i += 1;
      }
      continue;
    }

    // Block comment
    if (ch === '/' && normalizedSource[i + 1] === '*') {
      i += 2;
      const close = normalizedSource.indexOf('*/', i);
      if (close === -1) {
        throw new PluginSandboxError('Plugin syntax validation failed: unterminated block comment');
      }
      i = close + 2;
      continue;
    }

    // Single or double quoted string
    if (ch === "'" || ch === '"') {
      const quote = ch;
      i += 1;
      let closed = false;
      while (i < len) {
        const c = normalizedSource[i]!;
        if (c === '\\') {
          i += 2;
          continue;
        }
        if (c === quote) {
          i += 1;
          closed = true;
          break;
        }
        if (c === '\n' || c === '\r' || c === '\u2028' || c === '\u2029') {
          throw new PluginSandboxError('Plugin syntax validation failed: unterminated string literal');
        }
        i += 1;
      }
      if (!closed) {
        throw new PluginSandboxError('Plugin syntax validation failed: unterminated string literal');
      }
      prevTokenType = 'value';
      continue;
    }

    // Template literal (tracks nested `${ ... }` expressions)
    if (ch === '`') {
      i += 1;
      stack.push('`');
      let closed = false;
      while (i < len) {
        const c = normalizedSource[i]!;
        if (c === '\\') {
          i += 2;
          continue;
        }
        if (c === '`') {
          i += 1;
          stack.pop();
          closed = true;
          break;
        }
        if (c === '$' && normalizedSource[i + 1] === '{') {
          i += 2;
          stack.push('${');
          prevTokenType = 'operator';
          closed = true;
          break;
        }
        i += 1;
      }
      if (!closed) {
        throw new PluginSandboxError('Plugin syntax validation failed: unterminated template literal');
      }
      if (stack[stack.length - 1] !== '${') {
        prevTokenType = 'value';
      }
      continue;
    }

    // Regex literal when `/` follows an operator or regex-preceding keyword
    if (ch === '/' && (prevTokenType === 'operator' || prevTokenType === 'keyword')) {
      i += 1;
      let inClass = false;
      let closed = false;
      while (i < len) {
        const c = normalizedSource[i]!;
        if (c === '\\') {
          i += 2;
          continue;
        }
        if (c === '[') {
          inClass = true;
          i += 1;
          continue;
        }
        if (c === ']') {
          inClass = false;
          i += 1;
          continue;
        }
        if (c === '/' && !inClass) {
          i += 1;
          while (i < len && isIdentStart(normalizedSource[i]!)) i += 1;
          closed = true;
          break;
        }
        if (c === '\n' || c === '\r' || c === '\u2028' || c === '\u2029') {
          break;
        }
        i += 1;
      }
      if (!closed) {
        throw new PluginSandboxError('Plugin syntax validation failed: unterminated regex literal');
      }
      prevTokenType = 'value';
      continue;
    }

    // Postfix and prefix `++` / `--`:
    // Postfix `++`/`--` (following a value expression) ends a value expression so a following `/`
    // is division, NOT a regex literal (closes regex-desync bypass of `import(...)` detection).
    if (
      (ch === '+' && normalizedSource[i + 1] === '+') ||
      (ch === '-' && normalizedSource[i + 1] === '-')
    ) {
      i += 2;
      if (prevTokenType !== 'value') {
        prevTokenType = 'operator';
      }
      continue;
    }

    // Identifiers & dynamic `import(...)` rejection
    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < len && isIdentPart(normalizedSource[i]!)) i += 1;
      const ident = normalizedSource.slice(start, i);
      if (ident === 'import') {
        const nextIdx = skipWsAndComments(i);
        if (normalizedSource[nextIdx] === '(') {
          throw new PluginSandboxError('Dynamic import() is forbidden in sandboxed plugins');
        }
      }
      prevTokenType = REGEX_PRECEDING_KEYWORDS.has(ident) ? 'keyword' : 'value';
      continue;
    }

    // Numeric literal
    if (ch >= '0' && ch <= '9') {
      while (i < len && /[0-9a-fA-FxXoObBn._]/.test(normalizedSource[i]!)) i += 1;
      prevTokenType = 'value';
      continue;
    }

    // Delimiters
    if (ch === '{' || ch === '(' || ch === '[') {
      stack.push(ch);
      prevTokenType = 'operator';
      i += 1;
      continue;
    }

    if (ch === '}' || ch === ')' || ch === ']') {
      const top = stack.pop();
      if (ch === '}' && top === '${') {
        // Resume enclosing template literal
        i += 1;
        let resumed = false;
        while (i < len) {
          const c = normalizedSource[i]!;
          if (c === '\\') {
            i += 2;
            continue;
          }
          if (c === '`') {
            i += 1;
            const tpl = stack.pop();
            if (tpl !== '`') {
              throw new PluginSandboxError('Plugin syntax validation failed: mismatched template literal');
            }
            prevTokenType = 'value';
            resumed = true;
            break;
          }
          if (c === '$' && normalizedSource[i + 1] === '{') {
            i += 2;
            stack.push('${');
            prevTokenType = 'operator';
            resumed = true;
            break;
          }
          i += 1;
        }
        if (!resumed) {
          throw new PluginSandboxError('Plugin syntax validation failed: unterminated template literal');
        }
        continue;
      }
      const expected = ch === '}' ? '{' : ch === ')' ? '(' : '[';
      if (top !== expected) {
        throw new PluginSandboxError(
          `Plugin syntax validation failed: unexpected closing delimiter "${ch}"`,
        );
      }
      prevTokenType = 'value';
      i += 1;
      continue;
    }

    prevTokenType = 'operator';
    i += 1;
  }

  if (stack.length > 0) {
    throw new PluginSandboxError(
      `Plugin syntax validation failed: unclosed delimiter "${stack[stack.length - 1]}"`,
    );
  }
}

export class PluginValidationError extends Error {
  public readonly issues: readonly string[];

  constructor(message: string, issues: readonly string[] = []) {
    super(message);
    this.name = 'PluginValidationError';
    this.issues = issues;
  }
}

export class PluginSandboxError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'PluginSandboxError';
  }
}

export class PluginTimeoutError extends PluginSandboxError {
  public readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`Plugin execution exceeded hard timeout of ${timeoutMs} ms and was terminated`);
    this.name = 'PluginTimeoutError';
    this.timeoutMs = timeoutMs;
  }
}

export class PluginImmutabilityError extends PluginSandboxError {
  constructor(message = 'Host raw pixel buffer SHA-256 changed during plugin execution') {
    super(message);
    this.name = 'PluginImmutabilityError';
  }
}

export class PluginOutputLimitError extends PluginSandboxError {
  public readonly actualBytes: number;
  public readonly maxOutputBytes: number;

  constructor(actualBytes: number, maxOutputBytes: number) {
    super(
      `Plugin output size (${actualBytes} bytes) exceeds sandbox limit (${maxOutputBytes} bytes)`,
    );
    this.name = 'PluginOutputLimitError';
    this.actualBytes = actualBytes;
    this.maxOutputBytes = maxOutputBytes;
  }
}

export type ManifestValidationResult =
  | { ok: true; manifest: PixelogyPluginManifest }
  | { ok: false; errors: string[] };

/**
 * Strictly validates an untrusted plugin manifest against PixelogyPluginManifestSchema:
 * - Permissive SPDX allowlist only (rejects GPL/LGPL/AGPL/CC-BY-NC/Commons Clause)
 * - Structurally read-only permissions (rejects fs/network/pixel-mutation)
 * - Strict schema (no unknown properties)
 */
export function validatePluginManifest(input: unknown): ManifestValidationResult {
  const parsed = PixelogyPluginManifestSchema.safeParse(input);
  if (parsed.success) {
    return { ok: true, manifest: parsed.data };
  }
  const errors = parsed.error.issues.map((issue) => {
    const path = issue.path.length > 0 ? `${issue.path.join('.')}: ` : '';
    return `${path}${issue.message}`;
  });
  return { ok: false, errors };
}

export function assertValidPluginManifest(input: unknown): PixelogyPluginManifest {
  const result = validatePluginManifest(input);
  if (!result.ok) {
    throw new PluginValidationError(
      `Invalid plugin manifest: ${result.errors.join('; ')}`,
      result.errors,
    );
  }
  return result.manifest;
}

function validateSingleParameter(
  key: string,
  spec: PluginParameterSpec,
  rawValue: unknown,
): { ok: true; value: unknown } | { ok: false; error: string } {
  if (rawValue === undefined) {
    if (spec.default !== undefined) {
      return { ok: true, value: spec.default };
    }
    if (spec.required) {
      return { ok: false, error: `Parameter "${key}" is required` };
    }
    return { ok: true, value: undefined };
  }

  switch (spec.type) {
    case 'number': {
      if (typeof rawValue !== 'number' || !Number.isFinite(rawValue)) {
        return { ok: false, error: `Parameter "${key}" must be a finite number` };
      }
      if (spec.min !== undefined && rawValue < spec.min) {
        return { ok: false, error: `Parameter "${key}" (${rawValue}) must be >= ${spec.min}` };
      }
      if (spec.max !== undefined && rawValue > spec.max) {
        return { ok: false, error: `Parameter "${key}" (${rawValue}) must be <= ${spec.max}` };
      }
      return { ok: true, value: rawValue };
    }
    case 'integer': {
      if (typeof rawValue !== 'number' || !Number.isInteger(rawValue)) {
        return { ok: false, error: `Parameter "${key}" must be an integer` };
      }
      if (spec.min !== undefined && rawValue < spec.min) {
        return { ok: false, error: `Parameter "${key}" (${rawValue}) must be >= ${spec.min}` };
      }
      if (spec.max !== undefined && rawValue > spec.max) {
        return { ok: false, error: `Parameter "${key}" (${rawValue}) must be <= ${spec.max}` };
      }
      return { ok: true, value: rawValue };
    }
    case 'boolean': {
      if (typeof rawValue !== 'boolean') {
        return { ok: false, error: `Parameter "${key}" must be a boolean` };
      }
      return { ok: true, value: rawValue };
    }
    case 'string': {
      if (typeof rawValue !== 'string') {
        return { ok: false, error: `Parameter "${key}" must be a string` };
      }
      if (spec.minLength !== undefined && rawValue.length < spec.minLength) {
        return {
          ok: false,
          error: `Parameter "${key}" length must be >= ${spec.minLength}`,
        };
      }
      if (spec.maxLength !== undefined && rawValue.length > spec.maxLength) {
        return {
          ok: false,
          error: `Parameter "${key}" length must be <= ${spec.maxLength}`,
        };
      }
      return { ok: true, value: rawValue };
    }
    case 'enum': {
      if (typeof rawValue !== 'string' || !spec.options.includes(rawValue)) {
        return {
          ok: false,
          error: `Parameter "${key}" must be one of [${spec.options.join(', ')}]`,
        };
      }
      return { ok: true, value: rawValue };
    }
  }
}

export function validatePluginParameters(
  manifest: PixelogyPluginManifest,
  rawParams: Record<string, unknown> = {},
): Record<string, unknown> {
  if (rawParams === null || typeof rawParams !== 'object' || Array.isArray(rawParams)) {
    throw new PluginValidationError('Plugin parameters must be a plain object');
  }

  const schemaMap = manifest.parametersSchema ?? {};
  const errors: string[] = [];
  const resolved: Record<string, unknown> = {};

  for (const key of Object.keys(rawParams)) {
    if (!(key in schemaMap)) {
      errors.push(`Unknown parameter "${key}" is not declared in manifest.parametersSchema`);
    }
  }

  for (const [key, spec] of Object.entries(schemaMap)) {
    const checked = validateSingleParameter(key, spec, rawParams[key]);
    if (!checked.ok) {
      errors.push(checked.error);
    } else if (checked.value !== undefined) {
      resolved[key] = checked.value;
    }
  }

  if (errors.length > 0) {
    throw new PluginValidationError(
      `Invalid plugin parameters: ${errors.join('; ')}`,
      errors,
    );
  }

  return resolved;
}

export function validatePlaneAgainstContract(
  manifest: PixelogyPluginManifest,
  plane: RawPlaneView,
): void {
  const contract = manifest.inputContract;
  const errors: string[] = [];

  if (!contract.dtypes.includes(plane.dtype)) {
    errors.push(
      `Plane dtype "${plane.dtype}" is not supported by plugin "${manifest.id}" (allowed: ${contract.dtypes.join(', ')})`,
    );
  }
  if (plane.width < contract.minWidth) {
    errors.push(`Plane width (${plane.width}) is below minWidth (${contract.minWidth})`);
  }
  if (plane.height < contract.minHeight) {
    errors.push(`Plane height (${plane.height}) is below minHeight (${contract.minHeight})`);
  }
  if (contract.maxWidth !== undefined && plane.width > contract.maxWidth) {
    errors.push(`Plane width (${plane.width}) exceeds maxWidth (${contract.maxWidth})`);
  }
  if (contract.maxHeight !== undefined && plane.height > contract.maxHeight) {
    errors.push(`Plane height (${plane.height}) exceeds maxHeight (${contract.maxHeight})`);
  }
  if (contract.requiresCalibration && (plane.pixelSizeUm === undefined || plane.pixelSizeUm <= 0)) {
    errors.push(`Plugin "${manifest.id}" requires calibrated pixelSizeUm > 0`);
  }

  if (errors.length > 0) {
    throw new PluginValidationError(
      `Plane does not satisfy plugin inputContract: ${errors.join('; ')}`,
      errors,
    );
  }
}

export interface SandboxExecutionOptions {
  manifest?: PixelogyPluginManifestInput;
  params?: Record<string, unknown>;
  timeoutMs?: number;
  maxOutputBytes?: number;
  maxMemoryMb?: number;
}

export interface BrowserWorkerSandboxOptions extends SandboxExecutionOptions {
  /**
   * When true (default), falls back to Node worker_threads+vm sandbox if running
   * outside a browser Web Worker environment (e.g. Node.js / Vitest).
   */
  fallbackToNodeSandbox?: boolean;
}

export interface PluginSourceBundle {
  readonly source: string;
  readonly manifest?: PixelogyPluginManifestInput;
}

interface WorkerRequestPayload {
  source: string;
  metaJson: string;
  timeoutMs: number;
  maxOutputBytes: number;
  maxMemoryMb: number;
}

interface WorkerManifestPhaseResponse {
  ok: true;
  phase: 'manifest';
  manifestJson: string;
}

interface WorkerSuccessResponse {
  ok: true;
  phase?: 'result';
  payloadJson: string;
}

interface WorkerErrorResponse {
  ok: false;
  errorName: string;
  errorMessage: string;
  actualBytes?: number;
}

type WorkerResponse = WorkerManifestPhaseResponse | WorkerSuccessResponse | WorkerErrorResponse;

/**
 * Light syntax normalization so ESM-authored plugin files (`export default ...`,
 * `export const manifest = ...`, `export function execute(...)`) run smoothly
 * inside an isolated worker IIFE. This transform is purely ergonomic; JS runtime
 * isolation is provided by worker_threads + locked node:vm (or browser Web Worker)
 * as defense-in-depth isolation, not a hostile-code OS/kernel boundary.
 */
function normalizePluginSource(source: string): string {
  return source
    .replace(/^\s*export\s+default\s+/m, 'module.exports = ')
    .replace(/^\s*export\s+(const|let|var)\s+(manifest|execute)\b/gm, '$1 $2')
    .replace(/^\s*export\s+function\s+(execute)\b/gm, 'function $1');
}

const NODE_SANDBOX_WORKER_SCRIPT = `
'use strict';
const { parentPort, workerData } = require('node:worker_threads');
const vm = require('node:vm');

function run() {
  const {
    source,
    metaJson,
    timeoutMs,
    maxOutputBytes,
    maxMemoryMb,
  } = workerData;

  const sandbox = Object.create(null);
  sandbox.__pixelogy_init_meta = metaJson;
  sandbox.__pixelogy_init_max_external_bytes = Math.floor(maxMemoryMb * 1024 * 1024);
  sandbox.__pixelogy_init_max_output_bytes = maxOutputBytes;

  const context = vm.createContext(sandbox, {
    name: 'pixelogy-plugin-sandbox',
    codeGeneration: { strings: false, wasm: false },
    microtaskMode: 'afterEvaluate',
  });

  // Anonymous IIFE returns runtime hooks directly to the worker host without declaring
  // any global or lexical __pixelogy_runtime binding visible to untrusted plugin code.
  const bootstrapCode = \`
    (() => {
      // Capture intrinsic helpers BEFORE any untrusted user code executes
      const safeJsonParse = JSON.parse;
      const safeJsonStringify = JSON.stringify;
      const safeMathImul = Math.imul;
      const safeMathFloor = Math.floor;
      const safeMathMax = Math.max;
      const safeMathMin = Math.min;
      const safeObjectKeys = Object.keys;
      const safeObjectAssign = Object.assign;
      const safeObjectCreate = Object.create;
      const safeObjectFreeze = Object.freeze;
      const safeObjectDefineProperty = Object.defineProperty;
      const safeObjectGetOwnPropertyDescriptor = Object.getOwnPropertyDescriptor;
      const safeObjectGetPrototypeOf = Object.getPrototypeOf;
      const safeArrayIsArray = Array.isArray;
      const safeReflectConstruct = Reflect.construct;
      const safeReflectApply = Reflect.apply;
      const safeReflectGet = Reflect.get;
      const safeString = String;
      const safeNumber = Number;
      const safeIsFinite = Number.isFinite;
      const safeRangeError = RangeError;
      const safeTypeError = TypeError;
      const safeSymbolIterator = Symbol.iterator;
      const safeSet = Set;
      const safeSetHas = Set.prototype.has;
      const safeSetAdd = Set.prototype.add;
      const safeSetDelete = Set.prototype.delete;
      const safeArrayPush = Array.prototype.push;
      const safeArrayJoin = Array.prototype.join;
      const safeStrCharCodeAt = String.prototype.charCodeAt;

      const OrigArrayBuffer = ArrayBuffer;
      const OrigUint8Array = Uint8Array;
      const OrigTypedArrayCtors = {
        Int8Array,
        Uint8Array,
        Uint8ClampedArray,
        Int16Array,
        Uint16Array,
        Int32Array,
        Uint32Array,
        Float32Array,
        Float64Array,
        BigInt64Array,
        BigUint64Array,
      };
      const OrigProtoToCtor = new Map();
      for (const k of safeObjectKeys(OrigTypedArrayCtors)) {
        const c = OrigTypedArrayCtors[k];
        if (typeof c === 'function') {
          OrigProtoToCtor.set(c.prototype, c);
        }
      }
      const safeMapGet = Map.prototype.get;

      const abByteLenGetter = safeObjectGetOwnPropertyDescriptor(OrigArrayBuffer.prototype, 'byteLength').get;
      const TypedArrayProto = safeObjectGetPrototypeOf(OrigUint8Array.prototype);
      const taLengthGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'length').get;
      const taByteLengthGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'byteLength').get;
      const taBpeGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'BYTES_PER_ELEMENT');

      const getNativeTypedArrayLength = (obj) => {
        try {
          return safeReflectApply(taLengthGetter, obj, []);
        } catch {
          return -1;
        }
      };

      const maxExternalBytes = __pixelogy_init_max_external_bytes;
      const maxOutputBytes = __pixelogy_init_max_output_bytes;
      let allocatedExternalBytes = 0;

      const chargeExternalBytes = (byteLength) => {
        if (typeof byteLength !== 'number' || !safeIsFinite(byteLength) || byteLength < 0) {
          return;
        }
        const nextTotal = allocatedExternalBytes + byteLength;
        if (nextTotal > maxExternalBytes) {
          throw new safeRangeError(
            'Sandbox external ArrayBuffer memory limit exceeded (' +
              nextTotal +
              ' > ' +
              maxExternalBytes +
              ' bytes)',
          );
        }
        allocatedExternalBytes = nextTotal;
      };

      const utf8ByteLength = (str) => {
        let bytes = 0;
        for (let i = 0; i < str.length; i++) {
          const code = safeReflectApply(safeStrCharCodeAt, str, [i]);
          if (code < 0x80) bytes += 1;
          else if (code < 0x800) bytes += 2;
          else if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
            const next = safeReflectApply(safeStrCharCodeAt, str, [i + 1]);
            if (next >= 0xdc00 && next <= 0xdfff) {
              bytes += 4;
              i += 1;
            } else {
              bytes += 3;
            }
          } else {
            bytes += 3;
          }
        }
        return bytes;
      };

      // Byte-counting JSON serializer that aborts immediately once cumulative bytes exceed
      // limitBytes, preventing shared-DAG JSON amplification bombs from exhausting V8 heap.
      const boundedJsonStringify = (rootValue, limitBytes) => {
        const chunks = [];
        let totalBytes = 0;
        const activeStack = new safeSet();
        const MAX_DEPTH = 64;

        const emit = (str) => {
          totalBytes += utf8ByteLength(str);
          if (totalBytes > limitBytes) {
            const err = new safeRangeError(
              'Plugin output size (' + totalBytes + ' bytes) exceeds sandbox limit (' + limitBytes + ' bytes)',
            );
            err.name = 'PluginOutputLimitError';
            err.__actualBytes = totalBytes;
            throw err;
          }
          safeReflectApply(safeArrayPush, chunks, [str]);
        };

        const visit = (val, depth) => {
          if (depth > MAX_DEPTH) {
            throw new safeTypeError('Plugin output exceeded maximum nesting depth (' + MAX_DEPTH + ')');
          }
          if (val === null) {
            emit('null');
            return;
          }
          const t = typeof val;
          if (t === 'boolean') {
            emit(val ? 'true' : 'false');
            return;
          }
          if (t === 'number') {
            if (!safeIsFinite(val)) {
              throw new safeRangeError('Plugin output contains non-finite number (NaN or Infinity)');
            }
            emit(safeString(val));
            return;
          }
          if (t === 'string') {
            emit(safeJsonStringify(val));
            return;
          }
          if (t === 'bigint') {
            throw new safeTypeError('Do not know how to serialize a BigInt');
          }
          if (t !== 'object') {
            emit('null');
            return;
          }

          if (safeReflectApply(safeSetHas, activeStack, [val])) {
            throw new safeTypeError('Converting circular structure to JSON');
          }
          safeReflectApply(safeSetAdd, activeStack, [val]);
          try {
            if (safeArrayIsArray(val)) {
              emit('[');
              for (let i = 0; i < val.length; i++) {
                if (i > 0) emit(',');
                const elem = val[i];
                if (elem === undefined || typeof elem === 'function' || typeof elem === 'symbol') {
                  emit('null');
                } else {
                  visit(elem, depth + 1);
                }
              }
              emit(']');
              return;
            }
            const keys = safeObjectKeys(val);
            emit('{');
            let written = 0;
            for (let i = 0; i < keys.length; i++) {
              const k = keys[i];
              const propVal = val[k];
              if (propVal === undefined || typeof propVal === 'function' || typeof propVal === 'symbol') {
                continue;
              }
              if (written > 0) emit(',');
              emit(safeJsonStringify(k));
              emit(':');
              visit(propVal, depth + 1);
              written += 1;
            }
            emit('}');
          } finally {
            safeReflectApply(safeSetDelete, activeStack, [val]);
          }
        };

        visit(rootValue, 0);
        return safeReflectApply(safeArrayJoin, chunks, ['']);
      };

      const collectIterableBounded = (iterable, bpe) => {
        const iterFn = iterable[safeSymbolIterator];
        const iter = safeReflectApply(iterFn, iterable, []);
        if (!iter || typeof iter.next !== 'function') {
          throw new safeTypeError('Object is not iterable');
        }
        const collected = [];
        const remainingBytes = safeMathMax(0, maxExternalBytes - allocatedExternalBytes);
        const maxAllowedElements = safeMathFloor(remainingBytes / bpe);
        while (true) {
          const step = safeReflectApply(iter.next, iter, []);
          if (!step || step.done) break;
          if (collected.length + 1 > maxAllowedElements) {
            throw new safeRangeError(
              'Sandbox external TypedArray iterable allocation exceeds memory limit (' +
                maxExternalBytes +
                ' bytes)',
            );
          }
          safeReflectApply(safeArrayPush, collected, [step.value]);
        }
        chargeExternalBytes(collected.length * bpe);
        return collected;
      };

      const snapshotArrayLikeBounded = (srcObj, bpe) => {
        const rawLen = safeNumber(srcObj.length);
        const len = !safeIsFinite(rawLen) || rawLen <= 0 ? 0 : safeMathFloor(rawLen);
        chargeExternalBytes(len * bpe);
        const collected = [];
        for (let i = 0; i < len; i++) {
          safeReflectApply(safeArrayPush, collected, [srcObj[i]]);
        }
        return collected;
      };

      const meta = safeJsonParse(__pixelogy_init_meta);

      const checksumBytes = (u8) => {
        let h1 = 0x811c9dc5;
        let h2 = 0x01000193;
        for (let i = 0; i < u8.length; i++) {
          h1 ^= u8[i];
          h1 = safeMathImul(h1, 0x01000193) >>> 0;
          h2 ^= (u8[i] + (i & 0xff)) & 0xff;
          h2 = safeMathImul(h2, 0x27d4eb2d) >>> 0;
        }
        const pair = safeObjectCreate(null);
        pair.h1 = h1;
        pair.h2 = h2;
        return pair;
      };

      const CtorMap = safeObjectAssign(safeObjectCreate(null), {
        uint8: OrigTypedArrayCtors.Uint8Array,
        uint16: OrigTypedArrayCtors.Uint16Array,
        uint32: OrigTypedArrayCtors.Uint32Array,
        int16: OrigTypedArrayCtors.Int16Array,
        int32: OrigTypedArrayCtors.Int32Array,
        float32: OrigTypedArrayCtors.Float32Array,
        float64: OrigTypedArrayCtors.Float64Array,
      });
      const DataCtor = CtorMap[meta.dtype];
      if (!DataCtor) {
        throw new safeTypeError('Unsupported plane dtype: ' + safeString(meta.dtype));
      }
      const width = meta.width;
      const height = meta.height;

      const frozenMeta = meta.metadata
        ? safeObjectFreeze(safeObjectAssign(safeObjectCreate(null), meta.metadata))
        : undefined;

      const buildRawPlaneFromBytes = (src) => {
        const buf = new OrigArrayBuffer(src.byteLength);
        const dst = new OrigUint8Array(buf);
        for (let i = 0; i < src.byteLength; i++) {
          dst[i] = src[i];
        }
        const preChecksum = checksumBytes(dst);
        const data = new DataCtor(buf);
        const rawPlane = safeObjectFreeze({
          width,
          height,
          dtype: meta.dtype,
          bitDepth: meta.bitDepth,
          ...(meta.pixelSizeUm !== undefined ? { pixelSizeUm: meta.pixelSizeUm } : {}),
          ...(meta.channelName !== undefined ? { channelName: meta.channelName } : {}),
          ...(meta.channelIndex !== undefined ? { channelIndex: meta.channelIndex } : {}),
          ...(meta.zIndex !== undefined ? { zIndex: meta.zIndex } : {}),
          ...(meta.tIndex !== undefined ? { tIndex: meta.tIndex } : {}),
          ...(frozenMeta !== undefined ? { metadata: frozenMeta } : {}),
          data,
          get(x, y) {
            if (x < 0 || y < 0 || x >= width || y >= height) return Number.NaN;
            const v = data[y * width + x];
            return v === undefined ? Number.NaN : v;
          },
        });
        return { rawPlane, dst, preChecksum };
      };

      // Wrap ArrayBuffer & all TypedArray constructors/methods to enforce cumulative external memory budget.
      // Always pass already-coerced primitive numeric values to prevent stateful valueOf() TOCTOU bypasses.
      const WrappedArrayBuffer = new Proxy(OrigArrayBuffer, {
        construct(target, argArray, newTarget) {
          const reqBytes = argArray.length > 0 ? safeNumber(argArray[0]) : 0;
          const coercedBytes = !safeIsFinite(reqBytes) || reqBytes < 0 ? 0 : safeMathFloor(reqBytes);
          if (coercedBytes > 0) {
            chargeExternalBytes(coercedBytes);
          }
          const rawOpts = argArray[1];
          let sanitizedArgs;
          if (rawOpts !== undefined && rawOpts !== null && typeof rawOpts === 'object' && rawOpts.maxByteLength !== undefined) {
            const maxReq = safeNumber(rawOpts.maxByteLength);
            if (!safeIsFinite(maxReq) || maxReq < 0 || maxReq > maxExternalBytes) {
              throw new safeRangeError('Sandbox ArrayBuffer maxByteLength exceeds external memory limit');
            }
            const sanitizedOpts = safeObjectCreate(null);
            sanitizedOpts.maxByteLength = safeMathFloor(maxReq);
            sanitizedArgs = [coercedBytes, sanitizedOpts];
          } else {
            sanitizedArgs = [coercedBytes];
          }
          const actualTarget = newTarget === WrappedArrayBuffer ? target : newTarget;
          return safeReflectConstruct(target, sanitizedArgs, actualTarget);
        },
      });

      const origAbSlice = OrigArrayBuffer.prototype.slice;
      safeObjectDefineProperty(OrigArrayBuffer.prototype, 'slice', {
        value: function slice(begin, end) {
          const len = safeReflectApply(abByteLenGetter, this, []);
          const b = begin === undefined ? 0 : safeNumber(begin);
          const e = end === undefined ? len : safeNumber(end);
          const start = !safeIsFinite(b) ? 0 : (b < 0 ? safeMathMax(len + safeMathFloor(b), 0) : safeMathMin(safeMathFloor(b), len));
          const stop = !safeIsFinite(e) ? len : (e < 0 ? safeMathMax(len + safeMathFloor(e), 0) : safeMathMin(safeMathFloor(e), len));
          const sliceLen = safeMathMax(0, stop - start);
          chargeExternalBytes(sliceLen);
          return safeReflectApply(origAbSlice, this, [start, stop]);
        },
        writable: false,
        configurable: false,
      });

      if (typeof OrigArrayBuffer.prototype.resize === 'function') {
        const origAbResize = OrigArrayBuffer.prototype.resize;
        safeObjectDefineProperty(OrigArrayBuffer.prototype, 'resize', {
          value: function resize(newByteLength) {
            const prev = safeReflectApply(abByteLenGetter, this, []);
            const next = safeNumber(newByteLength);
            const coercedNext = !safeIsFinite(next) || next < 0 ? 0 : safeMathFloor(next);
            if (coercedNext > prev) {
              chargeExternalBytes(coercedNext - prev);
            }
            return safeReflectApply(origAbResize, this, [coercedNext]);
          },
          writable: false,
          configurable: false,
        });
      }

      for (const transferMethod of ['transfer', 'transferToFixedLength']) {
        if (typeof OrigArrayBuffer.prototype[transferMethod] === 'function') {
          const origTransfer = OrigArrayBuffer.prototype[transferMethod];
          safeObjectDefineProperty(OrigArrayBuffer.prototype, transferMethod, {
            value: function(newByteLength) {
              const prev = safeReflectApply(abByteLenGetter, this, []);
              if (newByteLength === undefined) {
                return safeReflectApply(origTransfer, this, []);
              }
              const next = safeNumber(newByteLength);
              const coercedNext = !safeIsFinite(next) || next < 0 ? 0 : safeMathFloor(next);
              if (coercedNext > prev) {
                chargeExternalBytes(coercedNext - prev);
              }
              return safeReflectApply(origTransfer, this, [coercedNext]);
            },
            writable: false,
            configurable: false,
          });
        }
      }

      safeObjectDefineProperty(OrigArrayBuffer.prototype, 'constructor', {
        value: WrappedArrayBuffer,
        writable: false,
        configurable: false,
      });
      safeObjectDefineProperty(globalThis, 'ArrayBuffer', {
        value: WrappedArrayBuffer,
        writable: false,
        configurable: false,
      });

      const getBpeForTypedArray = (inst) => {
        const proto = safeObjectGetPrototypeOf(inst);
        const origCtor = safeReflectApply(safeMapGet, OrigProtoToCtor, [proto]);
        if (origCtor) return origCtor.BYTES_PER_ELEMENT;
        return taBpeGetter && typeof taBpeGetter.value === 'number' ? taBpeGetter.value : 1;
      };

      if (TypedArrayProto && typeof TypedArrayProto.slice === 'function') {
        const origTaSlice = TypedArrayProto.slice;
        safeObjectDefineProperty(TypedArrayProto, 'slice', {
          value: function slice(start, end) {
            const len = safeReflectApply(taLengthGetter, this, []);
            const bpe = getBpeForTypedArray(this);
            const rawS = start === undefined ? 0 : safeNumber(start);
            const rawE = end === undefined ? len : safeNumber(end);
            const s = !safeIsFinite(rawS) ? 0 : (rawS < 0 ? safeMathMax(len + safeMathFloor(rawS), 0) : safeMathMin(safeMathFloor(rawS), len));
            const e = !safeIsFinite(rawE) ? len : (rawE < 0 ? safeMathMax(len + safeMathFloor(rawE), 0) : safeMathMin(safeMathFloor(rawE), len));
            chargeExternalBytes(safeMathMax(0, e - s) * bpe);
            return safeReflectApply(origTaSlice, this, [s, e]);
          },
          writable: false,
          configurable: false,
        });
      }

      // Wrap ES2023 + allocating TypedArray.prototype methods so they cannot bypass external memory accounting
      if (TypedArrayProto && typeof TypedArrayProto.toReversed === 'function') {
        const origToReversed = TypedArrayProto.toReversed;
        safeObjectDefineProperty(TypedArrayProto, 'toReversed', {
          value: function toReversed() {
            const bytes = safeReflectApply(taByteLengthGetter, this, []);
            chargeExternalBytes(bytes);
            return safeReflectApply(origToReversed, this, []);
          },
          writable: false,
          configurable: false,
        });
      }

      if (TypedArrayProto && typeof TypedArrayProto.toSorted === 'function') {
        const origToSorted = TypedArrayProto.toSorted;
        safeObjectDefineProperty(TypedArrayProto, 'toSorted', {
          value: function toSorted(compareFn) {
            const bytes = safeReflectApply(taByteLengthGetter, this, []);
            chargeExternalBytes(bytes);
            return safeReflectApply(origToSorted, this, compareFn === undefined ? [] : [compareFn]);
          },
          writable: false,
          configurable: false,
        });
      }

      if (TypedArrayProto && typeof TypedArrayProto.with === 'function') {
        const origWith = TypedArrayProto.with;
        safeObjectDefineProperty(TypedArrayProto, 'with', {
          value: function withValue(index, value) {
            const bytes = safeReflectApply(taByteLengthGetter, this, []);
            const coercedIdx = safeNumber(index);
            chargeExternalBytes(bytes);
            return safeReflectApply(origWith, this, [coercedIdx, value]);
          },
          writable: false,
          configurable: false,
        });
      }

      if (TypedArrayProto && typeof TypedArrayProto.map === 'function') {
        const origMap = TypedArrayProto.map;
        safeObjectDefineProperty(TypedArrayProto, 'map', {
          value: function map(callbackFn, thisArg) {
            const bytes = safeReflectApply(taByteLengthGetter, this, []);
            chargeExternalBytes(bytes);
            return safeReflectApply(origMap, this, arguments.length > 1 ? [callbackFn, thisArg] : [callbackFn]);
          },
          writable: false,
          configurable: false,
        });
      }

      if (TypedArrayProto && typeof TypedArrayProto.filter === 'function') {
        safeObjectDefineProperty(TypedArrayProto, 'filter', {
          value: function filter(predicate, thisArg) {
            if (typeof predicate !== 'function') {
              throw new safeTypeError('TypedArray.prototype.filter predicate must be a function');
            }
            const len = safeReflectApply(taLengthGetter, this, []);
            const bpe = getBpeForTypedArray(this);
            const proto = safeObjectGetPrototypeOf(this);
            const origCtor = safeReflectApply(safeMapGet, OrigProtoToCtor, [proto]) || OrigUint8Array;
            const remainingBytes = safeMathMax(0, maxExternalBytes - allocatedExternalBytes);
            const maxAllowedElements = safeMathFloor(remainingBytes / bpe);
            const kept = [];
            for (let i = 0; i < len; i++) {
              const v = this[i];
              if (safeReflectApply(predicate, thisArg, [v, i, this])) {
                if (kept.length + 1 > maxAllowedElements) {
                  throw new safeRangeError(
                    'Sandbox external TypedArray filter allocation exceeds memory limit (' +
                      maxExternalBytes +
                      ' bytes)',
                  );
                }
                safeReflectApply(safeArrayPush, kept, [v]);
              }
            }
            chargeExternalBytes(kept.length * bpe);
            return new origCtor(kept);
          },
          writable: false,
          configurable: false,
        });
      }

      for (const ctorName of safeObjectKeys(OrigTypedArrayCtors)) {
        const OrigCtor = OrigTypedArrayCtors[ctorName];
        if (typeof OrigCtor !== 'function') continue;
        const bpe = OrigCtor.BYTES_PER_ELEMENT;
        const origFrom = OrigCtor.from;
        const origOf = OrigCtor.of;

        const WrappedCtor = new Proxy(OrigCtor, {
          construct(target, argArray, newTarget) {
            const actualTarget = newTarget === WrappedCtor ? target : newTarget;
            if (argArray.length === 0) {
              return safeReflectConstruct(target, [], actualTarget);
            }
            const first = argArray[0];
            if (first instanceof OrigArrayBuffer) {
              // View over an already-accounted ArrayBuffer; coerce offset/length once to prevent TOCTOU
              const viewArgs = [first];
              if (argArray.length > 1 && argArray[1] !== undefined) {
                safeReflectApply(safeArrayPush, viewArgs, [safeNumber(argArray[1])]);
                if (argArray.length > 2 && argArray[2] !== undefined) {
                  safeReflectApply(safeArrayPush, viewArgs, [safeNumber(argArray[2])]);
                }
              }
              return safeReflectConstruct(target, viewArgs, actualTarget);
            }
            const nativeTaLen = getNativeTypedArrayLength(first);
            if (nativeTaLen >= 0) {
              chargeExternalBytes(nativeTaLen * bpe);
              return safeReflectConstruct(target, [first], actualTarget);
            }
            if (typeof first !== 'object' || first === null) {
              const reqLen = safeNumber(first);
              const coercedLen = !safeIsFinite(reqLen) || reqLen <= 0 ? 0 : safeMathFloor(reqLen);
              if (coercedLen > 0) {
                chargeExternalBytes(coercedLen * bpe);
              }
              return safeReflectConstruct(target, [coercedLen], actualTarget);
            }
            if (typeof first[safeSymbolIterator] === 'function') {
              const collected = collectIterableBounded(first, bpe);
              return safeReflectConstruct(target, [collected], actualTarget);
            }
            if (first.length !== undefined) {
              const collected = snapshotArrayLikeBounded(first, bpe);
              return safeReflectConstruct(target, [collected], actualTarget);
            }
            return safeReflectConstruct(target, [0], actualTarget);
          },
          get(target, prop, receiver) {
            if (prop === 'from') {
              return function from(source, mapFn, thisArg) {
                if (source === null || source === undefined) {
                  return safeReflectApply(origFrom, target, [source]);
                }
                if (typeof source === 'object' && typeof source[safeSymbolIterator] === 'function') {
                  const collected = collectIterableBounded(source, bpe);
                  const callArgs = mapFn !== undefined ? [collected, mapFn, thisArg] : [collected];
                  return safeReflectApply(origFrom, target, callArgs);
                }
                if (typeof source === 'string') {
                  chargeExternalBytes(source.length * bpe);
                  const callArgs = mapFn !== undefined ? [source, mapFn, thisArg] : [source];
                  return safeReflectApply(origFrom, target, callArgs);
                }
                if (source.length !== undefined) {
                  const collected = snapshotArrayLikeBounded(source, bpe);
                  const callArgs = mapFn !== undefined ? [collected, mapFn, thisArg] : [collected];
                  return safeReflectApply(origFrom, target, callArgs);
                }
                return safeReflectApply(origFrom, target, [[]]);
              };
            }
            if (prop === 'of') {
              return function of() {
                const items = [];
                chargeExternalBytes(arguments.length * bpe);
                for (let i = 0; i < arguments.length; i++) {
                  safeReflectApply(safeArrayPush, items, [arguments[i]]);
                }
                return safeReflectApply(origOf, target, items);
              };
            }
            return safeReflectGet(target, prop, receiver);
          },
        });

        safeObjectDefineProperty(OrigCtor.prototype, 'constructor', {
          value: WrappedCtor,
          writable: false,
          configurable: false,
        });
        safeObjectDefineProperty(globalThis, ctorName, {
          value: WrappedCtor,
          writable: false,
          configurable: false,
        });
      }

      const applyDefaults = (manifestObj, inputParams) => {
        const out = safeObjectAssign(safeObjectCreate(null), inputParams);
        if (manifestObj && manifestObj.parametersSchema && typeof manifestObj.parametersSchema === 'object') {
          for (const key of safeObjectKeys(manifestObj.parametersSchema)) {
            if (out[key] === undefined) {
              const spec = manifestObj.parametersSchema[key];
              if (spec && spec.default !== undefined) {
                out[key] = spec.default;
              }
            }
          }
        }
        return safeObjectFreeze(out);
      };

      const serializeErrorEnvelope = (errorName, errorMessage, actualBytes) => {
        const env = safeObjectCreate(null);
        env.__pixelogyError = true;
        env.errorName = errorName;
        env.errorMessage = errorMessage;
        if (typeof actualBytes === 'number') {
          env.actualBytes = actualBytes;
        }
        return safeJsonStringify(env);
      };

      const formatCaughtError = (err) => {
        let errorName = 'Error';
        let errorMessage = 'Unknown plugin error';
        let actualBytes = undefined;
        try {
          if (err && typeof err === 'object') {
            if (typeof err.name === 'string') errorName = err.name;
            if (typeof err.message === 'string') errorMessage = err.message;
            if (typeof err.__actualBytes === 'number') actualBytes = err.__actualBytes;
          } else {
            errorMessage = safeString(err);
          }
        } catch {
          errorMessage = 'Unserializable error thrown by plugin';
        }
        return serializeErrorEnvelope(errorName, errorMessage, actualBytes);
      };

      let loadedExecuteFn = null;
      let loadedManifest = undefined;

      return safeObjectFreeze({
        load(loaderFn) {
          let registered = null;
          const definePixelogyPlugin = (def) => {
            registered = def;
            return def;
          };
          const exportsObj = safeObjectCreate(null);
          const moduleObj = { exports: exportsObj };

          try {
            const returned = loaderFn(definePixelogyPlugin, moduleObj, exportsObj);
            const candidate = returned || moduleObj.exports || registered;

            let executeFn = null;
            let pluginManifest = undefined;

            if (typeof candidate === 'function') {
              executeFn = candidate;
            } else if (candidate && typeof candidate === 'object') {
              if (typeof candidate.execute === 'function') {
                executeFn = candidate.execute;
                pluginManifest = candidate.manifest;
              } else if (registered && typeof registered.execute === 'function') {
                executeFn = registered.execute;
                pluginManifest = registered.manifest;
              }
            }

            if (typeof executeFn !== 'function') {
              return serializeErrorEnvelope(
                'TypeError',
                'Plugin source must export an execute(plane, params) function or call definePixelogyPlugin({ manifest, execute })',
              );
            }

            loadedExecuteFn = executeFn;
            loadedManifest = pluginManifest;

            const env = safeObjectCreate(null);
            env.__pixelogyError = false;
            env.manifest = pluginManifest;
            return boundedJsonStringify(env, maxOutputBytes);
          } catch (err) {
            return formatCaughtError(err);
          }
        },
        execute(srcBytes, validatedParamsJson) {
          try {
            if (typeof loadedExecuteFn !== 'function') {
              return serializeErrorEnvelope('TypeError', 'Plugin execute function is not loaded');
            }
            const { rawPlane, dst, preChecksum } = buildRawPlaneFromBytes(srcBytes);
            const rawParams = safeJsonParse(validatedParamsJson);
            const effectiveParams = applyDefaults(loadedManifest, rawParams);
            const output = loadedExecuteFn(rawPlane, effectiveParams);

            if (
              output &&
              (typeof output === 'object' || typeof output === 'function') &&
              typeof output.then === 'function'
            ) {
              return serializeErrorEnvelope(
                'TypeError',
                'Sandboxed plugin execute() must be synchronous and return a plain PluginOutput object',
              );
            }

            const postChecksum = checksumBytes(dst);
            const localCopyMutated =
              postChecksum.h1 !== preChecksum.h1 || postChecksum.h2 !== preChecksum.h2;

            // Null-prototype envelope prevents Object.prototype.toJSON from hijacking envelope fields
            const envelope = safeObjectCreate(null);
            envelope.__pixelogyError = false;
            envelope.output = output;
            envelope.manifest = loadedManifest;
            envelope.localCopyMutated = localCopyMutated;
            return boundedJsonStringify(envelope, maxOutputBytes);
          } catch (err) {
            return formatCaughtError(err);
          }
        },
      });
    })();
  \`;

  const runtimeHooks = vm.runInContext(bootstrapCode, context, { timeout: timeoutMs });

  // Remove all host-side bootstrap bridges before any untrusted code executes
  delete sandbox.__pixelogy_init_meta;
  delete sandbox.__pixelogy_init_max_external_bytes;
  delete sandbox.__pixelogy_init_max_output_bytes;

  // Lock globalThis.constructor and explicitly shadow forbidden host globals
  const lockGlobalsCode = \`
    (() => {
      const blocked = [
        'constructor',
        'process',
        'require',
        'fs',
        'fetch',
        'Buffer',
        'XMLHttpRequest',
        'WebSocket',
        'WebTransport',
        'EventSource',
        'setTimeout',
        'setInterval',
        'setImmediate',
        'queueMicrotask',
        'importScripts',
        'SharedArrayBuffer',
        'Atomics',
        'Deno',
        'Bun',
        'global',
      ];
      for (const name of blocked) {
        try {
          Object.defineProperty(globalThis, name, {
            value: undefined,
            writable: false,
            configurable: false,
            enumerable: false,
          });
        } catch {
          // Ignore non-configurable built-in descriptors if any
        }
      }
    })();
  \`;
  vm.runInContext(lockGlobalsCode, context, { timeout: timeoutMs });

  // Freeze the null-prototype sandbox object itself
  Object.freeze(sandbox);

  // Syntax-validate user source independently so unbalanced tokens cannot break out of the wrapper
  new vm.Script('"use strict";\\n' + source + '\\n', { filename: 'user-plugin-syntax.js' });

  const loadFnSource = \`
    (function(definePixelogyPlugin, module, exports) {
      "use strict";
      \${source}
      if (module.exports && (typeof module.exports === 'function' || typeof module.exports.execute === 'function')) {
        return module.exports;
      }
      if (typeof exports.execute === 'function') {
        return { manifest: exports.manifest, execute: exports.execute };
      }
      if (typeof execute === 'function') {
        return { manifest: typeof manifest !== 'undefined' ? manifest : undefined, execute };
      }
      return undefined;
    })
  \`;

  const userLoaderFn = new vm.Script(loadFnSource, { filename: 'user-plugin-load.js' })
    .runInContext(context, { timeout: timeoutMs });

  // Separate minimal driver context invokes runtime hooks with V8 timeout enforcement
  // without exposing any runtime handle inside the untrusted plugin VM context.
  const driverContext = vm.createContext({ invoke: null });
  const runTimed = (fn) => {
    driverContext.invoke = fn;
    try {
      return vm.runInContext('invoke()', driverContext, { timeout: timeoutMs });
    } finally {
      driverContext.invoke = null;
    }
  };

  const loadJson = runTimed(() => runtimeHooks.load(userLoaderFn));
  if (typeof loadJson !== 'string') {
    throw new TypeError('Sandboxed plugin loader returned a non-serializable result');
  }
  const parsedLoad = JSON.parse(loadJson);
  if (parsedLoad && parsedLoad.__pixelogyError === true) {
    parentPort.postMessage({
      ok: false,
      errorName: typeof parsedLoad.errorName === 'string' ? parsedLoad.errorName : 'Error',
      errorMessage: typeof parsedLoad.errorMessage === 'string' ? parsedLoad.errorMessage : 'Plugin load error',
    });
    return;
  }

  const runExecutePhase = (execBytes, execParamsJson) => {
    try {
      const payloadJson = runTimed(() => runtimeHooks.execute(execBytes, execParamsJson));
      if (typeof payloadJson !== 'string') {
        throw new TypeError('Sandboxed plugin returned a non-serializable result');
      }

      const byteLen = Buffer.byteLength(payloadJson, 'utf8');
      if (byteLen > maxOutputBytes) {
        parentPort.postMessage({
          ok: false,
          errorName: 'PluginOutputLimitError',
          errorMessage: 'Plugin output size (' + byteLen + ' bytes) exceeds sandbox limit (' + maxOutputBytes + ' bytes)',
          actualBytes: byteLen,
        });
        return;
      }

      const parsedCheck = JSON.parse(payloadJson);
      if (parsedCheck && parsedCheck.__pixelogyError === true) {
        parentPort.postMessage({
          ok: false,
          errorName: typeof parsedCheck.errorName === 'string' ? parsedCheck.errorName : 'Error',
          errorMessage: typeof parsedCheck.errorMessage === 'string' ? parsedCheck.errorMessage : 'Plugin error',
          ...(typeof parsedCheck.actualBytes === 'number' ? { actualBytes: parsedCheck.actualBytes } : {}),
        });
        return;
      }

      parentPort.postMessage({ ok: true, phase: 'result', payloadJson });
    } catch (err) {
      const errorName = err && typeof err === 'object' && typeof err.name === 'string' ? err.name : 'Error';
      const errorMessage = err && typeof err === 'object' && typeof err.message === 'string' ? err.message : String(err);
      parentPort.postMessage({ ok: false, errorName, errorMessage });
    }
  };

  // Two-phase execution: raw pixels NEVER exist in worker memory during phase-1 load.
  // Wait for host to validate manifest/SPDX/read-only/inputContract/params and transfer pixels in phase 2.
  parentPort.once('message', (msg) => {
    if (msg && msg.phase === 'execute' && typeof msg.paramsJson === 'string' && msg.bytes) {
      runExecutePhase(msg.bytes, msg.paramsJson);
    }
  });
  parentPort.postMessage({
    ok: true,
    phase: 'manifest',
    manifestJson: JSON.stringify(parsedLoad.manifest === undefined ? null : parsedLoad.manifest),
  });
}

try {
  run();
} catch (err) {
  const errorName = err && typeof err === 'object' && typeof err.name === 'string' ? err.name : 'Error';
  const errorMessage = err && typeof err === 'object' && typeof err.message === 'string' ? err.message : String(err);
  parentPort.postMessage({ ok: false, errorName, errorMessage });
}
`;

function serializePlaneMeta(plane: RawPlaneView): string {
  return JSON.stringify({
    width: plane.width,
    height: plane.height,
    dtype: plane.dtype,
    bitDepth: plane.bitDepth,
    pixelSizeUm: plane.pixelSizeUm,
    channelName: plane.channelName,
    channelIndex: plane.channelIndex,
    zIndex: plane.zIndex,
    tIndex: plane.tIndex,
    metadata: plane.metadata,
  });
}

function finalizePluginResult(args: {
  manifest: PixelogyPluginManifest;
  rawOutput: unknown;
  resolvedParams: Record<string, unknown>;
  runtime: 'node-worker-vm' | 'browser-worker' | 'in-process-builtin';
  durationMs: number;
  inputSha256: string;
  localCopyMutated: boolean;
  maxOutputBytes: number;
}): PluginResult {
  const parsedOutput = PluginOutputSchema.safeParse(args.rawOutput);
  if (!parsedOutput.success) {
    const issues = parsedOutput.error.issues.map((i) => {
      const p = i.path.length > 0 ? `${i.path.join('.')}: ` : '';
      return `${p}${i.message}`;
    });
    throw new PluginValidationError(
      `Plugin "${args.manifest.id}" returned invalid PluginOutput: ${issues.join('; ')}`,
      issues,
    );
  }

  const warnings = [...parsedOutput.data.warnings];
  if (args.localCopyMutated) {
    warnings.push(LOCAL_COPY_MUTATED_WARNING);
  }

  const assembled = {
    metrics: parsedOutput.data.metrics,
    tables: parsedOutput.data.tables,
    overlays: parsedOutput.data.overlays,
    warnings,
    provenance: {
      pluginId: args.manifest.id,
      pluginVersion: args.manifest.version,
      spdxLicense: args.manifest.spdxLicense,
      executedAt: new Date().toISOString(),
      runtime: args.runtime,
      durationMs: Math.max(0, Number(args.durationMs.toFixed(3))),
      inputSha256: args.inputSha256,
      inputUnmodified: true as const,
      parameters: args.resolvedParams,
      ...(args.manifest.ruoNotice !== undefined ? { ruoNotice: args.manifest.ruoNotice } : {}),
    },
  };

  const finalSerializedBytes = new TextEncoder().encode(JSON.stringify(assembled)).byteLength;
  if (finalSerializedBytes > args.maxOutputBytes) {
    throw new PluginOutputLimitError(finalSerializedBytes, args.maxOutputBytes);
  }

  return PluginResultSchema.parse(assembled);
}

/**
 * Executes user plugin JS source inside an isolated Node.js `worker_threads` Worker
 * running a locked `node:vm` context (JavaScript runtime isolation, not an OS/kernel
 * boundary for hostile native code):
 * - Shadows `process`, `fs`, `fetch`, `require`, `WebTransport`, and `globalThis.constructor`
 * - Frozen null-prototype sandbox object + `codeGeneration: { strings: false, wasm: false }`
 * - Worker `env: {}` + V8 memory `resourceLimits` + external ArrayBuffer/TypedArray accounting
 * - Hard `timeoutMs` worker termination (kills infinite loops cleanly)
 * - Streaming byte-counted output serialization & Zod `PluginResultSchema` validation
 * - Pre/post SHA-256 verification proving the caller's raw input buffer was never mutated
 */
export async function runPluginSourceInSandbox(
  source: string,
  plane: RawPlaneView,
  options: SandboxExecutionOptions = {},
): Promise<PluginResult> {
  if (typeof source !== 'string' || source.trim().length === 0) {
    throw new PluginValidationError('Plugin source must be a non-empty JavaScript string');
  }

  RawPlaneViewSchema.parse(plane);

  const { timeoutMs, maxOutputBytes, maxMemoryMb } = validateSandboxLimits(options);

  let explicitManifest: PixelogyPluginManifest | undefined;
  let initialParams: Record<string, unknown> = options.params ?? {};

  if (options.manifest !== undefined) {
    explicitManifest = assertValidPluginManifest(options.manifest);
    validatePlaneAgainstContract(explicitManifest, plane);
    initialParams = validatePluginParameters(explicitManifest, initialParams);
  }

  const normalizedSource = normalizePluginSource(source);
  assertPluginSourceSafe(normalizedSource);

  const preHash = computeRawPlaneSha256(plane);

  // Phase 1 workerData intentionally omits raw pixels; pixels are copied and transferred
  // ONLY in phase-2 'execute' AFTER manifest/SPDX/read-only/inputContract/params validation succeeds.
  const workerPayload: WorkerRequestPayload = {
    source: normalizedSource,
    metaJson: serializePlaneMeta(plane),
    timeoutMs,
    maxOutputBytes,
    maxMemoryMb,
  };

  const startMs = performance.now();
  let validatedEmbeddedManifest: PixelogyPluginManifest | undefined;
  let validatedEmbeddedParams: Record<string, unknown> | undefined;

  const workerResult = await new Promise<WorkerSuccessResponse>((resolve, reject) => {
    let settled = false;

    const worker = new NodeWorker(NODE_SANDBOX_WORKER_SCRIPT, {
      eval: true,
      env: {},
      execArgv: [],
      workerData: workerPayload,
      resourceLimits: {
        maxOldGenerationSizeMb: maxMemoryMb,
        maxYoungGenerationSizeMb: Math.min(32, Math.max(8, Math.floor(maxMemoryMb / 4))),
        stackSizeMb: 4,
      },
    });

    const cleanup = () => {
      clearTimeout(timer);
      worker.removeAllListeners();
    };

    const settleAfterTerminate = (fn: () => void) => {
      if (settled) return;
      settled = true;
      cleanup();
      void worker
        .terminate()
        .catch(() => undefined)
        .finally(fn);
    };

    const timer = setTimeout(() => {
      settleAfterTerminate(() => {
        reject(new PluginTimeoutError(timeoutMs));
      });
    }, timeoutMs);

    worker.on('message', (msg: WorkerResponse) => {
      if (settled) return;

      if (msg.ok && msg.phase === 'manifest') {
        // Pre-validate embedded manifest (SPDX, permissions, inputContract, params) BEFORE transferring raw pixels!
        try {
          let resolvedParams: Record<string, unknown>;
          if (explicitManifest !== undefined) {
            resolvedParams = initialParams;
          } else {
            const parsedManifest = JSON.parse(msg.manifestJson) as unknown;
            const manifest = assertValidPluginManifest(parsedManifest);
            validatePlaneAgainstContract(manifest, plane);
            resolvedParams = validatePluginParameters(manifest, options.params ?? {});
            validatedEmbeddedManifest = manifest;
            validatedEmbeddedParams = resolvedParams;
          }

          // Deep-copy host raw pixel bytes into an isolated buffer ONLY after validation succeeded
          const hostByteView = new Uint8Array(
            plane.data.buffer,
            plane.data.byteOffset,
            plane.data.byteLength,
          );
          const isolatedCopy = new Uint8Array(hostByteView.byteLength);
          isolatedCopy.set(hostByteView);

          worker.postMessage(
            {
              phase: 'execute',
              paramsJson: JSON.stringify(resolvedParams),
              bytes: isolatedCopy,
            },
            [isolatedCopy.buffer],
          );
        } catch (err) {
          settleAfterTerminate(() => {
            reject(err);
          });
        }
        return;
      }

      if (msg.ok) {
        settleAfterTerminate(() => {
          resolve(msg);
        });
        return;
      }

      if (msg.errorName === 'PluginOutputLimitError') {
        settleAfterTerminate(() => {
          reject(new PluginOutputLimitError(msg.actualBytes ?? maxOutputBytes + 1, maxOutputBytes));
        });
        return;
      }

      if (
        msg.errorName === 'Error' &&
        msg.errorMessage.includes('Script execution timed out')
      ) {
        settleAfterTerminate(() => {
          reject(new PluginTimeoutError(timeoutMs));
        });
        return;
      }

      settleAfterTerminate(() => {
        reject(new PluginSandboxError(`${msg.errorName}: ${msg.errorMessage}`));
      });
    });

    worker.once('error', (err) => {
      settleAfterTerminate(() => {
        reject(new PluginSandboxError(`Sandbox worker error: ${err.message}`, { cause: err }));
      });
    });

    worker.once('exit', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (code !== 0) {
        reject(new PluginSandboxError(`Sandbox worker exited abnormally with code ${code}`));
      } else {
        reject(new PluginSandboxError('Sandbox worker exited without returning a result'));
      }
    });
  });

  const durationMs = performance.now() - startMs;

  // Authoritative host raw buffer immutability verification
  const postHash = computeRawPlaneSha256(plane);
  if (postHash !== preHash) {
    throw new PluginImmutabilityError();
  }

  let parsedEnvelope: {
    output: unknown;
    manifest?: unknown;
    localCopyMutated?: boolean;
  };
  try {
    parsedEnvelope = JSON.parse(workerResult.payloadJson) as {
      output: unknown;
      manifest?: unknown;
      localCopyMutated?: boolean;
    };
  } catch (err) {
    throw new PluginSandboxError('Failed to parse sandboxed plugin JSON output', { cause: err });
  }

  const effectiveManifest =
    explicitManifest ?? validatedEmbeddedManifest ?? assertValidPluginManifest(parsedEnvelope.manifest);
  if (explicitManifest === undefined && validatedEmbeddedManifest === undefined) {
    validatePlaneAgainstContract(effectiveManifest, plane);
  }
  const validatedParams =
    validatedEmbeddedParams ?? validatePluginParameters(effectiveManifest, options.params ?? {});

  return finalizePluginResult({
    manifest: effectiveManifest,
    rawOutput: parsedEnvelope.output,
    resolvedParams: validatedParams,
    runtime: 'node-worker-vm',
    durationMs,
    inputSha256: preHash,
    localCopyMutated: Boolean(parsedEnvelope.localCopyMutated),
    maxOutputBytes,
  });
}

export function buildBrowserWorkerScript(
  normalizedSource: string,
  metaJson: string,
  maxOutputBytes: number,
  maxMemoryMb: number,
  hasExplicitManifest: boolean,
): string {
  // CSP-safe structural pre-check (no host-thread `new Function` / `'unsafe-eval'`)
  assertPluginSourceSafe(normalizedSource);
  const maxExternalBytes = Math.floor(maxMemoryMb * 1024 * 1024);

  // Pass the user plugin loader as an anonymous function expression ARGUMENT to the runtime IIFE
  // so `__sendToHost` and all internal sandbox state are NEVER in user code's lexical scope chain.
  return `
'use strict';
(function(invokeUserPlugin) {
  const __sendToHost = self.postMessage.bind(self);
  const blockedGlobals = [
    'fetch',
    'XMLHttpRequest',
    'WebSocket',
    'WebTransport',
    'EventSource',
    'importScripts',
    'indexedDB',
    'caches',
    'BroadcastChannel',
    'SharedWorker',
    'Worker',
    'navigator',
    'postMessage',
  ];

  // Walk self's full prototype chain (DedicatedWorkerGlobalScope.prototype, WorkerGlobalScope.prototype, etc.)
  // deleting and non-configurably shadowing blocked globals so Object.getPrototypeOf(self) cannot recover them.
  let scopeTarget = self;
  while (scopeTarget && scopeTarget !== Object.prototype) {
    for (const name of blockedGlobals) {
      try {
        const desc = Object.getOwnPropertyDescriptor(scopeTarget, name);
        if (desc) {
          if (desc.configurable) {
            try { delete scopeTarget[name]; } catch {}
            try {
              Object.defineProperty(scopeTarget, name, {
                value: undefined,
                writable: false,
                configurable: false,
                enumerable: false,
              });
            } catch {}
          }
        } else if (scopeTarget === self) {
          Object.defineProperty(self, name, {
            value: undefined,
            writable: false,
            configurable: false,
            enumerable: false,
          });
        }
      } catch {
        try { scopeTarget[name] = undefined; } catch {}
      }
    }
    scopeTarget = Object.getPrototypeOf(scopeTarget);
  }

  // Capture intrinsic helpers BEFORE any untrusted user code executes
  const safeJsonParse = JSON.parse;
  const safeJsonStringify = JSON.stringify;
  const safeMathImul = Math.imul;
  const safeMathFloor = Math.floor;
  const safeMathMax = Math.max;
  const safeMathMin = Math.min;
  const safeObjectKeys = Object.keys;
  const safeObjectAssign = Object.assign;
  const safeObjectCreate = Object.create;
  const safeObjectFreeze = Object.freeze;
  const safeObjectDefineProperty = Object.defineProperty;
  const safeObjectGetOwnPropertyDescriptor = Object.getOwnPropertyDescriptor;
  const safeObjectGetPrototypeOf = Object.getPrototypeOf;
  const safeArrayIsArray = Array.isArray;
  const safeReflectConstruct = Reflect.construct;
  const safeReflectApply = Reflect.apply;
  const safeReflectGet = Reflect.get;
  const safeNumber = Number;
  const safeIsFinite = Number.isFinite;
  const safeSymbolIterator = Symbol.iterator;
  const safeSet = Set;
  const safeSetHas = Set.prototype.has;
  const safeSetAdd = Set.prototype.add;
  const safeSetDelete = Set.prototype.delete;
  const safeArrayPush = Array.prototype.push;
  const safeArrayJoin = Array.prototype.join;
  const safeStrCharCodeAt = String.prototype.charCodeAt;
  const safeRangeError = RangeError;
  const safeTypeError = TypeError;
  const safeString = String;
  const parsedMeta = safeJsonParse(${JSON.stringify(metaJson)});

  const OrigArrayBuffer = ArrayBuffer;
  const OrigUint8Array = Uint8Array;
  const OrigTypedArrayCtors = {
    Int8Array,
    Uint8Array,
    Uint8ClampedArray,
    Int16Array,
    Uint16Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    Float64Array,
    BigInt64Array,
    BigUint64Array,
  };
  const OrigProtoToCtor = new Map();
  for (const k of safeObjectKeys(OrigTypedArrayCtors)) {
    const c = OrigTypedArrayCtors[k];
    if (typeof c === 'function') {
      OrigProtoToCtor.set(c.prototype, c);
    }
  }
  const safeMapGet = Map.prototype.get;

  const abByteLenGetter = safeObjectGetOwnPropertyDescriptor(OrigArrayBuffer.prototype, 'byteLength').get;
  const TypedArrayProto = safeObjectGetPrototypeOf(OrigUint8Array.prototype);
  const taLengthGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'length').get;
  const taByteLengthGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'byteLength').get;
  const taBpeGetter = safeObjectGetOwnPropertyDescriptor(TypedArrayProto, 'BYTES_PER_ELEMENT');

  const getNativeTypedArrayLength = (obj) => {
    try {
      return safeReflectApply(taLengthGetter, obj, []);
    } catch {
      return -1;
    }
  };

  const maxExternalBytes = ${maxExternalBytes};
  let allocatedExternalBytes = 0;

  const chargeExternalBytes = (byteLength) => {
    if (typeof byteLength !== 'number' || !safeIsFinite(byteLength) || byteLength < 0) {
      return;
    }
    const nextTotal = allocatedExternalBytes + byteLength;
    if (nextTotal > maxExternalBytes) {
      throw new safeRangeError(
        'Sandbox external ArrayBuffer memory limit exceeded (' +
          nextTotal +
          ' > ' +
          maxExternalBytes +
          ' bytes)',
      );
    }
    allocatedExternalBytes = nextTotal;
  };

  const collectIterableBounded = (iterable, bpe) => {
    const iterFn = iterable[safeSymbolIterator];
    const iter = safeReflectApply(iterFn, iterable, []);
    if (!iter || typeof iter.next !== 'function') {
      throw new safeTypeError('Object is not iterable');
    }
    const collected = [];
    const remainingBytes = safeMathMax(0, maxExternalBytes - allocatedExternalBytes);
    const maxAllowedElements = safeMathFloor(remainingBytes / bpe);
    while (true) {
      const step = safeReflectApply(iter.next, iter, []);
      if (!step || step.done) break;
      if (collected.length + 1 > maxAllowedElements) {
        throw new safeRangeError(
          'Sandbox external TypedArray iterable allocation exceeds memory limit (' +
            maxExternalBytes +
            ' bytes)',
        );
      }
      safeReflectApply(safeArrayPush, collected, [step.value]);
    }
    chargeExternalBytes(collected.length * bpe);
    return collected;
  };

  const snapshotArrayLikeBounded = (srcObj, bpe) => {
    const rawLen = safeNumber(srcObj.length);
    const len = !safeIsFinite(rawLen) || rawLen <= 0 ? 0 : safeMathFloor(rawLen);
    chargeExternalBytes(len * bpe);
    const collected = [];
    for (let i = 0; i < len; i++) {
      safeReflectApply(safeArrayPush, collected, [srcObj[i]]);
    }
    return collected;
  };

  const CtorMap = safeObjectAssign(safeObjectCreate(null), {
    uint8: OrigTypedArrayCtors.Uint8Array,
    uint16: OrigTypedArrayCtors.Uint16Array,
    uint32: OrigTypedArrayCtors.Uint32Array,
    int16: OrigTypedArrayCtors.Int16Array,
    int32: OrigTypedArrayCtors.Int32Array,
    float32: OrigTypedArrayCtors.Float32Array,
    float64: OrigTypedArrayCtors.Float64Array,
  });

  // Wrap ArrayBuffer & TypedArray constructors/methods to enforce cumulative maxMemoryMb cap in Web Workers
  const WrappedArrayBuffer = new Proxy(OrigArrayBuffer, {
    construct(target, argArray, newTarget) {
      const reqBytes = argArray.length > 0 ? safeNumber(argArray[0]) : 0;
      const coercedBytes = !safeIsFinite(reqBytes) || reqBytes < 0 ? 0 : safeMathFloor(reqBytes);
      if (coercedBytes > 0) {
        chargeExternalBytes(coercedBytes);
      }
      const rawOpts = argArray[1];
      let sanitizedArgs;
      if (rawOpts !== undefined && rawOpts !== null && typeof rawOpts === 'object' && rawOpts.maxByteLength !== undefined) {
        const maxReq = safeNumber(rawOpts.maxByteLength);
        if (!safeIsFinite(maxReq) || maxReq < 0 || maxReq > maxExternalBytes) {
          throw new safeRangeError('Sandbox ArrayBuffer maxByteLength exceeds external memory limit');
        }
        const sanitizedOpts = safeObjectCreate(null);
        sanitizedOpts.maxByteLength = safeMathFloor(maxReq);
        sanitizedArgs = [coercedBytes, sanitizedOpts];
      } else {
        sanitizedArgs = [coercedBytes];
      }
      const actualTarget = newTarget === WrappedArrayBuffer ? target : newTarget;
      return safeReflectConstruct(target, sanitizedArgs, actualTarget);
    },
  });

  const origAbSlice = OrigArrayBuffer.prototype.slice;
  safeObjectDefineProperty(OrigArrayBuffer.prototype, 'slice', {
    value: function slice(begin, end) {
      const len = safeReflectApply(abByteLenGetter, this, []);
      const b = begin === undefined ? 0 : safeNumber(begin);
      const e = end === undefined ? len : safeNumber(end);
      const start = !safeIsFinite(b) ? 0 : (b < 0 ? safeMathMax(len + safeMathFloor(b), 0) : safeMathMin(safeMathFloor(b), len));
      const stop = !safeIsFinite(e) ? len : (e < 0 ? safeMathMax(len + safeMathFloor(e), 0) : safeMathMin(safeMathFloor(e), len));
      const sliceLen = safeMathMax(0, stop - start);
      chargeExternalBytes(sliceLen);
      return safeReflectApply(origAbSlice, this, [start, stop]);
    },
    writable: false,
    configurable: false,
  });

  if (typeof OrigArrayBuffer.prototype.resize === 'function') {
    const origAbResize = OrigArrayBuffer.prototype.resize;
    safeObjectDefineProperty(OrigArrayBuffer.prototype, 'resize', {
      value: function resize(newByteLength) {
        const prev = safeReflectApply(abByteLenGetter, this, []);
        const next = safeNumber(newByteLength);
        const coercedNext = !safeIsFinite(next) || next < 0 ? 0 : safeMathFloor(next);
        if (coercedNext > prev) {
          chargeExternalBytes(coercedNext - prev);
        }
        return safeReflectApply(origAbResize, this, [coercedNext]);
      },
      writable: false,
      configurable: false,
    });
  }

  for (const transferMethod of ['transfer', 'transferToFixedLength']) {
    if (typeof OrigArrayBuffer.prototype[transferMethod] === 'function') {
      const origTransfer = OrigArrayBuffer.prototype[transferMethod];
      safeObjectDefineProperty(OrigArrayBuffer.prototype, transferMethod, {
        value: function(newByteLength) {
          const prev = safeReflectApply(abByteLenGetter, this, []);
          if (newByteLength === undefined) {
            return safeReflectApply(origTransfer, this, []);
          }
          const next = safeNumber(newByteLength);
          const coercedNext = !safeIsFinite(next) || next < 0 ? 0 : safeMathFloor(next);
          if (coercedNext > prev) {
            chargeExternalBytes(coercedNext - prev);
          }
          return safeReflectApply(origTransfer, this, [coercedNext]);
        },
        writable: false,
        configurable: false,
      });
    }
  }

  safeObjectDefineProperty(OrigArrayBuffer.prototype, 'constructor', {
    value: WrappedArrayBuffer,
    writable: false,
    configurable: false,
  });
  safeObjectDefineProperty(globalThis, 'ArrayBuffer', {
    value: WrappedArrayBuffer,
    writable: false,
    configurable: false,
  });

  const getBpeForTypedArray = (inst) => {
    const proto = safeObjectGetPrototypeOf(inst);
    const origCtor = safeReflectApply(safeMapGet, OrigProtoToCtor, [proto]);
    if (origCtor) return origCtor.BYTES_PER_ELEMENT;
    return taBpeGetter && typeof taBpeGetter.value === 'number' ? taBpeGetter.value : 1;
  };

  if (TypedArrayProto && typeof TypedArrayProto.slice === 'function') {
    const origTaSlice = TypedArrayProto.slice;
    safeObjectDefineProperty(TypedArrayProto, 'slice', {
      value: function slice(start, end) {
        const len = safeReflectApply(taLengthGetter, this, []);
        const bpe = getBpeForTypedArray(this);
        const rawS = start === undefined ? 0 : safeNumber(start);
        const rawE = end === undefined ? len : safeNumber(end);
        const s = !safeIsFinite(rawS) ? 0 : (rawS < 0 ? safeMathMax(len + safeMathFloor(rawS), 0) : safeMathMin(safeMathFloor(rawS), len));
        const e = !safeIsFinite(rawE) ? len : (rawE < 0 ? safeMathMax(len + safeMathFloor(rawE), 0) : safeMathMin(safeMathFloor(rawE), len));
        chargeExternalBytes(safeMathMax(0, e - s) * bpe);
        return safeReflectApply(origTaSlice, this, [s, e]);
      },
      writable: false,
      configurable: false,
    });
  }

  if (TypedArrayProto && typeof TypedArrayProto.toReversed === 'function') {
    const origToReversed = TypedArrayProto.toReversed;
    safeObjectDefineProperty(TypedArrayProto, 'toReversed', {
      value: function toReversed() {
        const bytes = safeReflectApply(taByteLengthGetter, this, []);
        chargeExternalBytes(bytes);
        return safeReflectApply(origToReversed, this, []);
      },
      writable: false,
      configurable: false,
    });
  }

  if (TypedArrayProto && typeof TypedArrayProto.toSorted === 'function') {
    const origToSorted = TypedArrayProto.toSorted;
    safeObjectDefineProperty(TypedArrayProto, 'toSorted', {
      value: function toSorted(compareFn) {
        const bytes = safeReflectApply(taByteLengthGetter, this, []);
        chargeExternalBytes(bytes);
        return safeReflectApply(origToSorted, this, compareFn === undefined ? [] : [compareFn]);
      },
      writable: false,
      configurable: false,
    });
  }

  if (TypedArrayProto && typeof TypedArrayProto.with === 'function') {
    const origWith = TypedArrayProto.with;
    safeObjectDefineProperty(TypedArrayProto, 'with', {
      value: function withValue(index, value) {
        const bytes = safeReflectApply(taByteLengthGetter, this, []);
        const coercedIdx = safeNumber(index);
        chargeExternalBytes(bytes);
        return safeReflectApply(origWith, this, [coercedIdx, value]);
      },
      writable: false,
      configurable: false,
    });
  }

  if (TypedArrayProto && typeof TypedArrayProto.map === 'function') {
    const origMap = TypedArrayProto.map;
    safeObjectDefineProperty(TypedArrayProto, 'map', {
      value: function map(callbackFn, thisArg) {
        const bytes = safeReflectApply(taByteLengthGetter, this, []);
        chargeExternalBytes(bytes);
        return safeReflectApply(origMap, this, arguments.length > 1 ? [callbackFn, thisArg] : [callbackFn]);
      },
      writable: false,
      configurable: false,
    });
  }

  if (TypedArrayProto && typeof TypedArrayProto.filter === 'function') {
    safeObjectDefineProperty(TypedArrayProto, 'filter', {
      value: function filter(predicate, thisArg) {
        if (typeof predicate !== 'function') {
          throw new safeTypeError('TypedArray.prototype.filter predicate must be a function');
        }
        const len = safeReflectApply(taLengthGetter, this, []);
        const bpe = getBpeForTypedArray(this);
        const proto = safeObjectGetPrototypeOf(this);
        const origCtor = safeReflectApply(safeMapGet, OrigProtoToCtor, [proto]) || OrigUint8Array;
        const remainingBytes = safeMathMax(0, maxExternalBytes - allocatedExternalBytes);
        const maxAllowedElements = safeMathFloor(remainingBytes / bpe);
        const kept = [];
        for (let i = 0; i < len; i++) {
          const v = this[i];
          if (safeReflectApply(predicate, thisArg, [v, i, this])) {
            if (kept.length + 1 > maxAllowedElements) {
              throw new safeRangeError(
                'Sandbox external TypedArray filter allocation exceeds memory limit (' +
                  maxExternalBytes +
                  ' bytes)',
              );
            }
            safeReflectApply(safeArrayPush, kept, [v]);
          }
        }
        chargeExternalBytes(kept.length * bpe);
        return new origCtor(kept);
      },
      writable: false,
      configurable: false,
    });
  }

  for (const ctorName of safeObjectKeys(OrigTypedArrayCtors)) {
    const OrigCtor = OrigTypedArrayCtors[ctorName];
    if (typeof OrigCtor !== 'function') continue;
    const bpe = OrigCtor.BYTES_PER_ELEMENT;
    const origFrom = OrigCtor.from;
    const origOf = OrigCtor.of;

    const WrappedCtor = new Proxy(OrigCtor, {
      construct(target, argArray, newTarget) {
        const actualTarget = newTarget === WrappedCtor ? target : newTarget;
        if (argArray.length === 0) {
          return safeReflectConstruct(target, [], actualTarget);
        }
        const first = argArray[0];
        if (first instanceof OrigArrayBuffer) {
          const viewArgs = [first];
          if (argArray.length > 1 && argArray[1] !== undefined) {
            safeReflectApply(safeArrayPush, viewArgs, [safeNumber(argArray[1])]);
            if (argArray.length > 2 && argArray[2] !== undefined) {
              safeReflectApply(safeArrayPush, viewArgs, [safeNumber(argArray[2])]);
            }
          }
          return safeReflectConstruct(target, viewArgs, actualTarget);
        }
        const nativeTaLen = getNativeTypedArrayLength(first);
        if (nativeTaLen >= 0) {
          chargeExternalBytes(nativeTaLen * bpe);
          return safeReflectConstruct(target, [first], actualTarget);
        }
        if (typeof first !== 'object' || first === null) {
          const reqLen = safeNumber(first);
          const coercedLen = !safeIsFinite(reqLen) || reqLen <= 0 ? 0 : safeMathFloor(reqLen);
          if (coercedLen > 0) {
            chargeExternalBytes(coercedLen * bpe);
          }
          return safeReflectConstruct(target, [coercedLen], actualTarget);
        }
        if (typeof first[safeSymbolIterator] === 'function') {
          const collected = collectIterableBounded(first, bpe);
          return safeReflectConstruct(target, [collected], actualTarget);
        }
        if (first.length !== undefined) {
          const collected = snapshotArrayLikeBounded(first, bpe);
          return safeReflectConstruct(target, [collected], actualTarget);
        }
        return safeReflectConstruct(target, [0], actualTarget);
      },
      get(target, prop, receiver) {
        if (prop === 'from') {
          return function from(source, mapFn, thisArg) {
            if (source === null || source === undefined) {
              return safeReflectApply(origFrom, target, [source]);
            }
            if (typeof source === 'object' && typeof source[safeSymbolIterator] === 'function') {
              const collected = collectIterableBounded(source, bpe);
              const callArgs = mapFn !== undefined ? [collected, mapFn, thisArg] : [collected];
              return safeReflectApply(origFrom, target, callArgs);
            }
            if (typeof source === 'string') {
              chargeExternalBytes(source.length * bpe);
              const callArgs = mapFn !== undefined ? [source, mapFn, thisArg] : [source];
              return safeReflectApply(origFrom, target, callArgs);
            }
            if (source.length !== undefined) {
              const collected = snapshotArrayLikeBounded(source, bpe);
              const callArgs = mapFn !== undefined ? [collected, mapFn, thisArg] : [collected];
              return safeReflectApply(origFrom, target, callArgs);
            }
            return safeReflectApply(origFrom, target, [[]]);
          };
        }
        if (prop === 'of') {
          return function of() {
            const items = [];
            chargeExternalBytes(arguments.length * bpe);
            for (let i = 0; i < arguments.length; i++) {
              safeReflectApply(safeArrayPush, items, [arguments[i]]);
            }
            return safeReflectApply(origOf, target, items);
          };
        }
        return safeReflectGet(target, prop, receiver);
      },
    });

    safeObjectDefineProperty(OrigCtor.prototype, 'constructor', {
      value: WrappedCtor,
      writable: false,
      configurable: false,
    });
    safeObjectDefineProperty(globalThis, ctorName, {
      value: WrappedCtor,
      writable: false,
      configurable: false,
    });
  }

  const utf8ByteLength = (str) => {
    let bytes = 0;
    for (let i = 0; i < str.length; i++) {
      const code = safeReflectApply(safeStrCharCodeAt, str, [i]);
      if (code < 0x80) bytes += 1;
      else if (code < 0x800) bytes += 2;
      else if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
        const next = safeReflectApply(safeStrCharCodeAt, str, [i + 1]);
        if (next >= 0xdc00 && next <= 0xdfff) {
          bytes += 4;
          i += 1;
        } else {
          bytes += 3;
        }
      } else {
        bytes += 3;
      }
    }
    return bytes;
  };

  const boundedJsonStringify = (rootValue, limitBytes) => {
    const chunks = [];
    let totalBytes = 0;
    const activeStack = new safeSet();
    const MAX_DEPTH = 64;

    const emit = (str) => {
      totalBytes += utf8ByteLength(str);
      if (totalBytes > limitBytes) {
        const err = new safeRangeError('Plugin output exceeded sandbox limit');
        err.name = 'PluginOutputLimitError';
        err.__actualBytes = totalBytes;
        throw err;
      }
      safeReflectApply(safeArrayPush, chunks, [str]);
    };

    const visit = (val, depth) => {
      if (depth > MAX_DEPTH) {
        throw new safeTypeError('Plugin output exceeded maximum nesting depth');
      }
      if (val === null) {
        emit('null');
        return;
      }
      const t = typeof val;
      if (t === 'boolean') {
        emit(val ? 'true' : 'false');
        return;
      }
      if (t === 'number') {
        if (!safeIsFinite(val)) {
          throw new safeRangeError('Plugin output contains non-finite number (NaN or Infinity)');
        }
        emit(safeString(val));
        return;
      }
      if (t === 'string') {
        emit(safeJsonStringify(val));
        return;
      }
      if (t === 'bigint') {
        throw new safeTypeError('Do not know how to serialize a BigInt');
      }
      if (t !== 'object') {
        emit('null');
        return;
      }
      if (safeReflectApply(safeSetHas, activeStack, [val])) {
        throw new safeTypeError('Converting circular structure to JSON');
      }
      safeReflectApply(safeSetAdd, activeStack, [val]);
      try {
        if (safeArrayIsArray(val)) {
          emit('[');
          for (let i = 0; i < val.length; i++) {
            if (i > 0) emit(',');
            const elem = val[i];
            if (elem === undefined || typeof elem === 'function' || typeof elem === 'symbol') {
              emit('null');
            } else {
              visit(elem, depth + 1);
            }
          }
          emit(']');
          return;
        }
        const keys = safeObjectKeys(val);
        emit('{');
        let written = 0;
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          const propVal = val[k];
          if (propVal === undefined || typeof propVal === 'function' || typeof propVal === 'symbol') {
            continue;
          }
          if (written > 0) emit(',');
          emit(safeJsonStringify(k));
          emit(':');
          visit(propVal, depth + 1);
          written += 1;
        }
        emit('}');
      } finally {
        safeReflectApply(safeSetDelete, activeStack, [val]);
      }
    };

    visit(rootValue, 0);
    return safeReflectApply(safeArrayJoin, chunks, ['']);
  };

  const checksumBytes = (bytes) => {
    let h1 = 0x811c9dc5;
    let h2 = 0x01000193;
    for (let i = 0; i < bytes.length; i++) {
      h1 ^= bytes[i];
      h1 = safeMathImul(h1, 0x01000193) >>> 0;
      h2 ^= (bytes[i] + (i & 0xff)) & 0xff;
      h2 = safeMathImul(h2, 0x27d4eb2d) >>> 0;
    }
    const pair = safeObjectCreate(null);
    pair.h1 = h1;
    pair.h2 = h2;
    return pair;
  };

  let loadedExecuteFn = null;
  let loadedManifest = undefined;

  const loadPlugin = () => {
    let registered = null;
    const definePixelogyPlugin = (def) => {
      registered = def;
      return def;
    };
    const exportsObj = safeObjectCreate(null);
    const moduleObj = { exports: exportsObj };

    const returned = invokeUserPlugin(definePixelogyPlugin, moduleObj, exportsObj);

    const candidate = returned || moduleObj.exports || registered;
    const executeFn = typeof candidate === 'function'
      ? candidate
      : candidate && typeof candidate.execute === 'function'
        ? candidate.execute
        : registered && typeof registered.execute === 'function'
          ? registered.execute
          : null;
    const pluginManifest = candidate && typeof candidate === 'object'
      ? candidate.manifest
      : registered && typeof registered === 'object'
        ? registered.manifest
        : undefined;

    if (typeof executeFn !== 'function') {
      throw new safeTypeError('Plugin source must export an execute(plane, params) function');
    }
    loadedExecuteFn = executeFn;
    loadedManifest = pluginManifest;
  };

  const runExecute = (buf, rawParamsJson) => {
    const rawParams = safeJsonParse(rawParamsJson);
    const u8 = new OrigUint8Array(buf);
    const preChecksum = checksumBytes(u8);

    const Ctor = CtorMap[parsedMeta.dtype];
    const data = new Ctor(buf);
    const width = parsedMeta.width;
    const height = parsedMeta.height;
    const frozenMeta = parsedMeta.metadata
      ? safeObjectFreeze(safeObjectAssign(safeObjectCreate(null), parsedMeta.metadata))
      : undefined;

    const rawPlane = safeObjectFreeze({
      width,
      height,
      dtype: parsedMeta.dtype,
      bitDepth: parsedMeta.bitDepth,
      ...(parsedMeta.pixelSizeUm !== undefined ? { pixelSizeUm: parsedMeta.pixelSizeUm } : {}),
      ...(parsedMeta.channelName !== undefined ? { channelName: parsedMeta.channelName } : {}),
      ...(parsedMeta.channelIndex !== undefined ? { channelIndex: parsedMeta.channelIndex } : {}),
      ...(parsedMeta.zIndex !== undefined ? { zIndex: parsedMeta.zIndex } : {}),
      ...(parsedMeta.tIndex !== undefined ? { tIndex: parsedMeta.tIndex } : {}),
      ...(frozenMeta !== undefined ? { metadata: frozenMeta } : {}),
      data,
      get(x, y) {
        if (x < 0 || y < 0 || x >= width || y >= height) return Number.NaN;
        const v = data[y * width + x];
        return v === undefined ? Number.NaN : v;
      },
    });

    const effectiveParams = safeObjectAssign(safeObjectCreate(null), rawParams);
    if (loadedManifest && loadedManifest.parametersSchema) {
      for (const key of safeObjectKeys(loadedManifest.parametersSchema)) {
        if (effectiveParams[key] === undefined && loadedManifest.parametersSchema[key]?.default !== undefined) {
          effectiveParams[key] = loadedManifest.parametersSchema[key].default;
        }
      }
    }

    const output = loadedExecuteFn(rawPlane, safeObjectFreeze(effectiveParams));
    if (output && (typeof output === 'object' || typeof output === 'function') && typeof output.then === 'function') {
      throw new safeTypeError('Sandboxed plugin execute() must be synchronous');
    }

    const postChecksum = checksumBytes(u8);
    const localCopyMutated =
      postChecksum.h1 !== preChecksum.h1 || postChecksum.h2 !== preChecksum.h2;

    const envelope = safeObjectCreate(null);
    envelope.output = output;
    envelope.manifest = loadedManifest;
    envelope.localCopyMutated = localCopyMutated;
    const payloadJson = boundedJsonStringify(envelope, ${maxOutputBytes});

    __sendToHost({ ok: true, phase: 'result', payloadJson });
  };

  self.onmessage = function(event) {
    try {
      const msg = event.data;
      if (msg && msg.phase === 'load') {
        loadPlugin();
        if (${hasExplicitManifest ? 'true' : 'false'}) {
          runExecute(msg.buffer, msg.paramsJson);
        } else {
          __sendToHost({
            ok: true,
            phase: 'manifest',
            manifestJson: boundedJsonStringify(loadedManifest === undefined ? null : loadedManifest, ${maxOutputBytes}),
          });
        }
        return;
      }
      if (msg && msg.phase === 'execute') {
        runExecute(msg.buffer, msg.paramsJson);
      }
    } catch (err) {
      __sendToHost({
        ok: false,
        errorName: err && err.name ? err.name : 'Error',
        errorMessage: err && err.message ? err.message : safeString(err),
        ...(err && typeof err.__actualBytes === 'number' ? { actualBytes: err.__actualBytes } : {}),
      });
    }
  };
})(function(
  definePixelogyPlugin,
  module,
  exports,
  fetch,
  XMLHttpRequest,
  WebSocket,
  WebTransport,
  EventSource,
  importScripts,
  indexedDB,
  caches,
  BroadcastChannel,
  SharedWorker,
  Worker,
  navigator,
  postMessage
) {
  "use strict";
  ${normalizedSource}
  if (module.exports && (typeof module.exports === 'function' || typeof module.exports.execute === 'function')) {
    return module.exports;
  }
  if (typeof exports.execute === 'function') {
    return { manifest: exports.manifest, execute: exports.execute };
  }
  if (typeof execute === 'function') {
    return { manifest: typeof manifest !== 'undefined' ? manifest : undefined, execute };
  }
  return undefined;
});
`;
}

/**
 * Browser Web Worker Blob isolation adapter with identical `PluginResult` contract
 * (JS Worker isolation without `'unsafe-eval'`, not an OS/kernel boundary).
 * Falls back cleanly to `runPluginSourceInSandbox` when invoked in Node.js unless
 * `options.fallbackToNodeSandbox === false`.
 */
export async function runPluginSourceInBrowserWorker(
  source: string,
  plane: RawPlaneView,
  options: BrowserWorkerSandboxOptions = {},
): Promise<PluginResult> {
  const hasWebWorker =
    typeof globalThis.Worker === 'function' &&
    typeof globalThis.Blob === 'function' &&
    typeof globalThis.URL === 'function' &&
    typeof globalThis.URL.createObjectURL === 'function';

  if (!hasWebWorker) {
    if (options.fallbackToNodeSandbox === false) {
      throw new PluginSandboxError(
        'Browser Web Worker APIs (Worker, Blob, URL.createObjectURL) are not available in this runtime',
      );
    }
    return runPluginSourceInSandbox(source, plane, options);
  }

  if (typeof source !== 'string' || source.trim().length === 0) {
    throw new PluginValidationError('Plugin source must be a non-empty JavaScript string');
  }

  RawPlaneViewSchema.parse(plane);

  const { timeoutMs, maxOutputBytes, maxMemoryMb } = validateSandboxLimits(options);

  let explicitManifest: PixelogyPluginManifest | undefined;
  let initialParams: Record<string, unknown> = options.params ?? {};

  if (options.manifest !== undefined) {
    explicitManifest = assertValidPluginManifest(options.manifest);
    validatePlaneAgainstContract(explicitManifest, plane);
    initialParams = validatePluginParameters(explicitManifest, initialParams);
  }

  const normalizedSource = normalizePluginSource(source);
  assertPluginSourceSafe(normalizedSource);

  const preHash = await computeRawPlaneSha256Async(plane);

  const hostByteView = new Uint8Array(
    plane.data.buffer,
    plane.data.byteOffset,
    plane.data.byteLength,
  );
  const isolatedCopy = new Uint8Array(hostByteView.byteLength);
  isolatedCopy.set(hostByteView);

  const workerCode = buildBrowserWorkerScript(
    normalizedSource,
    serializePlaneMeta(plane),
    maxOutputBytes,
    maxMemoryMb,
    explicitManifest !== undefined,
  );

  const blob = new Blob([workerCode], { type: 'application/javascript' });
  const blobUrl = URL.createObjectURL(blob);
  const startMs = performance.now();

  let validatedEmbeddedManifest: PixelogyPluginManifest | undefined;
  let validatedEmbeddedParams: Record<string, unknown> | undefined;

  let workerResult: WorkerSuccessResponse;
  try {
    workerResult = await new Promise<WorkerSuccessResponse>((resolve, reject) => {
      let settled = false;
      let worker: Worker;
      try {
        worker = new globalThis.Worker(blobUrl);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        reject(new PluginSandboxError(`Browser sandbox worker initialization failed: ${msg}`, { cause: err }));
        return;
      }

      const cleanup = () => {
        clearTimeout(timer);
        worker.onmessage = null;
        worker.onerror = null;
      };

      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        worker.terminate();
        reject(new PluginTimeoutError(timeoutMs));
      }, timeoutMs);

      worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        if (settled) return;
        const msg = event.data;

        if (msg.ok && msg.phase === 'manifest') {
          try {
            const parsedManifest = JSON.parse(msg.manifestJson) as unknown;
            const manifest = assertValidPluginManifest(parsedManifest);
            validatePlaneAgainstContract(manifest, plane);
            const resolvedParams = validatePluginParameters(manifest, options.params ?? {});
            validatedEmbeddedManifest = manifest;
            validatedEmbeddedParams = resolvedParams;
            worker.postMessage(
              {
                phase: 'execute',
                paramsJson: JSON.stringify(resolvedParams),
                buffer: isolatedCopy.buffer,
              },
              [isolatedCopy.buffer],
            );
          } catch (err) {
            settled = true;
            cleanup();
            worker.terminate();
            reject(err);
          }
          return;
        }

        settled = true;
        cleanup();
        worker.terminate();

        if (msg.ok) {
          resolve(msg);
          return;
        }
        if (msg.errorName === 'PluginOutputLimitError') {
          reject(
            new PluginOutputLimitError(msg.actualBytes ?? maxOutputBytes + 1, maxOutputBytes),
          );
          return;
        }
        reject(new PluginSandboxError(`${msg.errorName}: ${msg.errorMessage}`));
      };

      worker.onerror = (event: ErrorEvent) => {
        if (settled) return;
        settled = true;
        cleanup();
        worker.terminate();
        reject(new PluginSandboxError(`Browser sandbox worker error: ${event.message}`));
      };

      if (explicitManifest !== undefined) {
        worker.postMessage(
          {
            phase: 'load',
            paramsJson: JSON.stringify(initialParams),
            buffer: isolatedCopy.buffer,
          },
          [isolatedCopy.buffer],
        );
      } else {
        worker.postMessage({ phase: 'load' });
      }
    });
  } finally {
    URL.revokeObjectURL(blobUrl);
  }

  const durationMs = performance.now() - startMs;
  const postHash = await computeRawPlaneSha256Async(plane);
  if (postHash !== preHash) {
    throw new PluginImmutabilityError();
  }

  const parsedEnvelope = JSON.parse(workerResult.payloadJson) as {
    output: unknown;
    manifest?: unknown;
    localCopyMutated?: boolean;
  };

  const effectiveManifest =
    explicitManifest ?? validatedEmbeddedManifest ?? assertValidPluginManifest(parsedEnvelope.manifest);
  if (explicitManifest === undefined && validatedEmbeddedManifest === undefined) {
    validatePlaneAgainstContract(effectiveManifest, plane);
  }
  const validatedParams =
    validatedEmbeddedParams ?? validatePluginParameters(effectiveManifest, options.params ?? {});

  return finalizePluginResult({
    manifest: effectiveManifest,
    rawOutput: parsedEnvelope.output,
    resolvedParams: validatedParams,
    runtime: 'browser-worker',
    durationMs,
    inputSha256: preHash,
    localCopyMutated: Boolean(parsedEnvelope.localCopyMutated),
    maxOutputBytes,
  });
}

function isPluginDefinition(value: unknown): value is PixelogyPluginDefinition {
  return (
    value !== null &&
    typeof value === 'object' &&
    'manifest' in value &&
    'execute' in value &&
    typeof (value as PixelogyPluginDefinition).execute === 'function'
  );
}

/**
 * Unified sandboxed plugin runner:
 * - Accepts a trusted in-process `PixelogyPluginDefinition` (from `definePixelogyPlugin`)
 *   and executes it over a cloned immutable `RawPlaneView` with SHA-256 host immutability
 *   proof, output size limit, and strict Zod validation.
 * - Accepts untrusted JS plugin source (`string` or `{ source, manifest }`) and runs it
 *   in the full `worker_threads` + locked `node:vm` sandbox (`runPluginSourceInSandbox`).
 */
export async function runSandboxedPlugin(
  pluginOrSource: PixelogyPluginDefinition | PluginSourceBundle | string,
  plane: RawPlaneView,
  params: Record<string, unknown> = {},
  options: Omit<SandboxExecutionOptions, 'params'> = {},
): Promise<PluginResult> {
  if (typeof pluginOrSource === 'string') {
    return runPluginSourceInSandbox(pluginOrSource, plane, { ...options, params });
  }

  if (!isPluginDefinition(pluginOrSource)) {
    return runPluginSourceInSandbox(pluginOrSource.source, plane, {
      ...options,
      manifest: options.manifest ?? pluginOrSource.manifest,
      params,
    });
  }

  const { maxOutputBytes } = validateSandboxLimits(options);
  const manifest = assertValidPluginManifest(pluginOrSource.manifest);
  RawPlaneViewSchema.parse(plane);
  validatePlaneAgainstContract(manifest, plane);
  const validatedParams = validatePluginParameters(manifest, params);

  const preHash = computeRawPlaneSha256(plane);
  const immutablePlane = createImmutableRawPlaneView(plane);
  const clonePreHash = computeRawPlaneSha256(immutablePlane);

  const startMs = performance.now();
  const rawOutput = pluginOrSource.execute(immutablePlane, Object.freeze({ ...validatedParams }));
  const durationMs = performance.now() - startMs;

  if (
    rawOutput !== null &&
    typeof rawOutput === 'object' &&
    'then' in rawOutput &&
    typeof (rawOutput as { then?: unknown }).then === 'function'
  ) {
    throw new PluginSandboxError(
      'Plugin execute() must be synchronous and return a plain PluginOutput object',
    );
  }

  const postHash = computeRawPlaneSha256(plane);
  if (postHash !== preHash) {
    throw new PluginImmutabilityError();
  }

  const clonePostHash = computeRawPlaneSha256(immutablePlane);
  const localCopyMutated = clonePostHash !== clonePreHash;

  return finalizePluginResult({
    manifest,
    rawOutput,
    resolvedParams: validatedParams,
    runtime: 'in-process-builtin',
    durationMs,
    inputSha256: preHash,
    localCopyMutated,
    maxOutputBytes,
  });
}
