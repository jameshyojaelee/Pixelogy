import {
  LOCAL_COPY_MUTATED_WARNING,
  PluginOutputSchema,
  PluginResultSchema,
  RawPlaneViewSchema,
  computeRawPlaneSha256Async,
  type PixelogyPluginManifestInput,
  type PluginResult,
  type RawPlaneView,
} from './schema.js';
import {
  DEFAULT_MAX_MEMORY_MB,
  DEFAULT_MAX_OUTPUT_BYTES,
  DEFAULT_PLUGIN_TIMEOUT_MS,
  MAX_MAX_MEMORY_MB,
  MAX_MAX_OUTPUT_BYTES,
  MAX_PLUGIN_TIMEOUT_MS,
  MIN_MAX_OUTPUT_BYTES,
  MIN_PLUGIN_TIMEOUT_MS,
  PluginImmutabilityError,
  PluginOutputLimitError,
  PluginSandboxError,
  PluginTimeoutError,
  PluginValidationError,
  assertValidPluginManifest,
  validatePlaneAgainstContract,
  validatePluginParameters,
} from './sandbox.js';

export const WASM_PLUGIN_ABI_VERSION = 'pixelogy_plugin_abi_v1' as const;
export const WASM_PAGE_BYTES = 65_536; // 64 KiB standard WebAssembly linear memory page
export const DEFAULT_MAX_WASM_BYTES = 32 * 1024 * 1024; // 32 MiB binary cap
export const MIN_WASM_MAX_MEMORY_MB = WASM_PAGE_BYTES / (1024 * 1024); // 0.0625 MiB = 1 page

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d] as const;
const WASM_VERSION_1 = [0x01, 0x00, 0x00, 0x00] as const;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;

export class PluginWasmError extends PluginSandboxError {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'PluginWasmError';
  }
}

export class PluginWasmImportError extends PluginWasmError {
  public readonly rejectedImports: readonly string[];

  constructor(rejectedImports: readonly string[]) {
    super(
      `WASM plugin declares forbidden ambient host imports [${rejectedImports.join(', ')}]. ` +
        `Pixelogy WASM sandbox is strictly WASI-free (zero filesystem, network, clock, or host function imports; only optional "env.memory" is allowed).`,
    );
    this.name = 'PluginWasmImportError';
    this.rejectedImports = rejectedImports;
  }
}

export class PluginWasmMemoryLimitError extends PluginWasmError {
  public readonly requestedPages: number | null;
  public readonly maxPages: number;

  constructor(message: string, requestedPages: number | null, maxPages: number) {
    super(message);
    this.name = 'PluginWasmMemoryLimitError';
    this.requestedPages = requestedPages;
    this.maxPages = maxPages;
  }
}

export class PluginWasmIntegrityError extends PluginWasmError {
  public readonly expectedSha256: string;
  public readonly actualSha256: string;

  constructor(expectedSha256: string, actualSha256: string) {
    super(
      `WASM binary SHA-256 mismatch: expected ${expectedSha256}, computed ${actualSha256}`,
    );
    this.name = 'PluginWasmIntegrityError';
    this.expectedSha256 = expectedSha256;
    this.actualSha256 = actualSha256;
  }
}

export class PluginWasmAbiError extends PluginWasmError {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'PluginWasmAbiError';
  }
}

export interface WasmSandboxLimits {
  /** Hard cap on WebAssembly.Memory linear memory in MiB (default: 128 MiB). */
  maxMemoryMb?: number;
  /** Hard cap on JSON output byte size (default: 2 MiB). */
  maxOutputBytes?: number;
  /** Hard cap on compiled WASM binary size in bytes (default: 32 MiB). */
  maxWasmBytes?: number;
  /** Execution budget in milliseconds (checked immediately upon synchronous return). */
  timeoutMs?: number;
  /** Optional expected lowercase/uppercase 64-hex SHA-256 pin for wasmBytes. */
  expectedSha256?: string;
}

export interface WasmPluginProvenance {
  readonly pluginId: string;
  readonly pluginVersion: string;
  readonly spdxLicense: PluginResult['provenance']['spdxLicense'];
  readonly executedAt: string;
  readonly runtime: 'wasm-sandbox';
  readonly durationMs: number;
  readonly inputSha256: string;
  readonly inputUnmodified: true;
  readonly parameters: Record<string, unknown>;
  readonly ruoNotice?: string;
  readonly wasmSha256: string;
  readonly abiVersion: typeof WASM_PLUGIN_ABI_VERSION;
}

export type WasmPluginResult = Omit<PluginResult, 'provenance'> & {
  readonly provenance: WasmPluginProvenance;
};

interface ResolvedWasmLimits {
  readonly maxMemoryMb: number;
  readonly maxPages: number;
  readonly maxMemoryBytes: number;
  readonly maxOutputBytes: number;
  readonly maxWasmBytes: number;
  readonly timeoutMs: number;
  readonly expectedSha256?: string;
}

interface ParsedWasmMemoryLimits {
  readonly minPages: number;
  readonly maxPages: number | null;
  readonly hasMax: boolean;
  readonly shared: boolean;
  readonly memory64: boolean;
}

interface ParsedWasmImportedMemory extends ParsedWasmMemoryLimits {
  readonly module: string;
  readonly name: string;
}

interface ParsedWasmBinaryMemoryInfo {
  readonly importedMemories: readonly ParsedWasmImportedMemory[];
  readonly definedMemories: readonly ParsedWasmMemoryLimits[];
}

function validateWasmLimits(limits: WasmSandboxLimits = {}): ResolvedWasmLimits {
  const maxMemoryMb = limits.maxMemoryMb ?? DEFAULT_MAX_MEMORY_MB;
  const maxOutputBytes = limits.maxOutputBytes ?? DEFAULT_MAX_OUTPUT_BYTES;
  const maxWasmBytes = limits.maxWasmBytes ?? DEFAULT_MAX_WASM_BYTES;
  const timeoutMs = limits.timeoutMs ?? DEFAULT_PLUGIN_TIMEOUT_MS;

  if (
    !Number.isFinite(maxMemoryMb) ||
    maxMemoryMb < MIN_WASM_MAX_MEMORY_MB ||
    maxMemoryMb > MAX_MAX_MEMORY_MB
  ) {
    throw new PluginValidationError(
      `maxMemoryMb must be a finite number between ${MIN_WASM_MAX_MEMORY_MB} and ${MAX_MAX_MEMORY_MB}`,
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
    !Number.isFinite(maxWasmBytes) ||
    !Number.isInteger(maxWasmBytes) ||
    maxWasmBytes < 8 ||
    maxWasmBytes > 64 * 1024 * 1024
  ) {
    throw new PluginValidationError(
      'maxWasmBytes must be an integer between 8 and 67108864 bytes',
    );
  }
  if (
    !Number.isFinite(timeoutMs) ||
    timeoutMs < MIN_PLUGIN_TIMEOUT_MS ||
    timeoutMs > MAX_PLUGIN_TIMEOUT_MS
  ) {
    throw new PluginValidationError(
      `timeoutMs must be a finite number between ${MIN_PLUGIN_TIMEOUT_MS} and ${MAX_PLUGIN_TIMEOUT_MS}`,
    );
  }

  let normalizedSha: string | undefined;
  if (limits.expectedSha256 !== undefined) {
    const trimmed = limits.expectedSha256.trim().toLowerCase();
    if (!SHA256_HEX_RE.test(trimmed)) {
      throw new PluginValidationError(
        'expectedSha256 must be a valid 64-character hexadecimal SHA-256 digest',
      );
    }
    normalizedSha = trimmed;
  }

  const maxPages = Math.floor((maxMemoryMb * 1024 * 1024) / WASM_PAGE_BYTES);
  if (maxPages < 1) {
    throw new PluginValidationError('maxMemoryMb must permit at least 1 WebAssembly page (64 KiB)');
  }

  return {
    maxMemoryMb,
    maxPages,
    maxMemoryBytes: maxPages * WASM_PAGE_BYTES,
    maxOutputBytes,
    maxWasmBytes,
    timeoutMs,
    ...(normalizedSha !== undefined ? { expectedSha256: normalizedSha } : {}),
  };
}

function copyWasmBytes(input: Uint8Array | ArrayBuffer): Uint8Array {
  if (input instanceof ArrayBuffer) {
    const copy = new Uint8Array(input.byteLength);
    copy.set(new Uint8Array(input));
    return copy;
  }
  if (input instanceof Uint8Array) {
    const copy = new Uint8Array(input.byteLength);
    copy.set(input);
    return copy;
  }
  throw new PluginValidationError('wasmBytes must be a Uint8Array or ArrayBuffer');
}

/**
 * Deterministic portable SHA-256 hex digest over raw WASM binary bytes.
 * Uses Web Crypto API so it behaves identically in Node 20+ and Browsers.
 */
export async function computeWasmSha256(wasmBytes: Uint8Array | ArrayBuffer): Promise<string> {
  const bytes = copyWasmBytes(wasmBytes);
  const digestBuffer = await globalThis.crypto.subtle.digest('SHA-256', bytes.buffer as ArrayBuffer);
  return Array.from(new Uint8Array(digestBuffer))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

class BinaryCursor {
  public offset = 0;
  private readonly bytes: Uint8Array;
  private readonly limit: number;

  constructor(bytes: Uint8Array, start = 0, limit = bytes.byteLength) {
    this.bytes = bytes;
    this.offset = start;
    this.limit = limit;
  }

  public remaining(): number {
    return this.limit - this.offset;
  }

  public readByte(): number {
    if (this.offset >= this.limit) {
      throw new PluginWasmError('Unexpected end of WASM binary while parsing sections');
    }
    const val = this.bytes[this.offset]!;
    this.offset += 1;
    return val;
  }

  public readU32Leb128(): number {
    let result = 0;
    let shift = 0;
    for (let i = 0; i < 5; i++) {
      const byte = this.readByte();
      result |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) {
        return result >>> 0;
      }
      shift += 7;
    }
    throw new PluginWasmError('Invalid LEB128 u32 integer in WASM binary');
  }

  public readU64Leb128AsSafeNumber(): number {
    let result = 0n;
    let shift = 0n;
    for (let i = 0; i < 10; i++) {
      const byte = this.readByte();
      result |= BigInt(byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) {
        if (result > BigInt(Number.MAX_SAFE_INTEGER)) {
          return Number.MAX_SAFE_INTEGER;
        }
        return Number(result);
      }
      shift += 7n;
    }
    throw new PluginWasmError('Invalid LEB128 u64 integer in WASM binary');
  }

  public readName(): string {
    const len = this.readU32Leb128();
    if (this.offset + len > this.limit) {
      throw new PluginWasmError('Truncated UTF-8 name in WASM binary');
    }
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    return new TextDecoder('utf-8', { fatal: true }).decode(slice);
  }

  public skip(byteCount: number): void {
    if (byteCount < 0 || this.offset + byteCount > this.limit) {
      throw new PluginWasmError('Invalid section length in WASM binary');
    }
    this.offset += byteCount;
  }
}

function readLimits(cursor: BinaryCursor): ParsedWasmMemoryLimits {
  const flags = cursor.readByte();
  const hasMax = (flags & 0x01) !== 0;
  const shared = (flags & 0x02) !== 0;
  const memory64 = (flags & 0x04) !== 0;
  const minPages = memory64 ? cursor.readU64Leb128AsSafeNumber() : cursor.readU32Leb128();
  const maxPages = hasMax
    ? memory64
      ? cursor.readU64Leb128AsSafeNumber()
      : cursor.readU32Leb128()
    : null;
  return { minPages, maxPages, hasMax, shared, memory64 };
}

/**
 * Parses WASM binary Section 2 (Import) and Section 5 (Memory) BEFORE instantiation
 * to guarantee bounded memory declarations and reject unbounded `memory.grow` binaries.
 */
export function inspectWasmBinaryMemoryLimits(wasmBytes: Uint8Array): ParsedWasmBinaryMemoryInfo {
  if (wasmBytes.byteLength < 8) {
    throw new PluginWasmError('WASM binary is shorter than the 8-byte WebAssembly header');
  }
  for (let i = 0; i < 4; i++) {
    if (wasmBytes[i] !== WASM_MAGIC[i]) {
      throw new PluginWasmError('Invalid WASM binary magic header (expected \\0asm)');
    }
  }
  for (let i = 0; i < 4; i++) {
    if (wasmBytes[4 + i] !== WASM_VERSION_1[i]) {
      throw new PluginWasmError('Unsupported WebAssembly binary version (expected version 1)');
    }
  }

  const cursor = new BinaryCursor(wasmBytes, 8, wasmBytes.byteLength);
  const importedMemories: ParsedWasmImportedMemory[] = [];
  const definedMemories: ParsedWasmMemoryLimits[] = [];

  while (cursor.remaining() > 0) {
    const sectionId = cursor.readByte();
    const sectionSize = cursor.readU32Leb128();
    const sectionStart = cursor.offset;
    const sectionEnd = sectionStart + sectionSize;
    if (sectionEnd > wasmBytes.byteLength) {
      throw new PluginWasmError(
        `WASM section ${sectionId} extends beyond binary length (${sectionEnd} > ${wasmBytes.byteLength})`,
      );
    }

    if (sectionId === 2) {
      // Import section
      const sec = new BinaryCursor(wasmBytes, sectionStart, sectionEnd);
      const count = sec.readU32Leb128();
      for (let i = 0; i < count; i++) {
        const modName = sec.readName();
        const fieldName = sec.readName();
        const kind = sec.readByte();
        if (kind === 0x00) {
          // func: typeidx
          sec.readU32Leb128();
        } else if (kind === 0x01) {
          // table: reftype + limits
          sec.readByte();
          readLimits(sec);
        } else if (kind === 0x02) {
          // memory: limits
          const limits = readLimits(sec);
          importedMemories.push({
            module: modName,
            name: fieldName,
            ...limits,
          });
        } else if (kind === 0x03) {
          // global: valtype + mutability
          sec.readByte();
          sec.readByte();
        } else if (kind === 0x04) {
          // tag: attribute + typeidx
          sec.readByte();
          sec.readU32Leb128();
        } else {
          throw new PluginWasmError(`Unsupported WASM import descriptor kind 0x${kind.toString(16)}`);
        }
      }
    } else if (sectionId === 5) {
      // Memory section
      const sec = new BinaryCursor(wasmBytes, sectionStart, sectionEnd);
      const count = sec.readU32Leb128();
      for (let i = 0; i < count; i++) {
        definedMemories.push(readLimits(sec));
      }
    }

    cursor.offset = sectionEnd;
  }

  return { importedMemories, definedMemories };
}

function rangesOverlap(aStart: number, aLen: number, bStart: number, bLen: number): boolean {
  if (aLen === 0 || bLen === 0) return false;
  return aStart < bStart + bLen && bStart < aStart + aLen;
}

function assertBufferRegionInBounds(
  label: string,
  ptr: number,
  byteLength: number,
  totalMemoryBytes: number,
): void {
  if (!Number.isInteger(ptr) || ptr < 0 || ptr > 0xffff_ffff) {
    throw new PluginWasmAbiError(
      `WASM ABI pointer "${label}" is invalid (${String(ptr)})`,
    );
  }
  if (byteLength > 0 && ptr === 0) {
    throw new PluginWasmAbiError(
      `WASM allocator returned null pointer (0) for "${label}" (${byteLength} bytes)`,
    );
  }
  if (ptr + byteLength > totalMemoryBytes) {
    throw new PluginWasmAbiError(
      `WASM ABI region "${label}" [${ptr}..${ptr + byteLength}) exceeds linear memory (${totalMemoryBytes} bytes)`,
    );
  }
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Executes a compiled WebAssembly plugin binary under strict zero-ambient-import isolation
 * (identical behavior in Node 20+ and Browser via standard `WebAssembly.instantiate`):
 *
 * Security & Integrity Guarantees:
 * - Zero ambient host imports: strictly WASI-free (zero filesystem, network, clock, random, or host functions).
 *   Only an empty import object or optional host-bounded `env.memory` is permitted.
 * - Bounded `WebAssembly.Memory` page cap (`maxMemoryMb`): rejects unbounded exported memories and caps
 *   both initial and maximum linear memory pages before instantiation and after execution.
 * - Deterministic SHA-256 pinning of `wasmBytes` (verified against optional `limits.expectedSha256` and
 *   recorded on `result.provenance.wasmSha256`).
 * - Raw buffer immutability (`Display != Quant`): raw pixel bytes are copied into isolated linear memory,
 *   host buffer SHA-256 is verified pre/post execution, and local-copy mutations are detected and flagged.
 * - ABI Contract (`pixelogy_plugin_abi_v1`):
 *   - Export `memory` (or import `env.memory`)
 *   - Export `pixelogy_alloc(byteLength: i32): i32`
 *   - Export `pixelogy_plugin_abi_v1(rawPtr: i32, rawByteLen: i32, paramsPtr: i32, paramsByteLen: i32, outLenPtr: i32): i32`
 *   - Optional export `pixelogy_abi_version(): i32` (must return `1` if exported)
 *   - Optional export `pixelogy_dealloc(ptr: i32, byteLength: i32): void`
 */
export async function executeWasmPlugin(
  wasmBytes: Uint8Array | ArrayBuffer,
  manifest: PixelogyPluginManifestInput,
  rawPlane: RawPlaneView,
  params: Record<string, unknown> = {},
  limits: WasmSandboxLimits = {},
): Promise<WasmPluginResult> {
  const resolvedLimits = validateWasmLimits(limits);
  const parsedManifest = assertValidPluginManifest(manifest);
  RawPlaneViewSchema.parse(rawPlane);
  validatePlaneAgainstContract(parsedManifest, rawPlane);
  const validatedParams = validatePluginParameters(parsedManifest, params);

  const bytesCopy = copyWasmBytes(wasmBytes);
  if (bytesCopy.byteLength === 0) {
    throw new PluginWasmError('WASM binary must not be empty');
  }
  if (bytesCopy.byteLength > resolvedLimits.maxWasmBytes) {
    throw new PluginWasmError(
      `WASM binary size (${bytesCopy.byteLength} bytes) exceeds limit (${resolvedLimits.maxWasmBytes} bytes)`,
    );
  }

  // Deterministic SHA-256 pin before any compilation or instantiation
  const wasmSha256 = await computeWasmSha256(bytesCopy);
  if (
    resolvedLimits.expectedSha256 !== undefined &&
    wasmSha256 !== resolvedLimits.expectedSha256
  ) {
    throw new PluginWasmIntegrityError(resolvedLimits.expectedSha256, wasmSha256);
  }

  // Pre-instantiation binary inspection of linear memory limits (blocks unbounded memory.grow)
  const binaryMemInfo = inspectWasmBinaryMemoryLimits(bytesCopy);

  if (binaryMemInfo.definedMemories.length > 1) {
    throw new PluginWasmMemoryLimitError(
      `WASM plugin declares ${binaryMemInfo.definedMemories.length} linear memories; at most 1 is permitted`,
      null,
      resolvedLimits.maxPages,
    );
  }

  for (const mem of binaryMemInfo.definedMemories) {
    if (mem.shared) {
      throw new PluginWasmMemoryLimitError(
        'Shared WebAssembly.Memory is forbidden in deterministic sandboxed plugins',
        mem.minPages,
        resolvedLimits.maxPages,
      );
    }
    if (!mem.hasMax || mem.maxPages === null) {
      throw new PluginWasmMemoryLimitError(
        `WASM plugin declares unbounded exported linear memory (min=${mem.minPages} pages, no maximum). ` +
          `Exported linear memory must declare an explicit maximum <= ${resolvedLimits.maxPages} pages (${resolvedLimits.maxMemoryMb} MiB), or import host-bounded "env.memory".`,
        mem.minPages,
        resolvedLimits.maxPages,
      );
    }
    if (mem.minPages > resolvedLimits.maxPages || mem.maxPages > resolvedLimits.maxPages) {
      throw new PluginWasmMemoryLimitError(
        `WASM plugin linear memory limits (min=${mem.minPages}, max=${mem.maxPages} pages) exceed maxMemoryMb cap (${resolvedLimits.maxPages} pages / ${resolvedLimits.maxMemoryMb} MiB)`,
        Math.max(mem.minPages, mem.maxPages),
        resolvedLimits.maxPages,
      );
    }
  }

  // Compile module and verify ZERO ambient host imports via standard WebAssembly.Module.imports
  let compiledModule: WebAssembly.Module;
  try {
    compiledModule = await WebAssembly.compile(bytesCopy.buffer as ArrayBuffer);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new PluginWasmError(`Failed to compile WASM plugin binary: ${msg}`, { cause: err });
  }

  const declaredImports = WebAssembly.Module.imports(compiledModule);
  const rejectedImports: string[] = [];
  let wantsHostMemory = false;

  for (const imp of declaredImports) {
    if (imp.kind === 'memory' && imp.module === 'env' && imp.name === 'memory' && !wantsHostMemory) {
      wantsHostMemory = true;
    } else {
      rejectedImports.push(`${imp.module}.${imp.name} (${imp.kind})`);
    }
  }

  if (rejectedImports.length > 0) {
    throw new PluginWasmImportError(rejectedImports);
  }

  // Prepare raw plane snapshot & ABI params payload before instantiating
  const preHash = await computeRawPlaneSha256Async(rawPlane);
  const hostRawSlice = new Uint8Array(
    rawPlane.data.buffer,
    rawPlane.data.byteOffset,
    rawPlane.data.byteLength,
  );
  const rawBytesCopy = new Uint8Array(hostRawSlice.byteLength);
  rawBytesCopy.set(hostRawSlice);

  const abiParamsEnvelope = {
    abi: WASM_PLUGIN_ABI_VERSION,
    plane: {
      width: rawPlane.width,
      height: rawPlane.height,
      dtype: rawPlane.dtype,
      bitDepth: rawPlane.bitDepth,
      ...(rawPlane.pixelSizeUm !== undefined ? { pixelSizeUm: rawPlane.pixelSizeUm } : {}),
      ...(rawPlane.channelName !== undefined ? { channelName: rawPlane.channelName } : {}),
      ...(rawPlane.channelIndex !== undefined ? { channelIndex: rawPlane.channelIndex } : {}),
      ...(rawPlane.zIndex !== undefined ? { zIndex: rawPlane.zIndex } : {}),
      ...(rawPlane.tIndex !== undefined ? { tIndex: rawPlane.tIndex } : {}),
      ...(rawPlane.metadata !== undefined ? { metadata: rawPlane.metadata } : {}),
    },
    params: validatedParams,
  };
  const paramsBytes = new TextEncoder().encode(JSON.stringify(abiParamsEnvelope));

  let hostMemory: WebAssembly.Memory | undefined;
  let importObject: WebAssembly.Imports;

  if (wantsHostMemory) {
    const importedMem = binaryMemInfo.importedMemories.find(
      (m) => m.module === 'env' && m.name === 'memory',
    );
    if (importedMem?.shared) {
      throw new PluginWasmMemoryLimitError(
        'Shared imported WebAssembly.Memory is forbidden in deterministic sandboxed plugins',
        importedMem.minPages,
        resolvedLimits.maxPages,
      );
    }
    const minDeclaredPages = importedMem?.minPages ?? 1;
    if (minDeclaredPages > resolvedLimits.maxPages) {
      throw new PluginWasmMemoryLimitError(
        `WASM plugin imported memory minimum (${minDeclaredPages} pages) exceeds maxMemoryMb cap (${resolvedLimits.maxPages} pages / ${resolvedLimits.maxMemoryMb} MiB)`,
        minDeclaredPages,
        resolvedLimits.maxPages,
      );
    }
    const requiredDataPages = Math.ceil(
      (rawBytesCopy.byteLength + paramsBytes.byteLength + 8192) / WASM_PAGE_BYTES,
    );
    const initialPages = Math.max(minDeclaredPages, requiredDataPages);
    const maxAllowedPages =
      importedMem?.hasMax && importedMem.maxPages !== null
        ? Math.min(resolvedLimits.maxPages, importedMem.maxPages)
        : resolvedLimits.maxPages;

    if (initialPages > maxAllowedPages) {
      throw new PluginWasmMemoryLimitError(
        `WASM plugin input buffers require ${initialPages} pages, exceeding maxMemoryMb cap (${maxAllowedPages} pages)`,
        initialPages,
        maxAllowedPages,
      );
    }

    hostMemory = new WebAssembly.Memory({
      initial: initialPages,
      maximum: maxAllowedPages,
    });
    importObject = {
      env: {
        memory: hostMemory,
      },
    };
  } else {
    importObject = Object.create(null) as WebAssembly.Imports;
  }

  let instance: WebAssembly.Instance;
  try {
    instance = await WebAssembly.instantiate(compiledModule, importObject);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new PluginWasmError(`Failed to instantiate WASM plugin module: ${msg}`, { cause: err });
  }

  const exportsObj = instance.exports;
  const exportedMemory =
    exportsObj.memory instanceof WebAssembly.Memory ? exportsObj.memory : undefined;
  const memory = hostMemory ?? exportedMemory;

  if (!memory) {
    throw new PluginWasmAbiError(
      'WASM plugin must export linear "memory" or import bounded "env.memory"',
    );
  }

  if (memory.buffer.byteLength > resolvedLimits.maxMemoryBytes) {
    throw new PluginWasmMemoryLimitError(
      `WASM linear memory (${memory.buffer.byteLength} bytes) exceeds maxMemoryMb cap (${resolvedLimits.maxMemoryBytes} bytes)`,
      Math.ceil(memory.buffer.byteLength / WASM_PAGE_BYTES),
      resolvedLimits.maxPages,
    );
  }

  if (typeof exportsObj.pixelogy_abi_version === 'function') {
    const abiVer = Number((exportsObj.pixelogy_abi_version as () => number)());
    if (abiVer !== 1) {
      throw new PluginWasmAbiError(
        `Unsupported WASM plugin ABI version ${abiVer} (expected 1 for ${WASM_PLUGIN_ABI_VERSION})`,
      );
    }
  }

  const allocFn = exportsObj.pixelogy_alloc;
  if (typeof allocFn !== 'function') {
    throw new PluginWasmAbiError(
      `WASM plugin is missing required export "pixelogy_alloc(byteLength: i32) -> i32" (${WASM_PLUGIN_ABI_VERSION})`,
    );
  }

  const entryFn = exportsObj[WASM_PLUGIN_ABI_VERSION];
  if (typeof entryFn !== 'function') {
    throw new PluginWasmAbiError(
      `WASM plugin is missing required export "${WASM_PLUGIN_ABI_VERSION}(rawPtr, rawByteLen, paramsPtr, paramsByteLen, outLenPtr) -> outPtr"`,
    );
  }

  const deallocFn =
    typeof exportsObj.pixelogy_dealloc === 'function'
      ? (exportsObj.pixelogy_dealloc as (ptr: number, byteLen: number) => void)
      : undefined;

  const wasmAlloc = allocFn as (byteLen: number) => number;
  const wasmEntry = entryFn as (
    rawPtr: number,
    rawByteLen: number,
    paramsPtr: number,
    paramsByteLen: number,
    outLenPtr: number,
  ) => number;

  const startMs = globalThis.performance.now();
  let rawPtr = 0;
  let paramsPtr = 0;
  let outLenPtr = 0;
  let outPtr = 0;
  let outLen = 0;
  let parsedRawOutput: unknown;
  let localCopyMutated = false;

  try {
    // 1. Allocate and copy raw pixel bytes into isolated linear memory
    rawPtr = wasmAlloc(rawBytesCopy.byteLength) >>> 0;
    if (memory.buffer.byteLength > resolvedLimits.maxMemoryBytes) {
      throw new PluginWasmMemoryLimitError(
        `WASM linear memory grew past maxMemoryMb cap during raw buffer allocation`,
        Math.ceil(memory.buffer.byteLength / WASM_PAGE_BYTES),
        resolvedLimits.maxPages,
      );
    }
    assertBufferRegionInBounds('rawPtr', rawPtr, rawBytesCopy.byteLength, memory.buffer.byteLength);
    new Uint8Array(memory.buffer, rawPtr, rawBytesCopy.byteLength).set(rawBytesCopy);

    // 2. Allocate and write JSON params + plane context payload
    paramsPtr = wasmAlloc(paramsBytes.byteLength) >>> 0;
    if (memory.buffer.byteLength > resolvedLimits.maxMemoryBytes) {
      throw new PluginWasmMemoryLimitError(
        `WASM linear memory grew past maxMemoryMb cap during params allocation`,
        Math.ceil(memory.buffer.byteLength / WASM_PAGE_BYTES),
        resolvedLimits.maxPages,
      );
    }
    assertBufferRegionInBounds('paramsPtr', paramsPtr, paramsBytes.byteLength, memory.buffer.byteLength);
    if (rangesOverlap(rawPtr, rawBytesCopy.byteLength, paramsPtr, paramsBytes.byteLength)) {
      throw new PluginWasmAbiError(
        'WASM allocator returned overlapping linear memory regions for rawPtr and paramsPtr',
      );
    }
    new Uint8Array(memory.buffer, paramsPtr, paramsBytes.byteLength).set(paramsBytes);

    // 3. Allocate 4-byte outLenPtr slot
    outLenPtr = wasmAlloc(4) >>> 0;
    if (memory.buffer.byteLength > resolvedLimits.maxMemoryBytes) {
      throw new PluginWasmMemoryLimitError(
        `WASM linear memory grew past maxMemoryMb cap during outLenPtr allocation`,
        Math.ceil(memory.buffer.byteLength / WASM_PAGE_BYTES),
        resolvedLimits.maxPages,
      );
    }
    assertBufferRegionInBounds('outLenPtr', outLenPtr, 4, memory.buffer.byteLength);
    if (
      rangesOverlap(rawPtr, rawBytesCopy.byteLength, outLenPtr, 4) ||
      rangesOverlap(paramsPtr, paramsBytes.byteLength, outLenPtr, 4)
    ) {
      throw new PluginWasmAbiError(
        'WASM allocator returned overlapping linear memory region for outLenPtr',
      );
    }
    new DataView(memory.buffer).setUint32(outLenPtr, 0, true);

    // 4. Invoke pixelogy_plugin_abi_v1 entrypoint
    let rawReturnPtr: number;
    try {
      rawReturnPtr = wasmEntry(
        rawPtr,
        rawBytesCopy.byteLength,
        paramsPtr,
        paramsBytes.byteLength,
        outLenPtr,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new PluginWasmError(`WASM plugin trapped during execution: ${msg}`, { cause: err });
    }

    const elapsedMs = globalThis.performance.now() - startMs;
    if (memory.buffer.byteLength > resolvedLimits.maxMemoryBytes) {
      throw new PluginWasmMemoryLimitError(
        `WASM linear memory (${memory.buffer.byteLength} bytes) exceeded maxMemoryMb cap (${resolvedLimits.maxMemoryBytes} bytes) during execution`,
        Math.ceil(memory.buffer.byteLength / WASM_PAGE_BYTES),
        resolvedLimits.maxPages,
      );
    }
    if (elapsedMs > resolvedLimits.timeoutMs) {
      throw new PluginTimeoutError(resolvedLimits.timeoutMs);
    }

    if (typeof rawReturnPtr !== 'number' || !Number.isInteger(rawReturnPtr) || rawReturnPtr <= 0) {
      throw new PluginWasmAbiError(
        `WASM entrypoint "${WASM_PLUGIN_ABI_VERSION}" returned invalid output pointer (${String(rawReturnPtr)})`,
      );
    }

    outPtr = rawReturnPtr >>> 0;
    outLen = new DataView(memory.buffer).getUint32(outLenPtr, true);

    if (outLen === 0) {
      throw new PluginWasmAbiError(
        `WASM entrypoint "${WASM_PLUGIN_ABI_VERSION}" wrote zero output byte length to outLenPtr`,
      );
    }
    if (outLen > resolvedLimits.maxOutputBytes) {
      throw new PluginOutputLimitError(outLen, resolvedLimits.maxOutputBytes);
    }
    assertBufferRegionInBounds('outPtr', outPtr, outLen, memory.buffer.byteLength);

    // 5. Check whether the WASM module mutated its isolated linear-memory copy of raw pixels
    const postLinearRaw = new Uint8Array(memory.buffer, rawPtr, rawBytesCopy.byteLength);
    localCopyMutated = !bytesEqual(postLinearRaw, rawBytesCopy);

    // 6. Decode and parse JSON PluginOutput
    const outBytes = new Uint8Array(memory.buffer.slice(outPtr, outPtr + outLen));
    let outText: string;
    try {
      outText = new TextDecoder('utf-8', { fatal: true }).decode(outBytes);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new PluginWasmAbiError(`WASM plugin output is not valid UTF-8: ${msg}`, { cause: err });
    }

    try {
      parsedRawOutput = JSON.parse(outText) as unknown;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new PluginWasmAbiError(`WASM plugin output is not valid JSON: ${msg}`, { cause: err });
    }
  } finally {
    if (deallocFn) {
      try {
        if (outPtr > 0 && outLen > 0) deallocFn(outPtr, outLen);
        if (outLenPtr > 0) deallocFn(outLenPtr, 4);
        if (paramsPtr > 0 && paramsBytes.byteLength > 0) deallocFn(paramsPtr, paramsBytes.byteLength);
        if (rawPtr > 0 && rawBytesCopy.byteLength > 0) deallocFn(rawPtr, rawBytesCopy.byteLength);
      } catch {
        // Ignore cleanup traps on optional deallocator
      }
    }
  }

  const durationMs = globalThis.performance.now() - startMs;

  // 7. Verify host raw pixel buffer remained 100% untouched (Display != Quant firewall)
  const postHash = await computeRawPlaneSha256Async(rawPlane);
  if (postHash !== preHash) {
    throw new PluginImmutabilityError();
  }

  // 8. Strictly validate PluginOutput & seal provenance with deterministic wasmSha256 pin
  const parsedOutput = PluginOutputSchema.safeParse(parsedRawOutput);
  if (!parsedOutput.success) {
    const issues = parsedOutput.error.issues.map((i) => {
      const p = i.path.length > 0 ? `${i.path.join('.')}: ` : '';
      return `${p}${i.message}`;
    });
    throw new PluginValidationError(
      `WASM plugin "${parsedManifest.id}" returned invalid PluginOutput: ${issues.join('; ')}`,
      issues,
    );
  }

  const warnings = [...parsedOutput.data.warnings];
  if (localCopyMutated) {
    warnings.push(LOCAL_COPY_MUTATED_WARNING);
  }

  const assembled = {
    metrics: parsedOutput.data.metrics,
    tables: parsedOutput.data.tables,
    overlays: parsedOutput.data.overlays,
    warnings,
    provenance: {
      pluginId: parsedManifest.id,
      pluginVersion: parsedManifest.version,
      spdxLicense: parsedManifest.spdxLicense,
      executedAt: new Date().toISOString(),
      runtime: 'wasm-sandbox' as const,
      durationMs: Math.max(0, Number(durationMs.toFixed(3))),
      inputSha256: preHash,
      inputUnmodified: true as const,
      parameters: validatedParams,
      ...(parsedManifest.ruoNotice !== undefined ? { ruoNotice: parsedManifest.ruoNotice } : {}),
      wasmSha256,
      abiVersion: WASM_PLUGIN_ABI_VERSION,
    },
  };

  const finalSerializedBytes = new TextEncoder().encode(JSON.stringify(assembled)).byteLength;
  if (finalSerializedBytes > resolvedLimits.maxOutputBytes) {
    throw new PluginOutputLimitError(finalSerializedBytes, resolvedLimits.maxOutputBytes);
  }

  return PluginResultSchema.parse(assembled) as WasmPluginResult;
}
