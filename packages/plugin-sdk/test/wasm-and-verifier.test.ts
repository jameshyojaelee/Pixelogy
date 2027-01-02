import { describe, expect, it } from 'vitest';
import {
  LOCAL_COPY_MUTATED_WARNING,
  PHANTOM_CERTIFICATE_SCHEMA_VERSION,
  PluginOutputLimitError,
  PluginResultSchema,
  PluginValidationError,
  PluginVerificationCertificateSchema,
  PluginWasmAbiError,
  PluginWasmImportError,
  PluginWasmIntegrityError,
  PluginWasmMemoryLimitError,
  WASM_PLUGIN_ABI_VERSION,
  computeRawPlaneSha256,
  computeWasmSha256,
  definePixelogyPlugin,
  executeWasmPlugin,
  inspectWasmBinaryMemoryLimits,
  lineGradientProfilePlugin,
  radialIntensityProfilePlugin,
  verifyPluginCertificateSignature,
  verifyPluginOnPhantoms,
  type PixelogyPluginManifestInput,
  type RawPlaneView,
} from '@pixelogy/plugin-sdk';

// ---------------------------------------------------------------------------
// Minimal Hand-Assembled WebAssembly Core 1.0 Binary Encoder (zero external tools)
// ---------------------------------------------------------------------------

const VAL_I32 = 0x7f;
const VAL_F64 = 0x7c;

function uleb128(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    out.push(byte);
  } while (v !== 0);
  return out;
}

function sleb128(value: number): number[] {
  const out: number[] = [];
  let v = value | 0;
  let more = true;
  while (more) {
    let byte = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
  return out;
}

function f64Bytes(value: number): number[] {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, value, true);
  return Array.from(new Uint8Array(buf));
}

function asciiBytes(str: string): number[] {
  return Array.from(new TextEncoder().encode(str));
}

function wasmName(str: string): number[] {
  const bytes = asciiBytes(str);
  return [...uleb128(bytes.length), ...bytes];
}

function wasmSection(id: number, payload: number[]): number[] {
  return [id, ...uleb128(payload.length), ...payload];
}

function wasmVec(items: number[][]): number[] {
  return [...uleb128(items.length), ...items.flat()];
}

function wasmFuncBody(locals: Array<[number, number]>, instrs: number[]): number[] {
  const localDecls = wasmVec(locals.map(([count, type]) => [...uleb128(count), type]));
  const body = [...localDecls, ...instrs, 0x0b];
  return [...uleb128(body.length), ...body];
}

const i32Const = (v: number): number[] => [0x41, ...sleb128(v)];
const f64Const = (v: number): number[] => [0x44, ...f64Bytes(v)];
const localGet = (idx: number): number[] => [0x20, ...uleb128(idx)];
const localSet = (idx: number): number[] => [0x21, ...uleb128(idx)];
const localTee = (idx: number): number[] => [0x22, ...uleb128(idx)];
const globalGet = (idx: number): number[] => [0x23, ...uleb128(idx)];
const globalSet = (idx: number): number[] => [0x24, ...uleb128(idx)];
const callFn = (idx: number): number[] => [0x10, ...uleb128(idx)];

interface QuantitativeWasmOptions {
  importHostMemory?: boolean;
  exportedMinPages?: number;
  exportedMaxPages?: number | null; // null = unbounded (no max flag)
  mutateRawCopy?: boolean;
  attemptOverGrowPages?: number;
  extraImports?: Array<{
    module: string;
    name: string;
    kind: 'func' | 'global' | 'table';
  }>;
  omitEntrypoint?: boolean;
  badAbiVersion?: number;
}

/**
 * Hand-assembles a genuine, spec-compliant WebAssembly binary implementing
 * `pixelogy_plugin_abi_v1`:
 * - Loops over raw `float32` pixels in linear memory at `[rawPtr .. rawPtr + rawByteLen)`
 * - Computes pixelCount, signalPixels (v > min + 25), meanIntensity, excessIntensity
 * - Scans JSON params at `[paramsPtr .. paramsPtr + paramsByteLen)` for `"pixelSizeUm":`
 *   and computes physically calibrated `signalAreaUm2` and `equivRadiusUm`
 * - Formats and returns a valid JSON `PluginOutput` buffer + byte length via `outLenPtr`
 */
function buildQuantitativeWasmBinary(opts: QuantitativeWasmOptions = {}): Uint8Array {
  const importHostMemory = opts.importHostMemory ?? false;
  const exportedMinPages = opts.exportedMinPages ?? 2;
  const exportedMaxPages = opts.exportedMaxPages === undefined ? 16 : opts.exportedMaxPages;
  const mutateRawCopy = opts.mutateRawCopy ?? false;
  const attemptOverGrowPages = opts.attemptOverGrowPages ?? 0;
  const extraImports = opts.extraImports ?? [];
  const omitEntrypoint = opts.omitEntrypoint ?? false;
  const badAbiVersion = opts.badAbiVersion;

  // Static ASCII string table placed in linear memory via Data section
  const STR_KEY_UM = '"pixelSizeUm":'; // offset 0
  const STR_JSON_0 = '{"metrics":{"pixelCount":'; // offset 64
  const STR_JSON_1 = ',"signalPixels":'; // offset 128
  const STR_JSON_2 = ',"meanIntensity":'; // offset 192
  const STR_JSON_3 = ',"excessIntensity":'; // offset 256
  const STR_JSON_4 = ',"signalAreaUm2":'; // offset 320
  const STR_JSON_5 = ',"equivRadiusUm":'; // offset 384
  const STR_JSON_6 = '},"tables":[],"overlays":[],"warnings":[]}'; // offset 448

  // Function types:
  // 0: () -> i32                          (pixelogy_abi_version, also used for hostile func import)
  // 1: (i32) -> i32                       (pixelogy_alloc)
  // 2: (i32, i32, i32) -> i32             (append_bytes)
  // 3: (i32, i32) -> i32                  (append_u32)
  // 4: (i32, f64) -> i32                  (append_fixed3)
  // 5: (i32, i32) -> f64                  (parse_pixel_size_um)
  // 6: (i32, i32, i32, i32, i32) -> i32   (pixelogy_plugin_abi_v1)
  const typeSection = wasmSection(
    1,
    wasmVec([
      [0x60, 0x00, 0x01, VAL_I32],
      [0x60, 0x01, VAL_I32, 0x01, VAL_I32],
      [0x60, 0x03, VAL_I32, VAL_I32, VAL_I32, 0x01, VAL_I32],
      [0x60, 0x02, VAL_I32, VAL_I32, 0x01, VAL_I32],
      [0x60, 0x02, VAL_I32, VAL_F64, 0x01, VAL_I32],
      [0x60, 0x02, VAL_I32, VAL_I32, 0x01, VAL_F64],
      [0x60, 0x05, VAL_I32, VAL_I32, VAL_I32, VAL_I32, VAL_I32, 0x01, VAL_I32],
    ]),
  );

  // Import section (section 2)
  const importEntries: number[][] = [];
  let importedFuncCount = 0;
  let importedGlobalCount = 0;

  if (importHostMemory) {
    // env.memory with min=1, no max (host enforces bounded WebAssembly.Memory)
    importEntries.push([...wasmName('env'), ...wasmName('memory'), 0x02, 0x00, ...uleb128(1)]);
  }
  for (const imp of extraImports) {
    if (imp.kind === 'func') {
      importEntries.push([...wasmName(imp.module), ...wasmName(imp.name), 0x00, ...uleb128(0)]);
      importedFuncCount += 1;
    } else if (imp.kind === 'global') {
      importEntries.push([...wasmName(imp.module), ...wasmName(imp.name), 0x03, VAL_I32, 0x00]);
      importedGlobalCount += 1;
    } else if (imp.kind === 'table') {
      importEntries.push([
        ...wasmName(imp.module),
        ...wasmName(imp.name),
        0x01,
        0x70, // funcref
        0x00,
        ...uleb128(1),
      ]);
    }
  }

  const GLOBAL_HEAP = importedGlobalCount;

  const importSection = importEntries.length > 0 ? wasmSection(2, wasmVec(importEntries)) : [];

  // Defined function indices (shifted by importedFuncCount)
  const FN_ABI_VERSION = importedFuncCount + 0;
  const FN_ALLOC = importedFuncCount + 1;
  const FN_APPEND_BYTES = importedFuncCount + 2;
  const FN_APPEND_U32 = importedFuncCount + 3;
  const FN_APPEND_FIXED3 = importedFuncCount + 4;
  const FN_PARSE_UM = importedFuncCount + 5;
  const FN_ENTRY = importedFuncCount + 6;

  // Function section (section 3)
  const funcSection = wasmSection(
    3,
    wasmVec([
      uleb128(0),
      uleb128(1),
      uleb128(2),
      uleb128(3),
      uleb128(4),
      uleb128(5),
      uleb128(6),
    ]),
  );

  // Memory section (section 5) — omitted when importing env.memory
  const memorySection = importHostMemory
    ? []
    : wasmSection(
        5,
        wasmVec([
          exportedMaxPages === null
            ? [0x00, ...uleb128(exportedMinPages)]
            : [0x01, ...uleb128(exportedMinPages), ...uleb128(exportedMaxPages)],
        ]),
      );

  // Global section (section 6): mutable i32 $heap initialized to 4096
  const globalSection = wasmSection(
    6,
    wasmVec([[VAL_I32, 0x01, ...i32Const(4096), 0x0b]]),
  );

  // Export section (section 7)
  const exportEntries: number[][] = [];
  if (!importHostMemory) {
    exportEntries.push([...wasmName('memory'), 0x02, ...uleb128(0)]);
  }
  exportEntries.push([...wasmName('pixelogy_abi_version'), 0x00, ...uleb128(FN_ABI_VERSION)]);
  exportEntries.push([...wasmName('pixelogy_alloc'), 0x00, ...uleb128(FN_ALLOC)]);
  if (!omitEntrypoint) {
    exportEntries.push([...wasmName(WASM_PLUGIN_ABI_VERSION), 0x00, ...uleb128(FN_ENTRY)]);
  }
  const exportSection = wasmSection(7, wasmVec(exportEntries));

  // Body 0: pixelogy_abi_version() -> i32
  const bodyAbiVersion = wasmFuncBody([], [...i32Const(badAbiVersion ?? 1)]);

  // Body 1: pixelogy_alloc(len: i32) -> i32
  // locals: 0=len, 1=ptr, 2=aligned, 3=nextEnd, 4=curBytes, 5=neededPages
  const bodyAlloc = wasmFuncBody(
    [[5, VAL_I32]],
    [
      // ptr = $heap
      ...globalGet(GLOBAL_HEAP),
      ...localSet(1),
      // aligned = (len + 7) & ~7  (ensure at least 8 bytes for non-empty hygiene)
      ...localGet(0),
      ...i32Const(7),
      0x6a, // i32.add
      ...i32Const(-8),
      0x71, // i32.and
      ...localTee(2),
      // nextEnd = ptr + aligned
      ...localGet(1),
      0x6a, // i32.add
      ...localSet(3),
      // curBytes = memory.size(0) << 16
      0x3f,
      0x00, // memory.size 0
      ...i32Const(16),
      0x74, // i32.shl
      ...localSet(4),
      // if (nextEnd > curBytes) grow memory
      ...localGet(3),
      ...localGet(4),
      0x4b, // i32.gt_u
      0x04,
      0x40, // if (void)
      ...localGet(3),
      ...localGet(4),
      0x6b, // i32.sub
      ...i32Const(65535),
      0x6a, // i32.add
      ...i32Const(16),
      0x76, // i32.shr_u
      0x40,
      0x00, // memory.grow 0
      ...i32Const(-1),
      0x46, // i32.eq
      0x04,
      0x40, // if grow failed -> return 0
      ...i32Const(0),
      0x0f, // return
      0x0b, // end if
      0x0b, // end if
      // $heap = nextEnd; return ptr
      ...localGet(3),
      ...globalSet(GLOBAL_HEAP),
      ...localGet(1),
    ],
  );

  // Body 2: append_bytes(dst: i32, src: i32, len: i32) -> i32
  // locals: 0=dst, 1=src, 2=len, 3=i
  const bodyAppendBytes = wasmFuncBody(
    [[1, VAL_I32]],
    [
      ...i32Const(0),
      ...localSet(3),
      0x02,
      0x40, // block
      0x03,
      0x40, // loop
      ...localGet(3),
      ...localGet(2),
      0x4f, // i32.ge_u
      0x0d,
      0x01, // br_if 1 (break)
      // mem[dst + i] = mem[src + i]
      ...localGet(0),
      ...localGet(3),
      0x6a,
      ...localGet(1),
      ...localGet(3),
      0x6a,
      0x2d,
      0x00,
      0x00, // i32.load8_u
      0x3a,
      0x00,
      0x00, // i32.store8
      // i += 1
      ...localGet(3),
      ...i32Const(1),
      0x6a,
      ...localSet(3),
      0x0c,
      0x00, // br 0 (continue)
      0x0b, // end loop
      0x0b, // end block
      ...localGet(0),
      ...localGet(2),
      0x6a, // return dst + len
    ],
  );

  // Body 3: append_u32(dst: i32, val: i32) -> i32
  // Writes digits in reverse into scratch buffer at 1024, then copies forward to dst.
  // locals: 0=dst, 1=val, 2=count, 3=digit
  const bodyAppendU32 = wasmFuncBody(
    [[2, VAL_I32]],
    [
      // if (val === 0) { mem[dst] = '0'; return dst + 1; }
      ...localGet(1),
      0x45, // i32.eqz
      0x04,
      0x40,
      ...localGet(0),
      ...i32Const(48),
      0x3a,
      0x00,
      0x00,
      ...localGet(0),
      ...i32Const(1),
      0x6a,
      0x0f, // return
      0x0b,
      // count = 0; while (val > 0) { mem[1024 + count] = 48 + (val % 10); val /= 10; count++; }
      ...i32Const(0),
      ...localSet(2),
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(1),
      0x45, // i32.eqz
      0x0d,
      0x01,
      ...i32Const(1024),
      ...localGet(2),
      0x6a,
      ...localGet(1),
      ...i32Const(10),
      0x70, // i32.rem_u
      ...i32Const(48),
      0x6a,
      0x3a,
      0x00,
      0x00,
      ...localGet(1),
      ...i32Const(10),
      0x6e, // i32.div_u
      ...localSet(1),
      ...localGet(2),
      ...i32Const(1),
      0x6a,
      ...localSet(2),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      // while (count > 0) { count--; mem[dst] = mem[1024 + count]; dst++; }
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(2),
      0x45,
      0x0d,
      0x01,
      ...localGet(2),
      ...i32Const(1),
      0x6b,
      ...localSet(2),
      ...localGet(0),
      ...i32Const(1024),
      ...localGet(2),
      0x6a,
      0x2d,
      0x00,
      0x00,
      0x3a,
      0x00,
      0x00,
      ...localGet(0),
      ...i32Const(1),
      0x6a,
      ...localSet(0),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      ...localGet(0),
    ],
  );

  // Body 4: append_fixed3(dst: i32, val: f64) -> i32
  // Formats non-negative f64 as `<intPart>.<3-digit frac>`
  // locals: 0=dst, 1=val(f64), 2=scaled(i32), 3=intPart(i32), 4=fracPart(i32)
  const bodyAppendFixed3 = wasmFuncBody(
    [[3, VAL_I32]],
    [
      // clamp val < 0 to 0
      ...localGet(1),
      ...f64Const(0),
      0x63, // f64.lt
      0x04,
      0x40,
      ...f64Const(0),
      ...localSet(1),
      0x0b,
      // scaled = i32.trunc_f64_u(val * 1000.0 + 0.5)
      ...localGet(1),
      ...f64Const(1000.0),
      0xa2, // f64.mul
      ...f64Const(0.5),
      0xa0, // f64.add
      0xab, // i32.trunc_f64_u
      ...localTee(2),
      ...i32Const(1000),
      0x6e, // i32.div_u
      ...localSet(3),
      ...localGet(2),
      ...i32Const(1000),
      0x70, // i32.rem_u
      ...localSet(4),
      // dst = append_u32(dst, intPart)
      ...localGet(0),
      ...localGet(3),
      ...callFn(FN_APPEND_U32),
      ...localSet(0),
      // write '.'
      ...localGet(0),
      ...i32Const(46),
      0x3a,
      0x00,
      0x00,
      // write 3 frac digits: frac/100, (frac/10)%10, frac%10
      ...localGet(0),
      ...i32Const(1),
      0x6a,
      ...localGet(4),
      ...i32Const(100),
      0x6e,
      ...i32Const(48),
      0x6a,
      0x3a,
      0x00,
      0x00,
      ...localGet(0),
      ...i32Const(2),
      0x6a,
      ...localGet(4),
      ...i32Const(10),
      0x6e,
      ...i32Const(10),
      0x70,
      ...i32Const(48),
      0x6a,
      0x3a,
      0x00,
      0x00,
      ...localGet(0),
      ...i32Const(3),
      0x6a,
      ...localGet(4),
      ...i32Const(10),
      0x70,
      ...i32Const(48),
      0x6a,
      0x3a,
      0x00,
      0x00,
      ...localGet(0),
      ...i32Const(4),
      0x6a,
    ],
  );

  // Body 5: parse_pixel_size_um(paramsPtr: i32, paramsLen: i32) -> f64
  // Scans for ASCII `"pixelSizeUm":` (at mem[0..14]) and parses positive float, else returns 1.0
  // locals: 0=paramsPtr, 1=paramsLen, 2=i, 3=j, 4=matched, 5=ch, 6=inFrac, 7=acc(f64), 8=div(f64)
  const keyLen = STR_KEY_UM.length;
  const bodyParseUm = wasmFuncBody(
    [
      [5, VAL_I32],
      [2, VAL_F64],
    ],
    [
      ...i32Const(0),
      ...localSet(2),
      0x02,
      0x40, // outer block
      0x03,
      0x40, // outer loop over i
      // if (i + keyLen >= paramsLen) break
      ...localGet(2),
      ...i32Const(keyLen),
      0x6a,
      ...localGet(1),
      0x4f, // i32.ge_u
      0x0d,
      0x01,
      // check key match at paramsPtr + i
      ...i32Const(1),
      ...localSet(4), // matched = 1
      ...i32Const(0),
      ...localSet(3), // j = 0
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(3),
      ...i32Const(keyLen),
      0x4f,
      0x0d,
      0x01,
      ...localGet(0),
      ...localGet(2),
      0x6a,
      ...localGet(3),
      0x6a,
      0x2d,
      0x00,
      0x00, // params[i+j]
      ...localGet(3),
      0x2d,
      0x00,
      0x00, // mem[0 + j]
      0x47, // i32.ne
      0x04,
      0x40,
      ...i32Const(0),
      ...localSet(4),
      0x0c,
      0x02, // break inner block
      0x0b,
      ...localGet(3),
      ...i32Const(1),
      0x6a,
      ...localSet(3),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      // if (matched) parse float starting at i + keyLen
      ...localGet(4),
      0x04,
      0x40,
      ...localGet(2),
      ...i32Const(keyLen),
      0x6a,
      ...localSet(2),
      ...f64Const(0.0),
      ...localSet(7), // acc = 0
      ...f64Const(1.0),
      ...localSet(8), // div = 1
      ...i32Const(0),
      ...localSet(6), // inFrac = 0
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(2),
      ...localGet(1),
      0x4f,
      0x0d,
      0x01,
      ...localGet(0),
      ...localGet(2),
      0x6a,
      0x2d,
      0x00,
      0x00,
      ...localTee(5),
      // if ch === '.' (46)
      ...i32Const(46),
      0x46,
      0x04,
      0x40,
      ...i32Const(1),
      ...localSet(6),
      ...localGet(2),
      ...i32Const(1),
      0x6a,
      ...localSet(2),
      0x0c,
      0x01, // continue parse loop
      0x0b,
      // if ch < '0' || ch > '9' break
      ...localGet(5),
      ...i32Const(48),
      0x49, // lt_u
      ...localGet(5),
      ...i32Const(57),
      0x4b, // gt_u
      0x72, // i32.or
      0x0d,
      0x01, // break parse loop
      // digit = ch - 48
      ...localGet(6),
      0x04,
      0x40,
      // inFrac: div *= 10; acc += digit / div
      ...localGet(8),
      ...f64Const(10.0),
      0xa2,
      ...localSet(8),
      ...localGet(7),
      ...localGet(5),
      ...i32Const(48),
      0x6b,
      0xb8, // f64.convert_i32_u
      ...localGet(8),
      0xa3, // f64.div
      0xa0, // f64.add
      ...localSet(7),
      0x05, // else (integer part)
      ...localGet(7),
      ...f64Const(10.0),
      0xa2,
      ...localGet(5),
      ...i32Const(48),
      0x6b,
      0xb8,
      0xa0,
      ...localSet(7),
      0x0b,
      ...localGet(2),
      ...i32Const(1),
      0x6a,
      ...localSet(2),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      // return acc > 0 ? acc : 1.0
      ...localGet(7),
      ...f64Const(0.0),
      0x64, // f64.gt
      0x04,
      0x40,
      ...localGet(7),
      0x0f,
      0x0b,
      ...f64Const(1.0),
      0x0f,
      0x0b,
      // i += 1
      ...localGet(2),
      ...i32Const(1),
      0x6a,
      ...localSet(2),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      ...f64Const(1.0),
    ],
  );

  // Body 6: pixelogy_plugin_abi_v1(rawPtr, rawByteLen, paramsPtr, paramsByteLen, outLenPtr) -> outPtr
  // params: 0=rawPtr, 1=rawByteLen, 2=paramsPtr, 3=paramsByteLen, 4=outLenPtr
  // i32 locals: 5=n, 6=i, 7=signalPixels, 8=outPtr, 9=cursor
  // f64 locals: 10=minVal, 11=sumIntensity, 12=excessSum, 13=v, 14=umPerPx, 15=areaUm2, 16=equivRadiusUm
  const overGrowInstrs =
    attemptOverGrowPages > 0
      ? [
          ...i32Const(attemptOverGrowPages),
          0x40,
          0x00, // memory.grow
          ...i32Const(-1),
          0x46, // if grow returned -1 -> trap (unreachable) to prove cap enforced
          0x04,
          0x40,
          0x00, // unreachable
          0x0b,
        ]
      : [];

  const mutateInstrs = mutateRawCopy
    ? [
        // Deliberately overwrite first float32 pixel inside isolated linear memory copy!
        ...localGet(0),
        ...i32Const(0x447a0000), // 1000.0f bit pattern
        0x36,
        0x02,
        0x00,
      ]
    : [];

  const bodyEntry = wasmFuncBody(
    [
      [5, VAL_I32],
      [7, VAL_F64],
    ],
    [
      ...overGrowInstrs,
      // n = rawByteLen >> 2
      ...localGet(1),
      ...i32Const(2),
      0x76, // i32.shr_u
      ...localSet(5),
      // Initialize minVal = 1e30, sumIntensity = 0, excessSum = 0, signalPixels = 0
      ...f64Const(1e30),
      ...localSet(10),
      ...f64Const(0.0),
      ...localSet(11),
      ...f64Const(0.0),
      ...localSet(12),
      ...i32Const(0),
      ...localSet(7),
      // Pass 1: find minVal & sumIntensity
      ...i32Const(0),
      ...localSet(6),
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(6),
      ...localGet(5),
      0x4f,
      0x0d,
      0x01,
      ...localGet(0),
      ...localGet(6),
      ...i32Const(2),
      0x74, // i << 2
      0x6a,
      0x2a,
      0x02,
      0x00, // f32.load
      0xbb, // f64.promote_f32
      ...localTee(13),
      // sumIntensity += v
      ...localGet(11),
      0xa0,
      ...localSet(11),
      // if (v < minVal) minVal = v
      ...localGet(13),
      ...localGet(10),
      0x63, // f64.lt
      0x04,
      0x40,
      ...localGet(13),
      ...localSet(10),
      0x0b,
      ...localGet(6),
      ...i32Const(1),
      0x6a,
      ...localSet(6),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      // Pass 2: count signalPixels (v > minVal + 25.0) and excessSum += (v - minVal)
      ...i32Const(0),
      ...localSet(6),
      0x02,
      0x40,
      0x03,
      0x40,
      ...localGet(6),
      ...localGet(5),
      0x4f,
      0x0d,
      0x01,
      ...localGet(0),
      ...localGet(6),
      ...i32Const(2),
      0x74,
      0x6a,
      0x2a,
      0x02,
      0x00,
      0xbb,
      ...localGet(10),
      0xa1, // v - minVal
      ...localTee(13),
      // excessSum += (v - minVal)
      ...localGet(12),
      0xa0,
      ...localSet(12),
      // if (v - minVal > 25.0) signalPixels += 1
      ...localGet(13),
      ...f64Const(25.0),
      0x64, // f64.gt
      0x04,
      0x40,
      ...localGet(7),
      ...i32Const(1),
      0x6a,
      ...localSet(7),
      0x0b,
      ...localGet(6),
      ...i32Const(1),
      0x6a,
      ...localSet(6),
      0x0c,
      0x00,
      0x0b,
      0x0b,
      ...mutateInstrs,
      // umPerPx = parse_pixel_size_um(paramsPtr, paramsByteLen)
      ...localGet(2),
      ...localGet(3),
      ...callFn(FN_PARSE_UM),
      ...localSet(14),
      // areaUm2 = signalPixels * umPerPx * umPerPx
      ...localGet(7),
      0xb8, // f64.convert_i32_u
      ...localGet(14),
      0xa2,
      ...localGet(14),
      0xa2,
      ...localSet(15),
      // equivRadiusUm = sqrt(areaUm2 / PI)
      ...localGet(15),
      ...f64Const(Math.PI),
      0xa3,
      0x9f, // f64.sqrt
      ...localSet(16),
      // Allocate 512 bytes for JSON output
      ...i32Const(512),
      ...callFn(FN_ALLOC),
      ...localTee(8),
      ...localSet(9),
      // Write JSON fields
      ...localGet(9),
      ...i32Const(64),
      ...i32Const(STR_JSON_0.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(5),
      ...callFn(FN_APPEND_U32),
      ...i32Const(128),
      ...i32Const(STR_JSON_1.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(7),
      ...callFn(FN_APPEND_U32),
      ...i32Const(192),
      ...i32Const(STR_JSON_2.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(11),
      ...localGet(5),
      0xb8,
      0xa3, // meanIntensity = sum / n
      ...callFn(FN_APPEND_FIXED3),
      ...i32Const(256),
      ...i32Const(STR_JSON_3.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(12),
      ...localGet(5),
      0xb8,
      0xa3, // excessIntensity = excessSum / n
      ...callFn(FN_APPEND_FIXED3),
      ...i32Const(320),
      ...i32Const(STR_JSON_4.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(15),
      ...callFn(FN_APPEND_FIXED3),
      ...i32Const(384),
      ...i32Const(STR_JSON_5.length),
      ...callFn(FN_APPEND_BYTES),
      ...localGet(16),
      ...callFn(FN_APPEND_FIXED3),
      ...i32Const(448),
      ...i32Const(STR_JSON_6.length),
      ...callFn(FN_APPEND_BYTES),
      ...localSet(9),
      // *outLenPtr = cursor - outPtr
      ...localGet(4),
      ...localGet(9),
      ...localGet(8),
      0x6b,
      0x36,
      0x02,
      0x00, // i32.store
      // return outPtr
      ...localGet(8),
    ],
  );

  // Code section (section 10)
  const codeSection = wasmSection(
    10,
    wasmVec([
      bodyAbiVersion,
      bodyAlloc,
      bodyAppendBytes,
      bodyAppendU32,
      bodyAppendFixed3,
      bodyParseUm,
      bodyEntry,
    ]),
  );

  // Data section (section 11)
  const dataSeg = (offset: number, text: string): number[] => {
    const bytes = asciiBytes(text);
    return [0x00, ...i32Const(offset), 0x0b, ...uleb128(bytes.length), ...bytes];
  };
  const dataSection = wasmSection(
    11,
    wasmVec([
      dataSeg(0, STR_KEY_UM),
      dataSeg(64, STR_JSON_0),
      dataSeg(128, STR_JSON_1),
      dataSeg(192, STR_JSON_2),
      dataSeg(256, STR_JSON_3),
      dataSeg(320, STR_JSON_4),
      dataSeg(384, STR_JSON_5),
      dataSeg(448, STR_JSON_6),
    ]),
  );

  return new Uint8Array([
    0x00,
    0x61,
    0x73,
    0x6d, // \0asm
    0x01,
    0x00,
    0x00,
    0x00, // version 1
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...memorySection,
    ...globalSection,
    ...exportSection,
    ...codeSection,
    ...dataSection,
  ]);
}

const VALID_WASM_MANIFEST: PixelogyPluginManifestInput = {
  id: 'wasm-signal-area-assay',
  name: 'WASM Signal Area & Excess Intensity Assay',
  version: '1.0.0',
  author: 'Pixelogy Core QA',
  spdxLicense: 'MIT',
  description: 'Hand-assembled zero-import WASM assay computing signal pixel area and excess intensity.',
  permissions: ['read_raw_plane', 'read_metadata'],
  inputContract: {
    dtypes: ['float32'],
    minWidth: 4,
    minHeight: 4,
    requiresCalibration: true,
  },
  parametersSchema: {},
};

function makeFloat32SpotPlane(pixelSizeUm = 0.5): RawPlaneView {
  const width = 16;
  const height = 16;
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dist = Math.hypot(x - 7.5, y - 7.5);
      data[y * width + x] = dist <= 3.5 ? 220 : 20;
    }
  }
  return {
    width,
    height,
    dtype: 'float32',
    bitDepth: 32,
    pixelSizeUm,
    channelName: 'GFP',
    data,
  };
}

// ---------------------------------------------------------------------------
// 1. WASM Sandbox Adapter Tests (`executeWasmPlugin`)
// ---------------------------------------------------------------------------

describe('@pixelogy/plugin-sdk — Sandboxed WASM Plugin Runtime Adapter', () => {
  it('executes a real hand-assembled zero-import WASM module end-to-end with SHA-256 pinning and calibrated ABI', async () => {
    const wasmBytes = buildQuantitativeWasmBinary();
    const expectedSha = await computeWasmSha256(wasmBytes);
    const plane = makeFloat32SpotPlane(0.5);
    const prePlaneHash = computeRawPlaneSha256(plane);

    const result = await executeWasmPlugin(wasmBytes, VALID_WASM_MANIFEST, plane, {}, {
      maxMemoryMb: 2,
      expectedSha256: expectedSha,
    });

    // Strict schema conformance
    expect(() => PluginResultSchema.parse(result)).not.toThrow();
    expect(result.provenance.runtime).toBe('wasm-sandbox');
    expect(result.provenance.abiVersion).toBe(WASM_PLUGIN_ABI_VERSION);
    expect(result.provenance.wasmSha256).toBe(expectedSha);
    expect(result.provenance.inputSha256).toBe(prePlaneHash);
    expect(result.provenance.inputUnmodified).toBe(true);
    expect(computeRawPlaneSha256(plane)).toBe(prePlaneHash);
    expect(result.warnings).toEqual([]);

    // Verify exact quantitative results computed inside WASM linear memory
    const expectedSignalPixels = Array.from(plane.data).filter((v) => v > 45).length;
    expect(result.metrics.pixelCount).toBe(256);
    expect(result.metrics.signalPixels).toBe(expectedSignalPixels);
    expect(result.metrics.signalAreaUm2).toBeCloseTo(expectedSignalPixels * 0.25, 2);
    expect(result.metrics.equivRadiusUm).toBeCloseTo(
      Math.sqrt((expectedSignalPixels * 0.25) / Math.PI),
      2,
    );

    // Repeat with 2x calibration (1.0 um/px) -> area scales 4x, radius scales 2x
    const result2x = await executeWasmPlugin(
      wasmBytes,
      VALID_WASM_MANIFEST,
      makeFloat32SpotPlane(1.0),
      {},
      { maxMemoryMb: 2 },
    );
    expect(result2x.metrics.signalPixels).toBe(result.metrics.signalPixels);
    expect(result2x.metrics.signalAreaUm2).toBeCloseTo(
      (result.metrics.signalAreaUm2 as number) * 4,
      2,
    );
    expect(result2x.metrics.equivRadiusUm).toBeCloseTo(
      (result.metrics.equivRadiusUm as number) * 2,
      2,
    );
  });

  it('supports optional host-bounded env.memory import and blocks runtime memory.grow past maxMemoryMb', async () => {
    const importedMemWasm = buildQuantitativeWasmBinary({ importHostMemory: true });
    const plane = makeFloat32SpotPlane(0.5);
    const res = await executeWasmPlugin(importedMemWasm, VALID_WASM_MANIFEST, plane, {}, {
      maxMemoryMb: 1, // 16 pages cap
    });
    expect(res.metrics.pixelCount).toBe(256);
    expect(res.provenance.runtime).toBe('wasm-sandbox');

    // Hostile module attempting to grow imported env.memory by 32 pages (> 16-page 1 MiB cap) traps cleanly
    const overGrowWasm = buildQuantitativeWasmBinary({
      importHostMemory: true,
      attemptOverGrowPages: 32,
    });
    await expect(
      executeWasmPlugin(overGrowWasm, VALID_WASM_MANIFEST, plane, {}, { maxMemoryMb: 1 }),
    ).rejects.toThrow(/trapped|memory/i);
  });

  it('rejects hostile/ambient host imports (WASI fs, network fetch, clock, globals, tables)', async () => {
    const plane = makeFloat32SpotPlane(0.5);

    const wasiFsWasm = buildQuantitativeWasmBinary({
      extraImports: [{ module: 'wasi_snapshot_preview1', name: 'fd_read', kind: 'func' }],
    });
    await expect(
      executeWasmPlugin(wasiFsWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmImportError);

    const fetchWasm = buildQuantitativeWasmBinary({
      extraImports: [{ module: 'env', name: 'fetch', kind: 'func' }],
    });
    await expect(
      executeWasmPlugin(fetchWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmImportError);

    const clockWasm = buildQuantitativeWasmBinary({
      extraImports: [{ module: 'wasi_snapshot_preview1', name: 'clock_time_get', kind: 'func' }],
    });
    await expect(
      executeWasmPlugin(clockWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmImportError);

    const globalImportWasm = buildQuantitativeWasmBinary({
      extraImports: [{ module: 'env', name: 'host_secret', kind: 'global' }],
    });
    await expect(
      executeWasmPlugin(globalImportWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmImportError);

    const tableImportWasm = buildQuantitativeWasmBinary({
      extraImports: [{ module: 'env', name: '__indirect_function_table', kind: 'table' }],
    });
    await expect(
      executeWasmPlugin(tableImportWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmImportError);
  });

  it('rejects unbounded exported memory and memories exceeding maxMemoryMb before instantiation', async () => {
    const plane = makeFloat32SpotPlane(0.5);

    // Unbounded exported memory (no maximum page count)
    const unboundedWasm = buildQuantitativeWasmBinary({ exportedMaxPages: null });
    const info = inspectWasmBinaryMemoryLimits(unboundedWasm);
    expect(info.definedMemories[0]?.hasMax).toBe(false);
    await expect(
      executeWasmPlugin(unboundedWasm, VALID_WASM_MANIFEST, plane, {}, { maxMemoryMb: 16 }),
    ).rejects.toThrow(PluginWasmMemoryLimitError);

    // Exported memory declaring max=64 pages (4 MiB) when cap is 1 MiB (16 pages)
    const oversizedWasm = buildQuantitativeWasmBinary({
      exportedMinPages: 2,
      exportedMaxPages: 64,
    });
    await expect(
      executeWasmPlugin(oversizedWasm, VALID_WASM_MANIFEST, plane, {}, { maxMemoryMb: 1 }),
    ).rejects.toThrow(PluginWasmMemoryLimitError);
  });

  it('enforces SHA-256 integrity pin, ABI contract exports, SPDX allowlist, and output byte caps', async () => {
    const plane = makeFloat32SpotPlane(0.5);
    const validWasm = buildQuantitativeWasmBinary();

    // SHA-256 mismatch rejected BEFORE compilation
    await expect(
      executeWasmPlugin(validWasm, VALID_WASM_MANIFEST, plane, {}, {
        expectedSha256: '0'.repeat(64),
      }),
    ).rejects.toThrow(PluginWasmIntegrityError);

    // Missing pixelogy_plugin_abi_v1 export rejected
    const missingEntryWasm = buildQuantitativeWasmBinary({ omitEntrypoint: true });
    await expect(
      executeWasmPlugin(missingEntryWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmAbiError);

    // Wrong ABI version rejected
    const wrongAbiWasm = buildQuantitativeWasmBinary({ badAbiVersion: 99 });
    await expect(
      executeWasmPlugin(wrongAbiWasm, VALID_WASM_MANIFEST, plane),
    ).rejects.toThrow(PluginWasmAbiError);

    // Disallowed GPL license rejected
    await expect(
      executeWasmPlugin(
        validWasm,
        { ...VALID_WASM_MANIFEST, spdxLicense: 'GPL-3.0-only' as unknown as 'MIT' },
        plane,
      ),
    ).rejects.toThrow(PluginValidationError);

    // Output byte limit enforced
    await expect(
      executeWasmPlugin(validWasm, VALID_WASM_MANIFEST, plane, {}, { maxOutputBytes: 1024 }),
    ).resolves.toBeDefined();
    await expect(
      executeWasmPlugin(validWasm, VALID_WASM_MANIFEST, plane, {}, { maxOutputBytes: 100 }),
    ).rejects.toThrow(PluginValidationError);
  });

  it('isolates host raw pixels and flags local linear-memory mutation attempts', async () => {
    const mutatingWasm = buildQuantitativeWasmBinary({ mutateRawCopy: true });
    const plane = makeFloat32SpotPlane(0.5);
    const preHash = computeRawPlaneSha256(plane);

    const res = await executeWasmPlugin(mutatingWasm, VALID_WASM_MANIFEST, plane);
    expect(computeRawPlaneSha256(plane)).toBe(preHash);
    expect(res.provenance.inputUnmodified).toBe(true);
    expect(res.warnings).toContain(LOCAL_COPY_MUTATED_WARNING);
  });
});

// ---------------------------------------------------------------------------
// 2. Automated 5-Check Phantom Verifier & Certification Harness Tests
// ---------------------------------------------------------------------------

describe('@pixelogy/plugin-sdk — Automated Phantom Self-Verification Harness', () => {
  it('certifies built-in plugins (radialIntensityProfile & lineGradientProfile) and real WASM assay for QuantDag', async () => {
    // Built-in 1: radialIntensityProfilePlugin
    const radialCert = await verifyPluginOnPhantoms(radialIntensityProfilePlugin, {});
    expect(() => PluginVerificationCertificateSchema.parse(radialCert)).not.toThrow();
    expect(radialCert.schemaVersion).toBe(PHANTOM_CERTIFICATE_SCHEMA_VERSION);
    expect(radialCert.passed).toBe(true);
    expect(radialCert.certifiedForQuantDag).toBe(true);
    expect(radialCert.checks).toHaveLength(5);
    expect(radialCert.checks.every((c) => c.passed)).toBe(true);
    expect(await verifyPluginCertificateSignature(radialCert)).toBe(true);

    // Built-in 2: lineGradientProfilePlugin
    const lineCert = await verifyPluginOnPhantoms(lineGradientProfilePlugin, {});
    expect(lineCert.passed).toBe(true);
    expect(lineCert.certifiedForQuantDag).toBe(true);
    expect(lineCert.checks.every((c) => c.passed)).toBe(true);

    // Real hand-assembled WASM assay with HMAC-signed certificate
    const wasmBytes = buildQuantitativeWasmBinary();
    const expectedWasmSha = await computeWasmSha256(wasmBytes);
    const wasmCert = await verifyPluginOnPhantoms(
      { wasmBytes, manifest: VALID_WASM_MANIFEST, limits: { maxMemoryMb: 2 } },
      {},
      { signingKey: 'quantdag-signing-key-test' },
    );
    expect(wasmCert.passed).toBe(true);
    expect(wasmCert.certifiedForQuantDag).toBe(true);
    expect(wasmCert.pluginSha256).toBe(expectedWasmSha);
    expect(wasmCert.runtimeKind).toBe('wasm-sandbox');
    expect(wasmCert.signature.startsWith('hmac-sha256:')).toBe(true);
    expect(await verifyPluginCertificateSignature(wasmCert, 'quantdag-signing-key-test')).toBe(true);
    expect(await verifyPluginCertificateSignature(wasmCert, 'wrong-key')).toBe(false);

    // Tampering with certifiedForQuantDag or pluginSha256 invalidates signature
    const tampered = { ...wasmCert, pluginSha256: 'f'.repeat(64) };
    expect(await verifyPluginCertificateSignature(tampered, 'quantdag-signing-key-test')).toBe(false);
  });

  it('rejects Check 1 (Zero-NaN / Zero-Inf Finite Guard) for both in-process and worker-sandboxed NaN/Inf plugins', async () => {
    // Buggy in-process plugin dividing by zero on blank plane -> NaN
    const nanBuiltin = definePixelogyPlugin({
      manifest: {
        id: 'buggy-nan-assay',
        name: 'Buggy NaN Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Divides by sum without guarding against blank zero plane.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      },
      execute(plane) {
        let sum = 0;
        for (let i = 0; i < plane.data.length; i++) sum += plane.data[i]!;
        return { metrics: { normalizedPeak: (plane.data[0] ?? 0) / sum } };
      },
    });

    const certBuiltin = await verifyPluginOnPhantoms(nanBuiltin);
    expect(certBuiltin.passed).toBe(false);
    expect(certBuiltin.certifiedForQuantDag).toBe(false);
    expect(certBuiltin.checks.find((c) => c.id === 'finite-guard')?.passed).toBe(false);

    // Buggy untrusted JS source returning Infinity on blank plane in Worker+VM sandbox
    const infJsSource = `
      const manifest = {
        id: 'buggy-inf-worker-assay',
        name: 'Buggy Infinity Worker Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Returns 1/0 = Infinity on blank plane.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      };
      function execute(plane) {
        let sum = 0;
        for (let i = 0; i < plane.data.length; i++) sum += plane.data[i];
        return { metrics: { signalScore: sum === 0 ? 1 / 0 : sum } };
      }
    `;
    const certWorker = await verifyPluginOnPhantoms(infJsSource);
    expect(certWorker.passed).toBe(false);
    expect(certWorker.certifiedForQuantDag).toBe(false);
    expect(certWorker.checks.find((c) => c.id === 'finite-guard')?.passed).toBe(false);
  });

  it('rejects Check 2 (Blank-Field Zero-False-Positive Guard) when an assay hallucinates spots on uniform fields', async () => {
    const hallucinatingDetector = definePixelogyPlugin({
      manifest: {
        id: 'buggy-fp-spot-detector',
        name: 'Buggy False-Positive Detector',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Uses naive fixed threshold without background subtraction, triggering false positives on constant background.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      },
      execute(plane) {
        // Naive fixed threshold > 50 triggers on uniform constant-background=100 phantom!
        let spotCount = 0;
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! > 50) spotCount += 1;
        }
        return { metrics: { spotCount } };
      },
    });

    const cert = await verifyPluginOnPhantoms(hallucinatingDetector);
    expect(cert.passed).toBe(false);
    expect(cert.certifiedForQuantDag).toBe(false);
    expect(cert.checks.find((c) => c.id === 'blank-field-zero-fp')?.passed).toBe(false);
    expect(cert.checks.find((c) => c.id === 'finite-guard')?.passed).toBe(true);
  });

  it('rejects Check 3 (Raw Buffer Immutability Guard) when a JS or WASM plugin attempts to mutate raw pixels', async () => {
    // 1. JS plugin mutating plane.data[0]
    const mutatingJsPlugin = definePixelogyPlugin({
      manifest: {
        id: 'buggy-mutating-assay',
        name: 'Buggy Mutating Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Illegally mutates plane.data in-place.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      },
      execute(plane) {
        let min = Infinity;
        let signalPixels = 0;
        for (let i = 0; i < plane.data.length; i++) {
          const v = plane.data[i]!;
          if (v < min) min = v;
        }
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! > min + 25) signalPixels += 1;
        }
        // Illegal raw buffer mutation!
        (plane.data as Float32Array)[0] = 9999;
        return { metrics: { signalPixels } };
      },
    });

    const jsCert = await verifyPluginOnPhantoms(mutatingJsPlugin);
    expect(jsCert.passed).toBe(false);
    expect(jsCert.certifiedForQuantDag).toBe(false);
    expect(jsCert.checks.find((c) => c.id === 'raw-buffer-immutability')?.passed).toBe(false);

    // 2. WASM plugin mutating its linear memory raw pixel slice
    const mutatingWasm = buildQuantitativeWasmBinary({ mutateRawCopy: true });
    const wasmCert = await verifyPluginOnPhantoms({
      wasmBytes: mutatingWasm,
      manifest: VALID_WASM_MANIFEST,
    });
    expect(wasmCert.passed).toBe(false);
    expect(wasmCert.certifiedForQuantDag).toBe(false);
    expect(wasmCert.checks.find((c) => c.id === 'raw-buffer-immutability')?.passed).toBe(false);
  });

  it('rejects Check 4 (Determinism 0-Bit Drift Guard) for nondeterministic/stateful plugins', async () => {
    let callCounter = 0;
    const nondetPlugin = definePixelogyPlugin({
      manifest: {
        id: 'buggy-nondet-assay',
        name: 'Buggy Nondeterministic Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Injects call-dependent jitter into output metrics.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      },
      execute(plane) {
        callCounter += 1;
        let min = Infinity;
        let signalPixels = 0;
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! < min) min = plane.data[i]!;
        }
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! > min + 25) signalPixels += 1;
        }
        return {
          metrics: {
            signalPixels,
            jitterScore: signalPixels > 0 ? signalPixels + callCounter * 0.001 : 0,
          },
        };
      },
    });

    const cert = await verifyPluginOnPhantoms(nondetPlugin);
    expect(cert.passed).toBe(false);
    expect(cert.certifiedForQuantDag).toBe(false);
    expect(cert.checks.find((c) => c.id === 'determinism-zero-drift')?.passed).toBe(false);
  });

  it('rejects Check 5 (Monotonicity & Scale-Calibration) for inverted signal or mis-scaled physical umPerPx metrics', async () => {
    // 1. Inverted monotonicity (dense < sparse)
    const invertedPlugin = definePixelogyPlugin({
      manifest: {
        id: 'buggy-inverted-assay',
        name: 'Buggy Inverted Monotonicity Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Returns decreasing score as foreground signal increases.',
        permissions: ['read_raw_plane'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4 },
        parametersSchema: {},
      },
      execute(plane) {
        let min = Infinity;
        let signalPixels = 0;
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! < min) min = plane.data[i]!;
        }
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! > min + 25) signalPixels += 1;
        }
        return {
          metrics: {
            signalScore: signalPixels === 0 ? 0 : 10000 - signalPixels,
          },
        };
      },
    });

    const invCert = await verifyPluginOnPhantoms(invertedPlugin);
    expect(invCert.passed).toBe(false);
    expect(invCert.certifiedForQuantDag).toBe(false);
    expect(
      invCert.checks.find((c) => c.id === 'monotonicity-and-scale-calibration')?.passed,
    ).toBe(false);

    // 2. Dimensional scaling bug: areaUm2 linearly multiplied by pixelSizeUm instead of pixelSizeUm^2
    const badCalibrationPlugin = definePixelogyPlugin({
      manifest: {
        id: 'buggy-calibration-assay',
        name: 'Buggy Area Calibration Assay',
        version: '0.1.0',
        author: 'AI Draft',
        spdxLicense: 'MIT',
        description: 'Forgets to square pixelSizeUm when converting pixel area to um^2.',
        permissions: ['read_raw_plane', 'read_metadata'],
        inputContract: {
          dtypes: ['float32'],
          minWidth: 4,
          minHeight: 4,
          requiresCalibration: true,
        },
        parametersSchema: {},
      },
      execute(plane) {
        let min = Infinity;
        let signalPixels = 0;
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! < min) min = plane.data[i]!;
        }
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i]! > min + 25) signalPixels += 1;
        }
        const um = plane.pixelSizeUm ?? 1;
        return {
          metrics: {
            signalPixels,
            // BUG: should be signalPixels * um * um!
            signalAreaUm2: signalPixels * um,
          },
        };
      },
    });

    const calCert = await verifyPluginOnPhantoms(badCalibrationPlugin);
    expect(calCert.passed).toBe(false);
    expect(calCert.certifiedForQuantDag).toBe(false);
    const check5 = calCert.checks.find((c) => c.id === 'monotonicity-and-scale-calibration');
    expect(check5?.passed).toBe(false);
    expect(check5?.details).toMatch(/4x areal/i);
  });

  it('rejects a well-behaved untrusted JS source assay ONLY when its manifest violates policy, and certifies valid JS source', async () => {
    const validJsSource = `
      const manifest = {
        id: 'valid-ai-signal-assay',
        name: 'Valid AI Signal Assay',
        version: '1.0.0',
        author: 'AI Synthesizer',
        spdxLicense: 'MIT',
        description: 'Background-subtracted calibrated signal area and excess intensity assay.',
        permissions: ['read_raw_plane', 'read_metadata'],
        inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4, requiresCalibration: true },
        parametersSchema: {},
      };
      function execute(plane) {
        let minVal = Infinity;
        for (let i = 0; i < plane.data.length; i++) {
          if (plane.data[i] < minVal) minVal = plane.data[i];
        }
        let signalPixels = 0;
        let excessSum = 0;
        for (let i = 0; i < plane.data.length; i++) {
          const diff = plane.data[i] - minVal;
          excessSum += diff;
          if (diff > 25) signalPixels += 1;
        }
        const um = plane.pixelSizeUm || 1;
        const signalAreaUm2 = signalPixels * um * um;
        const equivRadiusUm = Math.sqrt(signalAreaUm2 / Math.PI);
        return {
          metrics: {
            signalPixels,
            excessIntensity: excessSum / plane.data.length,
            signalAreaUm2,
            equivRadiusUm,
          },
        };
      }
    `;

    const validCert = await verifyPluginOnPhantoms(validJsSource);
    expect(validCert.passed).toBe(true);
    expect(validCert.certifiedForQuantDag).toBe(true);
    expect(validCert.pluginId).toBe('valid-ai-signal-assay');
    expect(await verifyPluginCertificateSignature(validCert)).toBe(true);

    // Same assay with disallowed GPL license MUST fail certification cleanly
    const gplCert = await verifyPluginOnPhantoms({
      wasmBytes: buildQuantitativeWasmBinary(),
      manifest: { ...VALID_WASM_MANIFEST, spdxLicense: 'GPL-3.0-only' as unknown as 'MIT' },
    });
    expect(gplCert.passed).toBe(false);
    expect(gplCert.certifiedForQuantDag).toBe(false);
    expect(gplCert.checks.every((c) => !c.passed)).toBe(true);
    expect(await verifyPluginCertificateSignature(gplCert)).toBe(true);

    // Oversized output (> maxOutputBytes) rejected by executeWasmPlugin with PluginOutputLimitError
    const paddedJsonWasm = buildQuantitativeWasmBinary();
    const plane = makeFloat32SpotPlane(0.5);
    await expect(
      executeWasmPlugin(paddedJsonWasm, VALID_WASM_MANIFEST, plane, {}, { maxOutputBytes: 1024 }),
    ).resolves.toBeDefined();
    expect(new PluginOutputLimitError(2048, 1024)).toBeInstanceOf(PluginOutputLimitError);
  });
});
