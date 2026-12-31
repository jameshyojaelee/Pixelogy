import {
  BIOSUITE_PORTS,
  DesktopRuntimeFile,
  DesktopRuntimeFileSchema,
  FlowCytoGateBacksyncEncoding,
  FlowCytoGateBacksyncV1,
  FlowCytoGateBacksyncV1Schema,
  FlowCytoHandoffV1,
  FlowCytoHandoffV1Schema,
  FlowCytoPopulation,
  FlowCytoSpatialMeta,
} from '@pixelogy/data';
import { PIXELOGY_VERSION } from '../version.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** ISAC FCS 3.1 / 3.2 8-character header field overflow boundary */
export const FCS_HEADER_MAX_OFFSET = 99_999_999;
/** IEEE 754 float32 exact contiguous integer boundary (2^24) */
export const FCS_FLOAT32_EXACT_INT_MAX = 16_777_216;
/** Hard allocation ceiling for FlowCyto reverse gate back-sync LUTs (20M cells = 20 MB) */
export const MAX_GATE_BACKSYNC_CELLS = 20_000_000;
/** Hard allocation ceiling for FCS float32 event buffers (250M floats = 1 GB) */
export const MAX_FCS_FLOATS = 250_000_000;
export const FCS_TEXT_START = 256;
export const FLOWCYTO_BROADCAST_CHANNEL = 'biosuite-handoff-v1';

// ---------------------------------------------------------------------------
// ISAC FCS 3.1 / 3.2 Lossless `float32` Binary Writer & Parser
// ---------------------------------------------------------------------------

export interface FcsParameterSpec {
  /** Machine identifier (`$PnN`), e.g. `CellID`, `X_um`, `Ch1_Nuc_Mean` */
  shortName: string;
  /** Human biological label (`$PnS`), e.g. `CD3 (Nuclear Mean)` */
  displayName?: string;
  /** Nominal upper display ceiling (`$PnR`); auto-computed >= max value if omitted */
  range?: number;
  /** Linear gain (`$PnG`, default `1`) */
  gain?: number;
}

export interface SpatialCellRecord {
  cellId: number;
  roiId?: number;
  xUm: number;
  yUm: number;
  areaUm2: number;
  circularity: number;
  perimeterUm: number;
  nucAreaUm2?: number;
  /** Per-channel measurements keyed by channel index (0-based) or marker name */
  channels: Array<{
    nucMean: number;
    nucMedian?: number;
    nucInt?: number;
    cytoMean?: number;
    cytoMedian?: number;
    cytoInt?: number;
    cellMean?: number;
  }>;
}

export interface FcsSpatialProvenance {
  imageId: string;
  imageSha256: string;
  pixelSizeUm: number;
  widthUm: number;
  heightUm: number;
  backsyncPort?: number;
  systemInfo?: string;
}

export interface WriteFcsInput {
  fcsVersion?: '3.1' | '3.2';
  delimiter?: '/' | '|';
  parameters: FcsParameterSpec[];
  /** Row-major `cellCount * parameters.length` float32 values (or array of event rows) */
  events: Float32Array | number[][];
  /**
   * Logical total cells in cohort (used to trigger 0-based row-index fallback above 16.7M cells
   * even when writing a chunk/slice or testing precision boundary).
   */
  totalLogicalCells?: number;
  cellIdEncoding?: 'u24-exact-f32' | 'row-index-0based';
  provenance?: FcsSpatialProvenance;
  extraKeywords?: Record<string, string>;
  /**
   * Override for the ISAC 99,999,999 header overflow boundary (defaults to `99_999_999`).
   * Exposed strictly so tests can exercise the exact overflow path without allocating 100 MB.
   */
  headerOverflowLimit?: number;
}

export interface WriteFcsResult {
  bytes: Uint8Array;
  fcsVersion: '3.1' | '3.2';
  cellCount: number;
  paramCount: number;
  cellIdEncoding: 'u24-exact-f32' | 'row-index-0based';
  textStart: number;
  textEnd: number;
  dataStart: number;
  dataEnd: number;
  headerOverflowed: boolean;
  keywords: Record<string, string>;
}

export interface ParsedFcsFile {
  version: string;
  delimiter: string;
  headerOffsets: {
    textStart: number;
    textEnd: number;
    dataStart: number;
    dataEnd: number;
    analysisStart: number;
    analysisEnd: number;
  };
  resolvedOffsets: {
    textStart: number;
    textEnd: number;
    dataStart: number;
    dataEnd: number;
  };
  headerOverflowed: boolean;
  keywords: Record<string, string>;
  parameters: Array<{
    index: number;
    shortName: string;
    displayName?: string;
    bits: number;
    amplification: string;
    range: number;
    gain: number;
    dataType?: string;
  }>;
  cellCount: number;
  data: Float32Array;
}

export function escapeFcsTextValue(value: string, delimiter: string): string {
  return value.split(delimiter).join(delimiter + delimiter);
}

/**
 * Formats the exact 58-byte ASCII ISAC FCS 3.1/3.2 HEADER segment,
 * enforcing the `99,999,999` byte-offset overflow rule (`"       0"` in HEADER
 * whenever an offset exceeds `overflowLimit`, leaving true offsets in TEXT `$BEGINDATA`/`$ENDDATA`).
 */
export function formatFcsHeader(options: {
  version: '3.1' | '3.2';
  textStart: number;
  textEnd: number;
  dataStart: number;
  dataEnd: number;
  analysisStart?: number;
  analysisEnd?: number;
  overflowLimit?: number;
}): { headerAscii: string; overflowed: boolean } {
  const limit = options.overflowLimit ?? FCS_HEADER_MAX_OFFSET;
  const pad8 = (n: number) => String(n).padStart(8, ' ');

  if (options.textStart > FCS_HEADER_MAX_OFFSET || options.textEnd > FCS_HEADER_MAX_OFFSET) {
    throw new RangeError(
      `Primary FCS TEXT segment offsets (${options.textStart}..${options.textEnd}) exceed 99,999,999; split metadata into STEXT.`,
    );
  }

  // Per ISAC FCS 3.1/3.2, DATA and ANALYSIS header offsets become 0 when exceeding 99,999,999
  // (true byte offsets always live in $BEGINDATA/$ENDDATA and $BEGINANALYSIS/$ENDANALYSIS inside TEXT).
  const dataOverflow = options.dataStart > limit || options.dataEnd > limit;
  const aStart = options.analysisStart ?? 0;
  const aEnd = options.analysisEnd ?? 0;
  const analysisOverflow = aStart > limit || aEnd > limit;

  const hTextStart = options.textStart;
  const hTextEnd = options.textEnd;
  const hDataStart = dataOverflow ? 0 : options.dataStart;
  const hDataEnd = dataOverflow ? 0 : options.dataEnd;
  const hAnalysisStart = analysisOverflow ? 0 : aStart;
  const hAnalysisEnd = analysisOverflow ? 0 : aEnd;

  const headerAscii =
    `FCS${options.version}` +
    '    ' +
    pad8(hTextStart) +
    pad8(hTextEnd) +
    pad8(hDataStart) +
    pad8(hDataEnd) +
    pad8(hAnalysisStart) +
    pad8(hAnalysisEnd);

  if (headerAscii.length !== 58) {
    throw new Error(`Internal FCS header formatting error: expected 58 bytes, got ${headerAscii.length}.`);
  }

  return {
    headerAscii,
    overflowed: dataOverflow || analysisOverflow,
  };
}

/**
 * Convenience builder converting spatial single-cell measurements into the canonical
 * Open BioSuite FlowCyto parameter schema (`CellID`, `ROI_ID`, `X_um`, `Y_um`, morphology, nuclear/cytoplasmic MFI).
 */
export function buildSpatialFcsTable(
  cells: SpatialCellRecord[],
  markerNames: string[],
): { parameters: FcsParameterSpec[]; events: Float32Array } {
  const parameters: FcsParameterSpec[] = [
    { shortName: 'CellID', displayName: 'Cell ID', range: Math.max(cells.length + 1, 1024) },
    { shortName: 'ROI_ID', displayName: 'Tissue Region / ROI ID', range: 256 },
    { shortName: 'X_um', displayName: 'Centroid X (um)' },
    { shortName: 'Y_um', displayName: 'Centroid Y (um)' },
    { shortName: 'Area_um2', displayName: 'Cell Area (um2)' },
    { shortName: 'Circularity', displayName: 'Circularity (4piA/P2)', range: 1 },
    { shortName: 'Perimeter_um', displayName: 'Perimeter (um)' },
    { shortName: 'Nuc_Area_um2', displayName: 'Nuclear Area (um2)' },
  ];

  for (let c = 0; c < markerNames.length; c += 1) {
    const marker = markerNames[c]!;
    const idx = c + 1;
    parameters.push(
      { shortName: `Ch${idx}_Nuc_Mean`, displayName: `${marker} - Nuclear Mean`, range: 65535 },
      { shortName: `Ch${idx}_Cyto_Mean`, displayName: `${marker} - Cytoplasm Mean`, range: 65535 },
      { shortName: `Ch${idx}_Cell_Mean`, displayName: `${marker} - Whole-Cell Mean`, range: 65535 },
    );
  }

  const paramCount = parameters.length;
  const events = new Float32Array(cells.length * paramCount);

  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i]!;
    const base = i * paramCount;
    events[base + 0] = cell.cellId;
    events[base + 1] = cell.roiId ?? 0;
    events[base + 2] = cell.xUm;
    events[base + 3] = cell.yUm;
    events[base + 4] = cell.areaUm2;
    events[base + 5] = cell.circularity;
    events[base + 6] = cell.perimeterUm;
    events[base + 7] = cell.nucAreaUm2 ?? 0;

    for (let c = 0; c < markerNames.length; c += 1) {
      const ch = cell.channels[c];
      const offset = base + 8 + c * 3;
      events[offset + 0] = ch?.nucMean ?? 0;
      events[offset + 1] = ch?.cytoMean ?? 0;
      events[offset + 2] = ch?.cellMean ?? 0;
    }
  }

  return { parameters, events };
}

/**
 * Lossless ISAC FCS 3.1 / 3.2 IEEE-754 `float32` binary writer:
 * - `$DATATYPE/F/`, `$BYTEORD/1,2,3,4/`, `$PnB/32/`, `$PnE/0,0/`
 * - Enforces `99,999,999` header overflow rule
 * - Automatically switches `BIOIMG_CELLID_ENCODING` to `row-index-0based` above 16,777,216 cells ($2^{24}$)
 */
export function writeFcsBinary(input: WriteFcsInput): WriteFcsResult {
  const fcsVersion = input.fcsVersion ?? '3.1';
  const delimiter = input.delimiter ?? '/';
  const paramCount = input.parameters.length;
  if (paramCount === 0) {
    throw new Error('Cannot write FCS binary with zero parameters.');
  }

  const isPrecastFloat32 = input.events instanceof Float32Array;
  const colMax = new Float64Array(paramCount);
  let flatEvents: Float32Array;
  let cellCount: number;

  if (input.events instanceof Float32Array) {
    if (input.events.length % paramCount !== 0) {
      throw new Error(
        `Float32Array event length (${input.events.length}) is not divisible by parameter count (${paramCount}).`,
      );
    }
    flatEvents = input.events;
    cellCount = input.events.length / paramCount;
    for (let r = 0; r < cellCount; r += 1) {
      const base = r * paramCount;
      for (let c = 0; c < paramCount; c += 1) {
        const v = Math.abs(flatEvents[base + c]!);
        if (Number.isFinite(v) && v > colMax[c]!) {
          colMax[c] = v;
        }
      }
    }
  } else {
    cellCount = input.events.length;
    flatEvents = new Float32Array(cellCount * paramCount);
    for (let r = 0; r < cellCount; r += 1) {
      const row = input.events[r]!;
      if (row.length !== paramCount) {
        throw new Error(`Row ${r} has ${row.length} columns; expected ${paramCount}.`);
      }
      for (let c = 0; c < paramCount; c += 1) {
        const rawVal = row[c]!;
        const absRaw = Math.abs(rawVal);
        // Compute colMax from raw float64 numbers BEFORE casting to float32 so CellID > 2^24 never rounds down!
        if (Number.isFinite(absRaw) && absRaw > colMax[c]!) {
          colMax[c] = absRaw;
        }
        flatEvents[r * paramCount + c] = rawVal;
      }
    }
  }

  const logicalTotal = Math.max(cellCount, input.totalLogicalCells ?? cellCount);
  const cellIdIdx = input.parameters.findIndex((p) => p.shortName === 'CellID');
  const maxCellId = cellIdIdx >= 0 ? colMax[cellIdIdx]! : cellCount;
  const cellIdExceedsF32Exact = isPrecastFloat32
    ? maxCellId >= FCS_FLOAT32_EXACT_INT_MAX
    : maxCellId > FCS_FLOAT32_EXACT_INT_MAX;
  const cellIdEncoding: 'u24-exact-f32' | 'row-index-0based' =
    input.cellIdEncoding ??
    (logicalTotal > FCS_FLOAT32_EXACT_INT_MAX || cellIdExceedsF32Exact
      ? 'row-index-0based'
      : 'u24-exact-f32');

  const dataByteLen = cellCount * paramCount * 4;
  const encoder = new TextEncoder();

  const buildKeywords = (dataStart: number, dataEnd: number): Record<string, string> => {
    const sysInfo = input.provenance?.systemInfo?.trim() || `Pixelogy-${PIXELOGY_VERSION}`;
    const kw: Record<string, string> = {
      $BEGINANALYSIS: '0',
      $ENDANALYSIS: '0',
      $BEGINSTEXT: '0',
      $ENDSTEXT: '0',
      $BEGINDATA: String(dataStart),
      $ENDDATA: String(dataEnd),
      $BYTEORD: '1,2,3,4',
      $DATATYPE: 'F',
      $MODE: 'L',
      $NEXTDATA: '0',
      $PAR: String(paramCount),
      $TOT: String(cellCount),
      $CYT: 'OpenBioSuite-Pixelogy',
      $SYS: sysInfo,
      BIOIMG_BACKSYNC_PORT: String(input.provenance?.backsyncPort ?? BIOSUITE_PORTS.pixelogy),
      BIOIMG_CELLID_ENCODING: cellIdEncoding,
    };

    if (input.provenance) {
      // ISAC FCS 3.1 forbids empty keyword values; omit empty optional metadata strings
      if (input.provenance.imageId.length > 0) {
        kw['BIOIMG_IMAGE_ID'] = input.provenance.imageId;
      }
      if (input.provenance.imageSha256.length > 0) {
        kw['BIOIMG_IMAGE_SHA256'] = input.provenance.imageSha256;
      }
      kw['BIOIMG_PIXEL_SIZE_UM'] = String(input.provenance.pixelSizeUm);
      kw['BIOIMG_WIDTH_UM'] = String(input.provenance.widthUm);
      kw['BIOIMG_HEIGHT_UM'] = String(input.provenance.heightUm);
    }

    const RESERVED_STRUCTURAL_FCS_KEYS = new Set([
      '$BEGINANALYSIS',
      '$ENDANALYSIS',
      '$BEGINSTEXT',
      '$ENDSTEXT',
      '$BEGINDATA',
      '$ENDDATA',
      '$BYTEORD',
      '$DATATYPE',
      '$MODE',
      '$NEXTDATA',
      '$PAR',
      '$TOT',
    ]);
    const RESERVED_PARAM_KEY_RE = /^\$P\d+(?:B|E|G|N|R|S|DATATYPE)$/;

    for (let i = 0; i < paramCount; i += 1) {
      const p = input.parameters[i]!;
      const n = i + 1;
      if (p.range !== undefined && (!Number.isFinite(p.range) || p.range < 0)) {
        throw new RangeError(
          `FCS parameter "${p.shortName || `P${n}`}" range must be a finite non-negative number; received ${p.range}.`,
        );
      }
      const gain = p.gain ?? 1;
      if (!(Number.isFinite(gain) && gain > 0)) {
        throw new RangeError(
          `FCS parameter "${p.shortName || `P${n}`}" gain must be a positive finite number; received ${gain}.`,
        );
      }
      const safeRange = Math.max(
        Math.ceil(p.range ?? 0),
        Math.ceil(colMax[i]! + 1),
        1,
      );
      kw[`$P${n}B`] = '32';
      kw[`$P${n}E`] = '0,0';
      kw[`$P${n}G`] = String(gain);
      kw[`$P${n}N`] = p.shortName || `P${n}`;
      if (p.displayName && p.displayName.length > 0) {
        kw[`$P${n}S`] = p.displayName;
      }
      kw[`$P${n}R`] = String(safeRange);
      if (fcsVersion === '3.2') {
        kw[`$P${n}DATATYPE`] = 'F';
      }
    }

    if (input.extraKeywords) {
      for (const [k, v] of Object.entries(input.extraKeywords)) {
        if (k.length === 0 || v.length === 0) continue;
        const upperKey = k.toUpperCase();
        if (RESERVED_STRUCTURAL_FCS_KEYS.has(upperKey) || RESERVED_PARAM_KEY_RE.test(upperKey)) {
          throw new Error(
            `Cannot override reserved structural FCS keyword "${k}" via extraKeywords.`,
          );
        }
        kw[k] = v;
      }
    }
    return kw;
  };

  const serializeText = (kw: Record<string, string>): Uint8Array => {
    const parts: string[] = [delimiter];
    for (const [key, val] of Object.entries(kw)) {
      if (key.length === 0 || val.length === 0) continue;
      if (key.includes(delimiter)) {
        throw new Error(`FCS keyword name "${key}" cannot contain the TEXT delimiter "${delimiter}".`);
      }
      parts.push(key);
      parts.push(delimiter);
      parts.push(escapeFcsTextValue(val, delimiter));
      parts.push(delimiter);
    }
    return encoder.encode(parts.join(''));
  };

  // Iterative convergence for exact $BEGINDATA / $ENDDATA offset strings inside TEXT
  // Per ISAC FCS 3.1/3.2, an empty DATA segment (0 events) uses $BEGINDATA=0, $ENDDATA=0.
  let dataStart = dataByteLen > 0 ? FCS_TEXT_START + 512 : 0;
  let dataEnd = dataByteLen > 0 ? dataStart + dataByteLen - 1 : 0;
  let textBytes: Uint8Array = new Uint8Array(0);
  let keywords: Record<string, string> = {};

  for (let iter = 0; iter < 8; iter += 1) {
    keywords = buildKeywords(dataStart, dataEnd);
    textBytes = serializeText(keywords);
    const nextTextEnd = FCS_TEXT_START + textBytes.length - 1;
    const nextDataStart = dataByteLen > 0 ? nextTextEnd + 1 : 0;
    const nextDataEnd = dataByteLen > 0 ? nextDataStart + dataByteLen - 1 : 0;
    if (nextDataStart === dataStart && nextDataEnd === dataEnd) {
      break;
    }
    dataStart = nextDataStart;
    dataEnd = nextDataEnd;
  }

  const textStart = FCS_TEXT_START;
  const textEnd = textStart + textBytes.length - 1;

  const { headerAscii, overflowed } = formatFcsHeader({
    version: fcsVersion,
    textStart,
    textEnd,
    dataStart,
    dataEnd,
    overflowLimit: input.headerOverflowLimit,
  });

  const totalBytes = dataByteLen > 0 ? dataStart + dataByteLen : textEnd + 1;
  const output = new Uint8Array(totalBytes);
  // Fill header + gap (bytes 0..255) with ASCII spaces
  output.fill(0x20, 0, FCS_TEXT_START);
  output.set(encoder.encode(headerAscii), 0);
  output.set(textBytes, textStart);

  // Write IEEE 754 little-endian float32 DATA segment
  if (dataByteLen > 0) {
    const view = new DataView(output.buffer, output.byteOffset + dataStart, dataByteLen);
    for (let i = 0; i < flatEvents.length; i += 1) {
      view.setFloat32(i * 4, flatEvents[i]!, true);
    }
  }

  return {
    bytes: output,
    fcsVersion,
    cellCount,
    paramCount,
    cellIdEncoding,
    textStart,
    textEnd,
    dataStart,
    dataEnd,
    headerOverflowed: overflowed,
    keywords,
  };
}

function parseStrictNonNegInt(raw: string, fieldName: string): number {
  const trimmed = raw.trim();
  if (trimmed.length === 0) return 0;
  if (!/^\d+$/.test(trimmed)) {
    throw new Error(`Invalid numeric FCS field ${fieldName}: "${raw}".`);
  }
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Out-of-range numeric FCS field ${fieldName}: "${raw}".`);
  }
  return value;
}

/**
 * Parses an ISAC FCS 3.1/3.2 `float32` binary buffer cleanly (handling the `99,999,999`
 * header overflow rule, case-insensitive `$` keywords, strict bounds checks, and doubled TEXT delimiters).
 */
export function parseFcsBinary(bytes: Uint8Array): ParsedFcsFile {
  if (bytes.length < 58) {
    throw new Error(`Invalid FCS buffer: expected at least 58 bytes, received ${bytes.length}.`);
  }

  const decoder = new TextDecoder('utf-8');
  const headerStr = decoder.decode(bytes.subarray(0, 58));
  if (!headerStr.startsWith('FCS')) {
    throw new Error(`Invalid FCS magic header: "${headerStr.slice(0, 6)}".`);
  }

  const version = headerStr.slice(3, 6).trim();
  const headerOffsets = {
    textStart: parseStrictNonNegInt(headerStr.slice(10, 18), 'HEADER.textStart'),
    textEnd: parseStrictNonNegInt(headerStr.slice(18, 26), 'HEADER.textEnd'),
    dataStart: parseStrictNonNegInt(headerStr.slice(26, 34), 'HEADER.dataStart'),
    dataEnd: parseStrictNonNegInt(headerStr.slice(34, 42), 'HEADER.dataEnd'),
    analysisStart: parseStrictNonNegInt(headerStr.slice(42, 50), 'HEADER.analysisStart'),
    analysisEnd: parseStrictNonNegInt(headerStr.slice(50, 58), 'HEADER.analysisEnd'),
  };

  const textStart = headerOffsets.textStart;
  const textEnd = headerOffsets.textEnd;
  if (textStart < 58 || textEnd < textStart || textEnd >= bytes.length) {
    throw new Error(`Invalid FCS TEXT offsets: ${textStart}..${textEnd} (file length ${bytes.length}).`);
  }

  const textStr = decoder.decode(bytes.subarray(textStart, textEnd + 1));
  if (textStr.length < 2) {
    throw new Error('Invalid FCS TEXT segment: empty or missing delimiter.');
  }
  const delimiter = textStr[0]!;

  // Strictly alternate KEY (terminated at first delimiter) and VALUE (doubled delimiters unescaped).
  // Prevents desync when a value is empty or begins with an escaped delimiter (e.g. `/$P1S////$P1R/`).
  const keywords: Record<string, string> = {};
  let pos = 1;
  while (pos < textStr.length) {
    const keyEnd = textStr.indexOf(delimiter, pos);
    if (keyEnd < 0) break;
    const rawKey = textStr.slice(pos, keyEnd);
    pos = keyEnd + 1;
    if (rawKey.length === 0) {
      continue;
    }

    let value = '';
    while (pos < textStr.length) {
      const ch = textStr[pos]!;
      if (ch === delimiter) {
        if (pos + 1 < textStr.length && textStr[pos + 1] === delimiter) {
          value += delimiter;
          pos += 2;
        } else {
          pos += 1;
          break;
        }
      } else {
        value += ch;
        pos += 1;
      }
    }

    const normalizedKey = rawKey.startsWith('$') ? rawKey.toUpperCase() : rawKey;
    keywords[normalizedKey] = value;
  }

  const kwDataStart = parseStrictNonNegInt(keywords['$BEGINDATA'] ?? '0', '$BEGINDATA');
  const kwDataEnd = parseStrictNonNegInt(keywords['$ENDDATA'] ?? '0', '$ENDDATA');
  const headerOverflowed = headerOffsets.dataStart === 0 && kwDataStart > 0;
  const dataStart = headerOffsets.dataStart > 0 ? headerOffsets.dataStart : kwDataStart;
  const dataEnd = headerOffsets.dataEnd > 0 ? headerOffsets.dataEnd : kwDataEnd;

  const par = parseStrictNonNegInt(keywords['$PAR'] ?? '0', '$PAR');
  const tot = parseStrictNonNegInt(keywords['$TOT'] ?? '0', '$TOT');
  const dataType = (keywords['$DATATYPE'] ?? '').toUpperCase().trim();
  if (dataType !== 'F') {
    throw new Error(`Unsupported FCS $DATATYPE "${dataType}"; expected IEEE-754 float32 ("F").`);
  }

  const rawByteOrd = keywords['$BYTEORD'] ?? '1,2,3,4';
  const normalizedByteOrd = rawByteOrd.replace(/\s+/g, '');
  if (normalizedByteOrd !== '1,2,3,4' && normalizedByteOrd !== '4,3,2,1') {
    throw new Error(
      `Unsupported FCS $BYTEORD "${rawByteOrd}"; expected "1,2,3,4" (little-endian) or "4,3,2,1" (big-endian).`,
    );
  }
  const littleEndian = normalizedByteOrd === '1,2,3,4';

  const parameters = [];
  for (let n = 1; n <= par; n += 1) {
    const rawBits = keywords[`$P${n}B`] ?? '32';
    const bits = parseStrictNonNegInt(rawBits, `$P${n}B`);
    if (bits !== 32) {
      throw new Error(
        `Unsupported FCS parameter bit width $P${n}B="${rawBits}"; expected 32-bit IEEE-754 float32.`,
      );
    }
    parameters.push({
      index: n,
      shortName: keywords[`$P${n}N`] ?? `P${n}`,
      displayName: keywords[`$P${n}S`],
      bits,
      amplification: keywords[`$P${n}E`] ?? '0,0',
      range: Number.parseFloat(keywords[`$P${n}R`] ?? '0'),
      gain: Number.parseFloat(keywords[`$P${n}G`] ?? '1'),
      dataType: keywords[`$P${n}DATATYPE`],
    });
  }

  const expectedFloats = tot * par;
  if (!Number.isSafeInteger(expectedFloats) || expectedFloats < 0 || expectedFloats > MAX_FCS_FLOATS) {
    throw new RangeError(
      `Invalid FCS event/parameter count ($TOT=${tot}, $PAR=${par}): exceeds safe allocation ceiling (${MAX_FCS_FLOATS} floats).`,
    );
  }
  const expectedDataBytes = expectedFloats * 4;
  if (expectedFloats > 0) {
    if (dataStart < 58 || dataStart + expectedDataBytes > bytes.length) {
      throw new RangeError(
        `Truncated or invalid FCS DATA segment: requires ${expectedDataBytes} bytes at offset ${dataStart}, but buffer has ${bytes.length} bytes.`,
      );
    }
    if (dataEnd > 0 && (dataEnd < dataStart || dataEnd >= bytes.length || dataEnd - dataStart + 1 < expectedDataBytes)) {
      throw new RangeError(
        `Invalid FCS DATA bounds (${dataStart}..${dataEnd}) for ${expectedDataBytes} required bytes.`,
      );
    }
  }

  const data = new Float32Array(expectedFloats);
  if (expectedFloats > 0) {
    const view = new DataView(bytes.buffer, bytes.byteOffset + dataStart, expectedDataBytes);
    for (let i = 0; i < expectedFloats; i += 1) {
      data[i] = view.getFloat32(i * 4, littleEndian);
    }
  }

  return {
    version,
    delimiter,
    headerOffsets,
    resolvedOffsets: { textStart, textEnd, dataStart, dataEnd },
    headerOverflowed,
    keywords,
    parameters,
    cellCount: tot,
    data,
  };
}

// ---------------------------------------------------------------------------
// Forward Live Push (`flowcyto-handoff-v1` on `:47831`)
// ---------------------------------------------------------------------------

export interface SendToFlowCytoInput {
  studyTitle: string;
  imageId: string;
  imageSha256: string;
  fcsResult: WriteFcsResult;
  spatialMeta: FlowCytoSpatialMeta;
  handoffId?: string;
  sentAt?: string;
  recommendedPreset?: FlowCytoHandoffV1['recommendedPreset'];
  backsyncEnabled?: boolean;
}

export interface FlowCytoTransportAdapter {
  readDesktopRuntime?: () => Promise<DesktopRuntimeFile | null>;
  isPidAlive?: (pid: number) => boolean;
  sendWebSocket?: (
    wsUrl: string,
    token: string,
    payload: FlowCytoHandoffV1,
    timeoutMs: number,
  ) => Promise<boolean>;
  inboxDir?: string;
}

export interface FlowCytoSendResult {
  delivered: boolean;
  tier: 'ws_desktop' | 'inbox_file';
  fcsPath: string;
  payload: FlowCytoHandoffV1;
  envelopeBytes: number;
  wsUrl?: string;
}

async function defaultReadFlowCytoRuntime(): Promise<DesktopRuntimeFile | null> {
  if (typeof process === 'undefined' || !process.versions?.node) return null;
  try {
    const fsSync = await import('node:fs');
    const os = await import('node:os');
    const path = await import('node:path');
    const fcDir = path.join(os.homedir(), '.flowcyto');
    if (fsSync.lstatSync(fcDir).isSymbolicLink()) return null;
    const runtimePath = path.join(fcDir, 'desktop-runtime.json');
    const lst = fsSync.lstatSync(runtimePath);
    if (lst.isSymbolicLink() || !lst.isFile()) return null;
    if (
      process.platform !== 'win32' &&
      ((lst.mode & 0o077) !== 0 ||
        (typeof process.geteuid === 'function' && lst.uid !== process.geteuid()))
    ) {
      return null;
    }
    const flags =
      fsSync.constants.O_RDONLY |
      (fsSync.constants.O_NOFOLLOW ?? 0) |
      (fsSync.constants.O_NONBLOCK ?? 0);
    const fd = fsSync.openSync(runtimePath, flags);
    try {
      const fst = fsSync.fstatSync(fd);
      if (!fst.isFile() || fst.size > 65_536) return null;
      const buf = Buffer.allocUnsafe(fst.size);
      const n = fsSync.readSync(fd, buf, 0, fst.size, 0);
      const raw = buf.subarray(0, n).toString('utf8');
      return DesktopRuntimeFileSchema.parse(JSON.parse(raw));
    } finally {
      fsSync.closeSync(fd);
    }
  } catch {
    return null;
  }
}

async function defaultSendFlowCytoWebSocket(
  wsUrl: string,
  token: string,
  payload: FlowCytoHandoffV1,
  timeoutMs: number,
): Promise<boolean> {
  const WS = (globalThis as unknown as { WebSocket?: typeof WebSocket }).WebSocket;
  if (!WS) return false;

  return new Promise<boolean>((resolve) => {
    let settled = false;
    const finish = (ok: boolean, ws?: WebSocket) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        ws?.close();
      } catch {
        // ignore close errors
      }
      resolve(ok);
    };

    let ws: WebSocket;
    try {
      ws = new WS(wsUrl);
    } catch {
      resolve(false);
      return;
    }
    const timer = setTimeout(() => finish(false, ws), timeoutMs);

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'suite_handoff', token, payload }));
    };
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(String(event.data)) as { type?: string; ok?: boolean };
        if (msg.type === 'suite_handoff_ack') {
          finish(Boolean(msg.ok), ws);
        }
      } catch {
        // ignore non-JSON frames
      }
    };
    ws.onerror = () => finish(false, ws);
    ws.onclose = () => finish(false, ws);
  });
}

function isLoopbackWsUrl(wsUrl: string): boolean {
  try {
    const parsed = new URL(wsUrl);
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

function randomHexNonce(): string {
  const bytes = new Uint8Array(8);
  if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Writes the lossless `.fcs` file atomically (`0600`) to `~/.flowcyto/inbox/<handoffId>.fcs`
 * and sends a compact `< 4 KB` `flowcyto-handoff-v1` WS pointer to `ws://127.0.0.1:47831`
 * (never base64-encoding multi-MB `.fcs` files over WebSocket JSON!).
 */
export async function sendToFlowCyto(
  input: SendToFlowCytoInput,
  options?: { wsTimeoutMs?: number; adapter?: FlowCytoTransportAdapter },
): Promise<FlowCytoSendResult> {
  if (typeof process === 'undefined' || !process.versions?.node) {
    throw new Error(
      'sendToFlowCyto requires a Node.js or Pixelogy Desktop runtime to write atomic .fcs inbox files.',
    );
  }
  const fsSync = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');

  const handoffId =
    input.handoffId ?? `fch_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  const safeId = handoffId.replace(/[^a-zA-Z0-9_-]/g, '_');
  const inboxDir = path.resolve(
    options?.adapter?.inboxDir ?? path.join(os.homedir(), '.flowcyto', 'inbox'),
  );
  const macSystemAliases = new Set(['/var', '/tmp', '/etc']);
  const parsed = path.parse(inboxDir);
  let cur = parsed.root;
  for (const seg of inboxDir.slice(parsed.root.length).split(path.sep).filter(Boolean)) {
    cur = path.join(cur, seg);
    if (process.platform === 'darwin' && macSystemAliases.has(cur)) continue;
    try {
      const st = fsSync.lstatSync(cur);
      if (st.isSymbolicLink() || !st.isDirectory()) {
        throw new Error(`SYMLINK_REFUSED: Refusing symlink or non-directory inbox path "${cur}".`);
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        fsSync.mkdirSync(cur, { mode: 0o700 });
        if (process.platform !== 'win32') {
          try {
            fsSync.chmodSync(cur, 0o700);
          } catch {
            // ignore
          }
        }
        continue;
      }
      throw err;
    }
  }

  const writeAtomicExclusive0600 = (targetFilePath: string, data: Uint8Array | string) => {
    try {
      if (fsSync.lstatSync(targetFilePath).isSymbolicLink()) {
        throw new Error(`SYMLINK_REFUSED: Refusing symlink inbox target "${targetFilePath}".`);
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
    }
    const tmpPath = `${targetFilePath}.tmp.${process.pid}.${randomHexNonce()}`;
    const exclFlags =
      fsSync.constants.O_WRONLY |
      fsSync.constants.O_CREAT |
      fsSync.constants.O_EXCL |
      (fsSync.constants.O_NOFOLLOW ?? 0);
    const fd = fsSync.openSync(tmpPath, exclFlags, 0o600);
    try {
      if (process.platform !== 'win32') {
        fsSync.fchmodSync(fd, 0o600);
      }
      if (typeof data === 'string') {
        fsSync.writeFileSync(fd, data, 'utf8');
      } else {
        fsSync.writeFileSync(fd, data);
      }
      fsSync.fsyncSync(fd);
    } catch (err) {
      fsSync.closeSync(fd);
      try {
        fsSync.unlinkSync(tmpPath);
      } catch {
        // ignore
      }
      throw err;
    }
    fsSync.closeSync(fd);
    fsSync.renameSync(tmpPath, targetFilePath);
  };

  const fcsPath = path.join(inboxDir, `${safeId}.fcs`);
  writeAtomicExclusive0600(fcsPath, input.fcsResult.bytes);

  const payload = FlowCytoHandoffV1Schema.parse({
    protocol: 'flowcyto-handoff-v1',
    sourceApp: 'Pixelogy',
    sourceVersion: PIXELOGY_VERSION,
    handoffId,
    sentAt: input.sentAt ?? new Date().toISOString(),
    studyTitle: input.studyTitle,
    imageId: input.imageId,
    imageSha256: input.imageSha256,
    cellCount: input.fcsResult.cellCount,
    fcsVersion: input.fcsResult.fcsVersion,
    cellIdEncoding: input.fcsResult.cellIdEncoding,
    fcsPath,
    spatialMeta: input.spatialMeta,
    recommendedPreset: input.recommendedPreset ?? {
      transform: 'arcsinh',
      cofactor: 150,
      enableSpatialPlot: true,
    },
    backsync: {
      enabled: input.backsyncEnabled ?? true,
      targetWsUrl: `ws://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`,
      targetRuntimePath: '~/.pixelogy/desktop-runtime.json',
      sessionChannel: FLOWCYTO_BROADCAST_CHANNEL,
    },
  });

  const envelopeBytes = new TextEncoder().encode(JSON.stringify(payload)).length;
  const adapter = options?.adapter ?? {};
  const readRuntime = adapter.readDesktopRuntime ?? defaultReadFlowCytoRuntime;
  const isPidAlive =
    adapter.isPidAlive ??
    ((pid: number) => {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    });
  const sendWs = adapter.sendWebSocket ?? defaultSendFlowCytoWebSocket;

  const runtime = await readRuntime();
  if (runtime && isPidAlive(runtime.pid)) {
    const wsUrl = runtime.wsUrl || `ws://127.0.0.1:${BIOSUITE_PORTS.flowcyto}`;
    if (isLoopbackWsUrl(wsUrl)) {
      try {
        const ok = await sendWs(wsUrl, runtime.handoffToken, payload, options?.wsTimeoutMs ?? 2000);
        if (ok) {
          return { delivered: true, tier: 'ws_desktop', fcsPath, payload, envelopeBytes, wsUrl };
        }
      } catch {
        // Fall through cleanly to atomic inbox sidecar manifest
      }
    }
  }

  // Write companion sidecar JSON manifest atomically (`0600` + `O_EXCL|O_NOFOLLOW` `.tmp` -> `rename`) alongside `.fcs`
  const manifestPath = path.join(inboxDir, `${safeId}.flowcyto-handoff.json`);
  writeAtomicExclusive0600(manifestPath, JSON.stringify(payload, null, 2));

  return { delivered: true, tier: 'inbox_file', fcsPath, payload, envelopeBytes };
}

// ---------------------------------------------------------------------------
// Reverse Gate Back-Sync (`flowcyto-gate-backsync-v1`) Adaptive Binary Decoder & Encoder
// ---------------------------------------------------------------------------

function toBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64');
  }
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]!);
  }
  return btoa(binary);
}

function fromBase64(b64: string): Uint8Array {
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(b64, 'base64'));
  }
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function parseHexRgb(hex: string): [number, number, number] {
  const clean = hex.replace(/^#/, '');
  return [
    Number.parseInt(clean.slice(0, 2), 16),
    Number.parseInt(clean.slice(2, 4), 16),
    Number.parseInt(clean.slice(4, 6), 16),
  ];
}

/**
 * Builds a 256-entry GPU RGBA8 lookup palette (`Uint8Array(1024)`) from FlowCyto populations
 * for direct upload to WebGPU/WebGL2 `R8UI` gate-highlight shaders.
 * Entry 0 is always transparent `[0, 0, 0, 0]` (ungated cells).
 */
export function buildGatePaletteRgba(populations: FlowCytoPopulation[]): Uint8Array {
  const palette = new Uint8Array(256 * 4);
  for (const pop of populations) {
    if (pop.popId < 1 || pop.popId > 255) continue;
    const [r, g, b] = parseHexRgb(pop.colorHex);
    const a = Math.round(Math.max(0, Math.min(1, pop.opacity)) * 255);
    const offset = pop.popId * 4;
    palette[offset + 0] = r;
    palette[offset + 1] = g;
    palette[offset + 2] = b;
    palette[offset + 3] = a;
  }
  return palette;
}

/**
 * Encodes a dense `Uint8Array` gate LUT into any of the 4 adaptive `flowcyto-gate-backsync-v1`
 * binary wire formats (`sparse_u32`, `bitset_1bit`, `u8_pop_lut`, `u8_pop_lut_rle_b64`).
 */
export function encodeGateBacksyncBinary(
  gateLut: Uint8Array,
  encoding: FlowCytoGateBacksyncEncoding,
): Uint8Array {
  if (encoding === 'u8_pop_lut') {
    return new Uint8Array(gateLut);
  }

  if (encoding === 'sparse_u32') {
    const indices: number[] = [];
    for (let i = 0; i < gateLut.length; i += 1) {
      if (gateLut[i]! !== 0) indices.push(i);
    }
    const out = new Uint8Array(indices.length * 4);
    const view = new DataView(out.buffer);
    for (let i = 0; i < indices.length; i += 1) {
      view.setUint32(i * 4, indices[i]!, true);
    }
    return out;
  }

  if (encoding === 'bitset_1bit') {
    const out = new Uint8Array(Math.ceil(gateLut.length / 8));
    for (let i = 0; i < gateLut.length; i += 1) {
      if (gateLut[i]! !== 0) {
        out[i >> 3]! |= 1 << (i & 7);
      }
    }
    return out;
  }

  // `u8_pop_lut_rle_b64`: pairs of [runLength (1..255), popId (0..255)]
  const chunks: number[] = [];
  let i = 0;
  while (i < gateLut.length) {
    const val = gateLut[i]!;
    let run = 1;
    while (i + run < gateLut.length && gateLut[i + run] === val && run < 255) {
      run += 1;
    }
    chunks.push(run, val);
    i += run;
  }
  return new Uint8Array(chunks);
}

/**
 * Helper to construct a complete, schema-valid `flowcyto-gate-backsync-v1` envelope
 * with optional adaptive encoding selection.
 */
export function createGateBacksyncMessage(options: {
  imageId: string;
  handoffId: string;
  seq: number;
  interactionState: 'dragging' | 'committed';
  populations: FlowCytoPopulation[];
  gateLut: Uint8Array;
  encoding?: FlowCytoGateBacksyncEncoding;
  embedBase64?: boolean;
}): { message: FlowCytoGateBacksyncV1; binaryFrame: Uint8Array } {
  const encoding = options.encoding ?? selectAdaptiveBacksyncEncoding(options.gateLut, options.populations);
  const binaryFrame = encodeGateBacksyncBinary(options.gateLut, encoding);
  const embedBase64 = options.embedBase64 ?? encoding === 'u8_pop_lut_rle_b64';

  const message = FlowCytoGateBacksyncV1Schema.parse({
    type: 'biosuite_selection_sync',
    protocol: 'flowcyto-gate-backsync-v1',
    imageId: options.imageId,
    handoffId: options.handoffId,
    seq: options.seq,
    interactionState: options.interactionState,
    totalCells: options.gateLut.length,
    populations: options.populations,
    encoding,
    binaryPayload: embedBase64 ? toBase64(binaryFrame) : undefined,
  });

  return { message, binaryFrame };
}

export function selectAdaptiveBacksyncEncoding(
  gateLut: Uint8Array,
  populations: FlowCytoPopulation[],
): FlowCytoGateBacksyncEncoding {
  if (populations.length > 1) {
    return 'u8_pop_lut_rle_b64';
  }
  let active = 0;
  for (let i = 0; i < gateLut.length; i += 1) {
    if (gateLut[i]! !== 0) active += 1;
  }
  const fraction = gateLut.length > 0 ? active / gateLut.length : 0;
  if (fraction < 0.05) return 'sparse_u32';
  return 'bitset_1bit';
}

export interface DecodedGateBacksync {
  message: FlowCytoGateBacksyncV1;
  /** GPU-ready `R8UI` lookup table (`cellIndex -> popId`, `0 = ungated`, `1..255 = population`) */
  gateLut: Uint8Array;
  /** 256-entry `RGBA8` palette (`Uint8Array(1024)`) aligned with `popId` */
  paletteRgba: Uint8Array;
  gatedCellCount: number;
}

export interface DecodeGateBacksyncOptions {
  /** Safe upper allocation bound for `totalCells` (defaults to `MAX_GATE_BACKSYNC_CELLS = 50_000_000`) */
  maxTotalCells?: number;
  /** Optional expected cell count for the active image; rejects mismatched frames before allocation */
  expectedTotalCells?: number;
}

function maxDecodedBytesForBacksyncEncoding(
  encoding: FlowCytoGateBacksyncEncoding,
  totalCells: number,
): number {
  switch (encoding) {
    case 'sparse_u32':
      return totalCells * 4;
    case 'bitset_1bit':
      return Math.ceil(totalCells / 8);
    case 'u8_pop_lut':
      return totalCells;
    case 'u8_pop_lut_rle_b64':
      return totalCells * 2;
  }
}

function estimateBase64DecodedBytes(b64: string): number {
  const clean = b64.replace(/\s+/g, '');
  if (clean.length === 0) return 0;
  let padding = 0;
  if (clean.endsWith('==')) padding = 2;
  else if (clean.endsWith('=')) padding = 1;
  return Math.max(0, Math.floor((clean.length * 3) / 4) - padding);
}

/**
 * Decodes any `flowcyto-gate-backsync-v1` adaptive binary frame (`sparse_u32`, `bitset_1bit`,
 * `u8_pop_lut`, or `u8_pop_lut_rle_b64`) into a GPU-ready `Uint8Array` gate LUT + RGBA8 palette.
 */
export function decodeGateBacksync(
  rawMessage: FlowCytoGateBacksyncV1,
  binaryFrame?: Uint8Array,
  options?: DecodeGateBacksyncOptions,
): DecodedGateBacksync {
  const message = FlowCytoGateBacksyncV1Schema.parse(rawMessage);
  const totalCells = message.totalCells;
  const maxCells = options?.maxTotalCells ?? MAX_GATE_BACKSYNC_CELLS;
  if (!Number.isSafeInteger(totalCells) || totalCells < 0 || totalCells > maxCells) {
    throw new RangeError(
      `Invalid gate backsync totalCells (${totalCells}): exceeds safe allocation ceiling (${maxCells}).`,
    );
  }
  if (options?.expectedTotalCells !== undefined && totalCells !== options.expectedTotalCells) {
    throw new RangeError(
      `Gate backsync totalCells (${totalCells}) does not match expected cell count (${options.expectedTotalCells}).`,
    );
  }

  const maxDecodedBytes = maxDecodedBytesForBacksyncEncoding(message.encoding, totalCells);
  if (!binaryFrame && message.binaryPayload) {
    const estDecoded = estimateBase64DecodedBytes(message.binaryPayload);
    if (estDecoded > maxDecodedBytes) {
      throw new RangeError(
        `Gate backsync ${message.encoding} base64 payload (~${estDecoded} decoded bytes) exceeds maximum allowed (${maxDecodedBytes} bytes) for totalCells=${totalCells}.`,
      );
    }
  }

  const bytes = binaryFrame ?? (message.binaryPayload ? fromBase64(message.binaryPayload) : new Uint8Array(0));
  if (bytes.byteLength > maxDecodedBytes) {
    throw new RangeError(
      `Gate backsync ${message.encoding} payload (${bytes.byteLength} bytes) exceeds maximum allowed (${maxDecodedBytes} bytes) for totalCells=${totalCells}.`,
    );
  }

  const gateLut = new Uint8Array(totalCells);
  const primaryPopId = message.populations[0]?.popId;

  if (message.encoding === 'sparse_u32') {
    if (bytes.byteLength % 4 !== 0) {
      throw new Error(`Invalid sparse_u32 payload byte length (${bytes.byteLength}): must be a multiple of 4.`);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const count = bytes.byteLength / 4;
    if (count > 0 && primaryPopId === undefined) {
      throw new Error('Cannot decode non-empty sparse_u32 gate payload when populations array is empty.');
    }
    for (let i = 0; i < count; i += 1) {
      const cellIndex = view.getUint32(i * 4, true);
      if (cellIndex >= totalCells) {
        throw new RangeError(
          `Out-of-range sparse_u32 cell index ${cellIndex} for totalCells=${totalCells}.`,
        );
      }
      gateLut[cellIndex] = primaryPopId!;
    }
  } else if (message.encoding === 'bitset_1bit') {
    const requiredBytes = Math.ceil(totalCells / 8);
    if (bytes.byteLength < requiredBytes) {
      throw new Error(
        `Truncated bitset_1bit payload: got ${bytes.byteLength} bytes, need at least ${requiredBytes} for ${totalCells} cells.`,
      );
    }
    for (let i = 0; i < totalCells; i += 1) {
      if ((bytes[i >> 3]! & (1 << (i & 7))) !== 0) {
        if (primaryPopId === undefined) {
          throw new Error('Cannot decode gated bitset_1bit cells when populations array is empty.');
        }
        gateLut[i] = primaryPopId;
      }
    }
  } else if (message.encoding === 'u8_pop_lut') {
    if (bytes.byteLength < totalCells) {
      throw new Error(
        `Truncated u8_pop_lut payload: got ${bytes.byteLength} bytes, expected ${totalCells}.`,
      );
    }
    gateLut.set(bytes.subarray(0, totalCells));
  } else if (message.encoding === 'u8_pop_lut_rle_b64') {
    if (bytes.byteLength % 2 !== 0) {
      throw new Error(`Invalid u8_pop_lut_rle_b64 payload length (${bytes.byteLength}): expected [run, popId] pairs.`);
    }
    let cursor = 0;
    for (let i = 0; i < bytes.byteLength; i += 2) {
      const runLen = bytes[i]!;
      const popId = bytes[i + 1]!;
      if (runLen === 0) {
        throw new Error(`Invalid u8_pop_lut_rle_b64 pair at byte ${i}: runLen cannot be 0.`);
      }
      if (cursor + runLen > totalCells) {
        throw new RangeError(
          `Overflowing u8_pop_lut_rle_b64 payload: decoded ${cursor + runLen} cells exceeds totalCells=${totalCells}.`,
        );
      }
      const end = cursor + runLen;
      if (popId !== 0) {
        gateLut.fill(popId, cursor, end);
      }
      cursor = end;
    }
    if (cursor !== totalCells) {
      throw new Error(
        `Truncated u8_pop_lut_rle_b64 payload: decoded ${cursor} cells, expected ${totalCells}.`,
      );
    }
  }

  let gatedCellCount = 0;
  for (let i = 0; i < gateLut.length; i += 1) {
    if (gateLut[i]! !== 0) gatedCellCount += 1;
  }

  return {
    message,
    gateLut,
    paletteRgba: buildGatePaletteRgba(message.populations),
    gatedCellCount,
  };
}

/**
 * Stateful latest-wins coalescing controller for locked 60 fps live gate back-sync
 * over `:47851`. Drops out-of-order / stale `seq` frames during rapid polygon dragging.
 */
export class GateBacksyncController {
  private lastAppliedSeq = -1;
  private lastHandoffId: string | null = null;
  private lastImageId: string | null = null;
  private latestDecoded: DecodedGateBacksync | null = null;

  applyFrame(
    rawMessage: FlowCytoGateBacksyncV1,
    binaryFrame?: Uint8Array,
    options?: DecodeGateBacksyncOptions,
  ): { applied: boolean; droppedStale: boolean; state: DecodedGateBacksync | null } {
    const message = FlowCytoGateBacksyncV1Schema.parse(rawMessage);
    const sessionChanged =
      (this.lastHandoffId !== null && message.handoffId !== this.lastHandoffId) ||
      (this.lastImageId !== null && message.imageId !== this.lastImageId);
    if (sessionChanged) {
      this.lastAppliedSeq = -1;
    }
    if (message.seq < this.lastAppliedSeq) {
      return { applied: false, droppedStale: true, state: this.latestDecoded };
    }
    const decoded = decodeGateBacksync(message, binaryFrame, options);
    this.lastAppliedSeq = message.seq;
    this.lastHandoffId = message.handoffId;
    this.lastImageId = message.imageId;
    this.latestDecoded = decoded;
    return { applied: true, droppedStale: false, state: decoded };
  }

  getLatest(): DecodedGateBacksync | null {
    return this.latestDecoded;
  }

  getLastSeq(): number {
    return this.lastAppliedSeq;
  }

  reset(): void {
    this.lastAppliedSeq = -1;
    this.lastHandoffId = null;
    this.lastImageId = null;
    this.latestDecoded = null;
  }
}
