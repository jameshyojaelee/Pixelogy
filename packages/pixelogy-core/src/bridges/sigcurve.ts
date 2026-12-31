import {
  BIOSUITE_PORTS,
  DesktopRuntimeFile,
  DesktopRuntimeFileSchema,
  PrivacyTier,
  SigCurveConditionAssignment,
  SigCurveHandoffV1,
  SigCurveHandoffV1Schema,
  SigCurveTable,
  Z1_URL_HANDOFF_MAX_BYTES,
  encodeZ1Handoff,
  isHttpsOrLoopbackHttpUrl,
} from '@pixelogy/data';
import { canonicalJson, sha256Hex } from '../utils/hash.js';
import { PIXELOGY_VERSION } from '../version.js';
import { sanitizeOsiHandoffLabel } from './osi-svg-handoff.js';

// ---------------------------------------------------------------------------
// Constants & Errors
// ---------------------------------------------------------------------------

export const SIGCURVE_BROADCAST_CHANNEL = 'biosuite-handoff-v1';
export const SIGCURVE_DEFAULT_WEB_URL = 'https://jameshyojaelee.github.io/SigCurve/';

export class PseudoreplicationError extends Error {
  readonly code = 'PSEUDOREPLICATION_BLOCKED';
  readonly exitCode = 4;
  readonly details: Record<string, unknown>;

  constructor(message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'PseudoreplicationError';
    this.details = details;
  }
}

// ---------------------------------------------------------------------------
// SuperPlot Biological-Replicate-First Aggregation Types
// ---------------------------------------------------------------------------

export interface QuantitativeObservation {
  condition: string;
  /** Biological replicate / donor / independent experiment identifier (REQUIRED for valid p-values) */
  donor?: string;
  biologicalReplicateId?: string;
  technicalReplicateId?: string;
  sampleName?: string;
  objectId?: string;
  value: number;
}

export interface BuildSigCurveHandoffInput {
  studyTitle: string;
  tableTitle?: string;
  yTitle: string;
  yUnits?: string | null;
  metricChannel?: string;
  sourceApp?: string;
  sourceVersion?: string;
  handoffId?: string;
  sentAt?: string;
  aggregation?: 'mean' | 'median';
  /** Include companion Table 2 with per-donor single-cell cloud columns for SuperPlots */
  includeSingleCellLayer?: boolean;
  /**
   * Explicit override (`--allow-flagged` equivalent).
   * Never enabled by default; blocks naive cell-pooled p-values when false.
   */
  allowPseudoreplicationOverride?: boolean;
  observations: QuantitativeObservation[];
}

export interface SuperPlotAggregationResult {
  payload: SigCurveHandoffV1;
  donorCount: number;
  conditionCount: number;
  totalObservations: number;
  pseudoreplicationOverridden: boolean;
  summaryByConditionDonor: Record<string, Record<string, { nObjects: number; summary: number }>>;
}

// ---------------------------------------------------------------------------
// Statistics & XML Helpers
// ---------------------------------------------------------------------------

function computeMean(values: number[]): number {
  let sum = 0;
  let comp = 0;
  for (const v of values) {
    const t = sum + v;
    comp += Math.abs(sum) >= Math.abs(v) ? (sum - t) + v : (v - t) + sum;
    sum = t;
  }
  return (sum + comp) / values.length;
}

function computeMedian(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid]!;
  return (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function escapeXml(text: string): string {
  // Strip illegal XML 1.0 control characters before entity-escaping
  return text
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\uFFFE\uFFFF]/g, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function nonEmptyTrimmed(value?: string): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function sanitizeId(raw: string, prefix: string): string {
  const slug = raw.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  return `${prefix}_${slug || 'item'}`;
}

// ---------------------------------------------------------------------------
// Deterministic GraphPad Prism `.pzfx` XML Generator
// ---------------------------------------------------------------------------

export function generatePzfxXml(
  tables: SigCurveTable[],
  studyTitle: string,
  sourceVersion = PIXELOGY_VERSION,
): string {
  const lines: string[] = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<GraphPadPrismFile xmlns="http://graphpad.com/prism/Prism.htm" PrismXMLVersion="5.00">`,
    `  <Created>`,
    `    <OriginalVersion CreatedByProgram="Pixelogy" CreatedByVersion="${escapeXml(sourceVersion)}" />`,
    `  </Created>`,
    `  <InfoSequence>`,
    `    <Ref ID="Info0" Selected="1" />`,
    `  </InfoSequence>`,
    `  <Info ID="Info0">`,
    `    <Title>${escapeXml(studyTitle)}</Title>`,
    `    <Notes>Generated deterministically by Pixelogy Open BioSuite (biological-replicate-first SuperPlot schema).</Notes>`,
    `  </Info>`,
    `  <TableSequence>`,
  ];

  for (let i = 0; i < tables.length; i += 1) {
    lines.push(`    <Ref ID="Table${i}" Selected="${i === 0 ? '1' : '0'}" />`);
  }
  lines.push(`  </TableSequence>`);

  for (let tIdx = 0; tIdx < tables.length; tIdx += 1) {
    const table = tables[tIdx]!;
    const isXy = table.kind === 'xy';
    const tableType = isXy ? 'XY' : table.kind === 'grouped' ? 'TwoWay' : 'OneWay';
    const xFormat = isXy ? 'numbers' : 'none';
    lines.push(
      `  <Table ID="Table${tIdx}" XFormat="${xFormat}" TableType="${tableType}" EVFormat="AsteriskAfterNumber">`,
    );
    lines.push(`    <Title>${escapeXml(table.title)}</Title>`);

    let yColumns = table.columns;
    if (isXy) {
      const parsedRowTitles = table.rowTitles.map((raw) =>
        raw.trim().length > 0 ? Number(raw) : Number.NaN,
      );
      const hasNumericRowTitles =
        parsedRowTitles.length > 0 && parsedRowTitles.every((v) => Number.isFinite(v));

      if (hasNumericRowTitles) {
        const rowCount = Math.max(
          table.rowTitles.length,
          ...table.columns.map((c) => c.values.length),
        );
        lines.push(`    <XColumn Width="100" Decimals="4" Subcolumns="1">`);
        lines.push(`      <Title>X</Title>`);
        lines.push(`      <Subcolumn>`);
        for (let r = 0; r < rowCount; r += 1) {
          const parsedX = parsedRowTitles[r];
          const xVal = parsedX !== undefined && Number.isFinite(parsedX) ? Number(parsedX.toPrecision(12)) : r + 1;
          lines.push(`        <d>${xVal}</d>`);
        }
        lines.push(`      </Subcolumn>`);
        lines.push(`    </XColumn>`);
      } else if (table.columns.length >= 2) {
        const xCol = table.columns[0]!;
        yColumns = table.columns.slice(1);
        lines.push(`    <XColumn Width="100" Decimals="4" Subcolumns="1">`);
        lines.push(`      <Title>${escapeXml(xCol.name)}</Title>`);
        lines.push(`      <Subcolumn>`);
        for (const val of xCol.values) {
          if (val === null || !Number.isFinite(val)) {
            lines.push(`        <d />`);
          } else {
            lines.push(`        <d>${Number(val.toPrecision(12))}</d>`);
          }
        }
        lines.push(`      </Subcolumn>`);
        lines.push(`    </XColumn>`);
      } else {
        // Single-column XY table with non-numeric rowTitles: emit 1-based row indices in <XColumn>
        // so columns[0] is emitted strictly as <YColumn> and never duplicated as both X and Y.
        const rowCount = Math.max(table.rowTitles.length, table.columns[0]?.values.length ?? 0);
        lines.push(`    <XColumn Width="100" Decimals="4" Subcolumns="1">`);
        lines.push(`      <Title>X</Title>`);
        lines.push(`      <Subcolumn>`);
        for (let r = 0; r < rowCount; r += 1) {
          lines.push(`        <d>${r + 1}</d>`);
        }
        lines.push(`      </Subcolumn>`);
        lines.push(`    </XColumn>`);
      }
    } else if (table.rowTitles.length > 0) {
      lines.push(`    <RowTitlesColumn Width="120">`);
      lines.push(`      <Subcolumn>`);
      for (const rowTitle of table.rowTitles) {
        lines.push(`        <d>${escapeXml(rowTitle)}</d>`);
      }
      lines.push(`      </Subcolumn>`);
      lines.push(`    </RowTitlesColumn>`);
    }

    for (const col of yColumns) {
      lines.push(`    <YColumn Width="100" Decimals="4" Subcolumns="1">`);
      lines.push(`      <Title>${escapeXml(col.name)}</Title>`);
      lines.push(`      <Subcolumn>`);
      for (const val of col.values) {
        if (val === null || !Number.isFinite(val)) {
          lines.push(`        <d />`);
        } else {
          lines.push(`        <d>${Number(val.toPrecision(12))}</d>`);
        }
      }
      lines.push(`      </Subcolumn>`);
      lines.push(`    </YColumn>`);
    }

    lines.push(`  </Table>`);
  }

  lines.push(`</GraphPadPrismFile>`);
  return lines.join('\n');
}

// ---------------------------------------------------------------------------
// Biological-Replicate-First SuperPlot Aggregator (Lord et al., JCB 2020)
// ---------------------------------------------------------------------------

/**
 * Enforces biological-replicate-first SuperPlot aggregation:
 * - Blocks naive cell-pooled p-values when donor/biological replicate IDs are missing
 * - Blocks multi-condition inference with fewer than 2 biological replicates unless explicitly overridden
 * - Emits primary biological-replicate summary table + optional per-donor single-cell cloud table + `.pzfx` XML
 */
export function buildSigCurveHandoff(
  input: BuildSigCurveHandoffInput,
): SuperPlotAggregationResult {
  if (input.observations.length === 0) {
    throw new Error('Cannot build SigCurve handoff from empty observations array.');
  }

  const override = Boolean(input.allowPseudoreplicationOverride);
  const aggregation = input.aggregation ?? 'mean';

  // 1. Validate biological replicate / donor identifiers on every observation
  const missingDonorCount = input.observations.filter(
    (obs) => !(obs.donor?.trim() || obs.biologicalReplicateId?.trim()),
  ).length;

  if (missingDonorCount > 0 && !override) {
    throw new PseudoreplicationError(
      `Blocked naive cell-pooled handoff: ${missingDonorCount} of ${input.observations.length} observations lack a biological replicate / donor identifier. Assign biological replicates (SuperPlot hierarchy) or pass allowPseudoreplicationOverride.`,
      { missingDonorCount, totalObservations: input.observations.length },
    );
  }

  // 2. Group observations hierarchically: condition -> donor -> values[]
  const conditionsOrdered: string[] = [];
  const donorsOrdered: string[] = [];
  const conditionSet = new Set<string>();
  const donorSet = new Set<string>();
  const buckets = new Map<string, Map<string, number[]>>();
  const assignmentMap = new Map<string, SigCurveConditionAssignment>();

  for (let i = 0; i < input.observations.length; i += 1) {
    const obs = input.observations[i]!;
    if (!Number.isFinite(obs.value)) continue;

    const condition = obs.condition.trim();
    const cleanDonor = nonEmptyTrimmed(obs.donor);
    const cleanBioRep = nonEmptyTrimmed(obs.biologicalReplicateId);
    const donor = cleanDonor || cleanBioRep || 'UNGROUPED_SINGLE_POOL';

    if (!conditionSet.has(condition)) {
      conditionSet.add(condition);
      conditionsOrdered.push(condition);
    }
    if (!donorSet.has(donor)) {
      donorSet.add(donor);
      donorsOrdered.push(donor);
    }

    let donorMap = buckets.get(condition);
    if (!donorMap) {
      donorMap = new Map<string, number[]>();
      buckets.set(condition, donorMap);
    }
    let vals = donorMap.get(donor);
    if (!vals) {
      vals = [];
      donorMap.set(donor, vals);
    }
    vals.push(obs.value);

    const assignKey = `${condition}::${donor}`;
    if (!assignmentMap.has(assignKey)) {
      // Omit `technicalReplicateId` on donor-aggregated wire rows so SigCurve's `.strict()`
      // `SuiteHandoffPayloadSchema` parses every Pixelogy handoff with zero Zod errors.
      assignmentMap.set(assignKey, {
        sampleName: nonEmptyTrimmed(obs.sampleName) || `${donor}_${condition}`,
        condition,
        donor,
        biologicalReplicateId: cleanBioRep || donor,
      });
    }
  }

  // 3. Anti-pseudoreplication check: N >= 2 independent biological replicates for comparative stats
  if (conditionsOrdered.length >= 2 && donorsOrdered.length < 2 && !override) {
    throw new PseudoreplicationError(
      `Blocked pseudoreplication: only ${donorsOrdered.length} biological replicate(s) present across ${conditionsOrdered.length} conditions (${input.observations.length} total objects). Pooling cells from a single donor inflates statistical power artificially (Lord et al., JCB 2020).`,
      { donorCount: donorsOrdered.length, conditionCount: conditionsOrdered.length, totalObservations: input.observations.length },
    );
  }

  // Also check if ANY condition has fewer than 2 biological replicates (even N=1 cell per condition)
  let hasPerConditionViolation = false;
  if (conditionsOrdered.length >= 2) {
    for (const cond of conditionsOrdered) {
      const donorMap = buckets.get(cond)!;
      if (donorMap.size < 2) {
        hasPerConditionViolation = true;
        if (!override) {
          const totalCellsInCond = Array.from(donorMap.values()).reduce((acc, arr) => acc + arr.length, 0);
          throw new PseudoreplicationError(
            `Blocked pseudoreplication in condition "${cond}": ${totalCellsInCond} observation(s) belong to only ${donorMap.size} biological replicate. At least 2 independent biological replicates per condition are required.`,
            { condition: cond, donorCount: donorMap.size, objectCount: totalCellsInCond },
          );
        }
      }
    }
  }

  // 4. Build Table 1: Primary Biological Replicate Summary (1 value per donor per condition)
  const summaryByConditionDonor: Record<string, Record<string, { nObjects: number; summary: number }>> = {};
  const primaryColumns = conditionsOrdered.map((condition, idx) => {
    const donorMap = buckets.get(condition)!;
    summaryByConditionDonor[condition] = {};
    const values = donorsOrdered.map((donor) => {
      const arr = donorMap.get(donor);
      if (!arr || arr.length === 0) return null;
      const stat = aggregation === 'median' ? computeMedian(arr) : computeMean(arr);
      summaryByConditionDonor[condition]![donor] = { nObjects: arr.length, summary: stat };
      return stat;
    });
    return {
      id: sanitizeId(`${idx}_${condition}`, 'col'),
      name: condition,
      values,
    };
  });

  const cleanYUnits = nonEmptyTrimmed(input.yUnits ?? undefined);

  const tables: SigCurveTable[] = [
    {
      id: 'tbl_biological_replicates_primary',
      title:
        input.tableTitle ??
        `${input.studyTitle} (Biological Replicate ${aggregation === 'median' ? 'Medians' : 'Means'}, N=${donorsOrdered.length})`,
      yTitle: input.yTitle,
      ...(cleanYUnits ? { yUnits: cleanYUnits } : {}),
      kind: 'column',
      rowTitles: donorsOrdered,
      columns: primaryColumns,
    },
  ];

  // 5. Optional Table 2: Single-Cell Distribution Layer grouped by `Condition::Donor` for SuperPlot clouds
  const hasMultipleObjectsPerDonor = Array.from(buckets.values()).some((dm) =>
    Array.from(dm.values()).some((arr) => arr.length > 1),
  );
  if ((input.includeSingleCellLayer ?? true) && hasMultipleObjectsPerDonor) {
    const cloudColumns: SigCurveTable['columns'] = [];
    let maxRows = 0;
    let colIdx = 0;
    for (const condition of conditionsOrdered) {
      const donorMap = buckets.get(condition)!;
      for (const donor of donorsOrdered) {
        const arr = donorMap.get(donor);
        if (!arr || arr.length === 0) continue;
        maxRows = Math.max(maxRows, arr.length);
        cloudColumns.push({
          id: sanitizeId(`${colIdx}_${condition}_${donor}`, 'sc'),
          name: `${condition}::${donor}`,
          values: [...arr],
        });
        colIdx += 1;
      }
    }
    // Pad shorter columns with null to uniform rectangular length
    for (const col of cloudColumns) {
      while (col.values.length < maxRows) {
        col.values.push(null);
      }
    }
    if (cloudColumns.length > 0) {
      tables.push({
        id: 'tbl_single_cell_superplot_layer',
        title: `${input.studyTitle} — Single-Cell Layer (Visual SuperPlot Cloud Only)`,
        yTitle: input.yTitle,
        ...(cleanYUnits ? { yUnits: cleanYUnits } : {}),
        kind: 'column',
        rowTitles: [],
        columns: cloudColumns,
      });
    }
  }

  const resolvedSourceVersion = input.sourceVersion ?? PIXELOGY_VERSION;
  const pzfxXml = generatePzfxXml(tables, input.studyTitle, resolvedSourceVersion);
  const handoffId = input.handoffId ?? `hnd_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  const sentAt = input.sentAt ?? new Date().toISOString();

  const payload = SigCurveHandoffV1Schema.parse({
    protocol: 'sigcurve-handoff-v1',
    sourceApp: input.sourceApp ?? 'Pixelogy',
    sourceVersion: resolvedSourceVersion,
    handoffId,
    sentAt,
    studyTitle: input.studyTitle,
    metricChannel: input.metricChannel,
    tables,
    conditionAssignments: Array.from(assignmentMap.values()),
    pzfxXml,
  });

  return {
    payload,
    donorCount: donorsOrdered.length,
    conditionCount: conditionsOrdered.length,
    totalObservations: input.observations.length,
    pseudoreplicationOverridden:
      override && (missingDonorCount > 0 || donorsOrdered.length < 2 || hasPerConditionViolation),
    summaryByConditionDonor,
  };
}

// ---------------------------------------------------------------------------
// 4-Tier Live Transport (`:47841` WS -> `~/.sigcurve/inbox/` -> BroadcastChannel 300ms -> `<60KB z1.` URL / Air-Gapped Local Download)
// ---------------------------------------------------------------------------

export interface SigCurveTransportAdapter {
  /** Tier 1: Custom runtime reader (defaults to reading `~/.sigcurve/desktop-runtime.json`) */
  readDesktopRuntime?: () => Promise<DesktopRuntimeFile | null>;
  /** Tier 1: Custom PID liveness check (defaults to `process.kill(pid, 0)`) */
  isPidAlive?: (pid: number) => boolean;
  /** Tier 1: Custom WS sender (defaults to global/Node WebSocket on `ws://127.0.0.1:47841`) */
  sendWebSocket?: (
    wsUrl: string,
    token: string,
    payload: SigCurveHandoffV1,
    timeoutMs: number,
  ) => Promise<boolean>;
  /** Tier 2: Custom inbox directory path (defaults to `~/.sigcurve/inbox`) */
  inboxDir?: string;
  /** Tier 2: Disable inbox file fallback (e.g. browser-only mode) */
  enableInboxFile?: boolean;
  /** Tier 3: Custom BroadcastChannel factory for browser/test injection */
  createBroadcastChannel?: (name: string) => BroadcastChannelLike;
}

export interface BroadcastChannelLike {
  postMessage(message: unknown): void;
  onmessage: ((event: { data: unknown }) => void) | null;
  close(): void;
}

export interface SendToSigCurveOptions {
  privacyTier?: PrivacyTier;
  wsTimeoutMs?: number;
  broadcastTimeoutMs?: number;
  webBaseUrl?: string;
  adapter?: SigCurveTransportAdapter;
}

export interface TransportAttemptTrace {
  tier: 'ws_desktop' | 'inbox_file' | 'broadcast_channel' | 'url_hash' | 'local_download';
  status: 'succeeded' | 'skipped' | 'failed';
  reason?: string;
}

export interface SigCurveTransportResult {
  delivered: boolean;
  tier: 'ws_desktop' | 'inbox_file' | 'broadcast_channel' | 'url_hash' | 'local_download';
  attempts: TransportAttemptTrace[];
  wsUrl?: string;
  inboxFilePath?: string;
  handoffUrl?: string;
  z1Payload?: string;
  z1Bytes?: number;
  downloadArtifacts?: {
    jsonFilename: string;
    jsonContent: string;
    pzfxFilename?: string;
    pzfxContent?: string;
  };
}

const STRICT_SIGNED_NUMERIC_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const CSV_FORMULA_TRIGGER_RE = /^[\s\u0000-\u001f]*[=+\-@]|^[\t\r]/;

/**
 * Escapes a CSV cell while neutralizing spreadsheet formula injection EVEN when preceded by
 * leading spaces or control characters (`" =CMD()"` -> `"' =CMD()"`), exempting strict signed
 * numeric literals (`-1.25e-3`).
 */
export function escapeCsvCellFormulaSafe(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number') {
    return Number.isFinite(value) ? String(value) : '';
  }
  const raw = String(value);
  const trimmed = raw.trim();
  const isStrictNumber = trimmed.length > 0 && STRICT_SIGNED_NUMERIC_RE.test(trimmed);
  const safe = !isStrictNumber && CSV_FORMULA_TRIGGER_RE.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe) || safe !== raw) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export interface OsiHandoffV2TableBundle {
  envelope: {
    schemaVersion: 'osi-handoff-v2';
    handoffId: string;
    fromApp: 'pixelogy';
    toApp: string;
    payloadContract: 'osi.table/1';
    mimeType: 'text/csv';
    label: string;
    artifactId: string;
    fileName: string;
    sizeBytes: number;
    rawSha256: string;
    calibration?: {
      status: 'measured' | 'bound' | 'refused';
      umPerPx: number | null;
    };
    provenance: {
      sourceSha256: string;
      rawInputSha256s: string[];
      runId?: string;
      designRef?: string;
    };
    createdAtIso: string;
  };
  envelopeCanonicalJson: string;
  csv: string;
}

function makeUuidV4DeterministicOrRandom(seedHex?: string): string {
  const bytes = new Uint8Array(16);
  if (seedHex && /^[0-9a-f]{32,}$/i.test(seedHex)) {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Number.parseInt(seedHex.slice(i * 2, i * 2 + 2), 16);
    }
  } else if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function makeUuidV7(nowMs = Date.now()): string {
  const bytes = new Uint8Array(16);
  if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  const ts = BigInt(Math.max(0, Math.floor(nowMs)));
  bytes[0] = Number((ts >> 40n) & 0xffn);
  bytes[1] = Number((ts >> 32n) & 0xffn);
  bytes[2] = Number((ts >> 24n) & 0xffn);
  bytes[3] = Number((ts >> 16n) & 0xffn);
  bytes[4] = Number((ts >> 8n) & 0xffn);
  bytes[5] = Number(ts & 0xffn);
  bytes[6] = (bytes[6]! & 0x0f) | 0x70;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

/**
 * Builds a canonical `osi-handoff-v2` (`osi.table/1`, RFC 8785 JCS) bundle from a biological-replicate
 * SuperPlot aggregation result, compliant with `OpenScienceInfra/schemas/handoff.v2.schema.json`.
 */
export function buildOsiHandoffV2TableBundle(params: {
  aggregation: SuperPlotAggregationResult;
  toApp?: string;
  sourceSha256: string;
  rawInputSha256s?: string[];
  umPerPx?: number | null;
  handoffId?: string;
  artifactId?: string;
  fileName?: string;
  createdAtIso?: string;
}): OsiHandoffV2TableBundle {
  const primary = params.aggregation.payload.tables[0]!;
  const header = ['donor', ...primary.columns.map((c) => escapeCsvCellFormulaSafe(c.name))].join(',');
  const rows: string[] = [header];
  for (let r = 0; r < primary.rowTitles.length; r += 1) {
    const donorCell = escapeCsvCellFormulaSafe(primary.rowTitles[r] ?? `donor_${r + 1}`);
    const cells = primary.columns.map((c) => escapeCsvCellFormulaSafe(c.values[r] ?? null));
    rows.push([donorCell, ...cells].join(','));
  }
  const csv = `${rows.join('\n')}\n`;
  const csvBytes = new TextEncoder().encode(csv);
  const rawSha256 = sha256Hex(csvBytes);

  const safeLabel = sanitizeOsiHandoffLabel(
    params.aggregation.payload.studyTitle,
    'Pixelogy Measurements',
  );
  const fileName = params.fileName ?? 'measurements.csv';
  if (
    !fileName ||
    fileName.length > 255 ||
    fileName.startsWith('.') ||
    /[\\/:]/.test(fileName) ||
    fileName === 'envelope.json' ||
    fileName === 'handoff.json'
  ) {
    throw new Error(`Invalid osi-handoff-v2 payload fileName "${fileName}".`);
  }
  if (!/^[0-9a-f]{64}$/.test(params.sourceSha256)) {
    throw new Error('sourceSha256 must be a lowercase 64-hex SHA-256 digest.');
  }
  const rawInputs = (params.rawInputSha256s ?? []).map((h) => h.toLowerCase());
  for (const h of rawInputs) {
    if (!/^[0-9a-f]{64}$/.test(h)) {
      throw new Error(`Invalid rawInputSha256s entry "${h}".`);
    }
  }

  const umValid =
    typeof params.umPerPx === 'number' && Number.isFinite(params.umPerPx) && params.umPerPx > 0
      ? params.umPerPx
      : null;
  const calibration =
    params.umPerPx !== undefined
      ? umValid !== null
        ? { status: 'measured' as const, umPerPx: umValid }
        : { status: 'refused' as const, umPerPx: null }
      : undefined;

  const handoffId =
    params.handoffId && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(params.handoffId)
      ? params.handoffId
      : makeUuidV4DeterministicOrRandom();
  const artifactId =
    params.artifactId && /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(params.artifactId)
      ? params.artifactId
      : makeUuidV7();
  const toApp = (params.toApp ?? 'sigcurve').toLowerCase();
  if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(toApp)) {
    throw new Error(`Invalid osi-handoff-v2 toApp slug "${toApp}".`);
  }

  const envelope: OsiHandoffV2TableBundle['envelope'] = {
    schemaVersion: 'osi-handoff-v2',
    handoffId,
    fromApp: 'pixelogy',
    toApp,
    payloadContract: 'osi.table/1',
    mimeType: 'text/csv',
    label: safeLabel,
    artifactId,
    fileName,
    sizeBytes: csvBytes.byteLength,
    rawSha256,
    ...(calibration ? { calibration } : {}),
    provenance: {
      sourceSha256: params.sourceSha256,
      rawInputSha256s: rawInputs,
    },
    createdAtIso: params.createdAtIso ?? new Date().toISOString(),
  };

  return {
    envelope,
    envelopeCanonicalJson: canonicalJson(envelope),
    csv,
  };
}

async function defaultReadSigCurveRuntime(): Promise<DesktopRuntimeFile | null> {
  if (typeof process === 'undefined' || !process.versions?.node) return null;
  try {
    const fsSync = await import('node:fs');
    const os = await import('node:os');
    const path = await import('node:path');
    const sigDir = path.join(os.homedir(), '.sigcurve');
    if (fsSync.lstatSync(sigDir).isSymbolicLink()) return null;
    const runtimePath = path.join(sigDir, 'desktop-runtime.json');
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

function defaultIsPidAlive(pid: number): boolean {
  if (typeof process === 'undefined' || typeof process.kill !== 'function') return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function defaultSendWebSocket(
  wsUrl: string,
  token: string,
  payload: SigCurveHandoffV1,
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

    const ws = new WS(wsUrl);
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

async function writeAtomicInboxFile(
  payload: SigCurveHandoffV1,
  customInboxDir?: string,
): Promise<string> {
  const fsSync = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');

  const inboxDir = path.resolve(customInboxDir ?? path.join(os.homedir(), '.sigcurve', 'inbox'));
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
            // ignore on restricted filesystems
          }
        }
        continue;
      }
      throw err;
    }
  }

  const ts = new Date().toISOString().replace(/[:.]/g, '-');
  const safeId = payload.handoffId.replace(/[^a-zA-Z0-9_-]/g, '_');
  const filename = `${ts}-${safeId}.sigcurve-handoff.json`;
  const finalPath = path.join(inboxDir, filename);
  try {
    if (fsSync.lstatSync(finalPath).isSymbolicLink()) {
      throw new Error(`SYMLINK_REFUSED: Refusing symlink inbox target "${finalPath}".`);
    }
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
  }

  const tmpPath = `${finalPath}.tmp.${process.pid}.${randomHexNonce()}`;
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
    fsSync.writeFileSync(fd, JSON.stringify(payload, null, 2), 'utf8');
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
  fsSync.renameSync(tmpPath, finalPath);
  return finalPath;
}

async function tryBroadcastChannel(
  payload: SigCurveHandoffV1,
  timeoutMs: number,
  factory?: (name: string) => BroadcastChannelLike,
): Promise<boolean> {
  const create =
    factory ??
    (typeof BroadcastChannel !== 'undefined'
      ? (name: string) => new BroadcastChannel(name) as unknown as BroadcastChannelLike
      : undefined);
  if (!create) return false;

  return new Promise<boolean>((resolve) => {
    const channel = create(SIGCURVE_BROADCAST_CHANNEL);
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        channel.close();
      } catch {
        // ignore
      }
      resolve(ok);
    };

    const timer = setTimeout(() => finish(false), timeoutMs);
    channel.onmessage = (event) => {
      const data = event.data as { type?: string; handoffId?: string; ok?: boolean } | null;
      if (
        data &&
        data.type === 'suite_handoff_ack' &&
        (data.handoffId === undefined || data.handoffId === payload.handoffId) &&
        data.ok === true
      ) {
        finish(true);
      }
    };

    channel.postMessage({
      type: 'suite_handoff',
      protocol: payload.protocol,
      handoffId: payload.handoffId,
      payload,
    });
  });
}

function buildLocalDownloadArtifacts(payload: SigCurveHandoffV1) {
  const safeId = payload.handoffId.replace(/[^a-zA-Z0-9_-]/g, '_');
  const pzfx =
    payload.pzfxXml ?? generatePzfxXml(payload.tables, payload.studyTitle, payload.sourceVersion);
  return {
    jsonFilename: `${safeId}.sigcurve-handoff.json`,
    jsonContent: JSON.stringify(payload, null, 2),
    pzfxFilename: `${safeId}.pzfx`,
    pzfxContent: pzfx,
  };
}

/**
 * Executes the exact 4-tier Open BioSuite SigCurve transport cascade:
 * 1. `ws://127.0.0.1:47841` (authenticated with `~/.sigcurve/desktop-runtime.json`)
 * 2. Atomic `0600` `~/.sigcurve/inbox/*.sigcurve-handoff.json` file writer
 * 3. `BroadcastChannel('biosuite-handoff-v1')` with `300 ms` ACK
 * 4. `< 60 KB` `z1.` URL hash (`#handoff=z1.<deflate-base64url>`), OR local download under `airgapped_local_only` / `> 60 KB`
 */
export async function sendToSigCurve(
  rawPayload: SigCurveHandoffV1,
  options: SendToSigCurveOptions = {},
): Promise<SigCurveTransportResult> {
  const payload = SigCurveHandoffV1Schema.parse(rawPayload);
  const privacyTier: PrivacyTier = options.privacyTier ?? 'open_local_default';
  const wsTimeoutMs = options.wsTimeoutMs ?? 2000;
  const broadcastTimeoutMs = options.broadcastTimeoutMs ?? 300;
  const webBaseUrl = options.webBaseUrl ?? SIGCURVE_DEFAULT_WEB_URL;
  if (!isHttpsOrLoopbackHttpUrl(webBaseUrl)) {
    throw new Error(
      `Invalid SigCurve webBaseUrl "${webBaseUrl}": must use https:// or loopback http://.`,
    );
  }
  const adapter = options.adapter ?? {};
  const attempts: TransportAttemptTrace[] = [];

  // Tier 1: Loopback WebSocket (`ws://127.0.0.1:47841`)
  const readRuntime = adapter.readDesktopRuntime ?? defaultReadSigCurveRuntime;
  const isPidAlive = adapter.isPidAlive ?? defaultIsPidAlive;
  const sendWs = adapter.sendWebSocket ?? defaultSendWebSocket;

  const runtime = await readRuntime();
  if (runtime && isPidAlive(runtime.pid)) {
    const wsUrl = runtime.wsUrl || `ws://127.0.0.1:${BIOSUITE_PORTS.sigcurve}`;
    if (!isLoopbackWsUrl(wsUrl)) {
      attempts.push({
        tier: 'ws_desktop',
        status: 'failed',
        reason: `Rejected non-loopback desktop runtime wsUrl "${wsUrl}".`,
      });
    } else {
      try {
        const ok = await sendWs(wsUrl, runtime.handoffToken, payload, wsTimeoutMs);
        if (ok) {
          attempts.push({ tier: 'ws_desktop', status: 'succeeded' });
          return { delivered: true, tier: 'ws_desktop', attempts, wsUrl };
        }
        attempts.push({ tier: 'ws_desktop', status: 'failed', reason: 'No positive ACK before timeout.' });
      } catch (err) {
        attempts.push({
          tier: 'ws_desktop',
          status: 'failed',
          reason: err instanceof Error ? err.message : String(err),
        });
      }
    }
  } else {
    attempts.push({
      tier: 'ws_desktop',
      status: 'skipped',
      reason: runtime ? `Stale PID ${runtime.pid} in desktop-runtime.json.` : 'No active SigCurve desktop runtime.',
    });
  }

  // Tier 2: `~/.sigcurve/inbox/` atomic 0600 file writer (Node/Tauri host)
  const canWriteInbox =
    adapter.enableInboxFile !== false &&
    (Boolean(adapter.inboxDir) || (typeof process !== 'undefined' && Boolean(process.versions?.node)));
  if (canWriteInbox) {
    try {
      const inboxFilePath = await writeAtomicInboxFile(payload, adapter.inboxDir);
      attempts.push({ tier: 'inbox_file', status: 'succeeded' });
      return { delivered: true, tier: 'inbox_file', attempts, inboxFilePath };
    } catch (err) {
      attempts.push({
        tier: 'inbox_file',
        status: 'failed',
        reason: err instanceof Error ? err.message : String(err),
      });
    }
  } else {
    attempts.push({ tier: 'inbox_file', status: 'skipped', reason: 'Filesystem inbox disabled in browser mode.' });
  }

  // Tier 3: `BroadcastChannel('biosuite-handoff-v1')` 300 ms ACK
  try {
    const acked = await tryBroadcastChannel(payload, broadcastTimeoutMs, adapter.createBroadcastChannel);
    if (acked) {
      attempts.push({ tier: 'broadcast_channel', status: 'succeeded' });
      return { delivered: true, tier: 'broadcast_channel', attempts };
    }
    attempts.push({
      tier: 'broadcast_channel',
      status: 'failed',
      reason: `No BroadcastChannel ACK within ${broadcastTimeoutMs} ms.`,
    });
  } catch (err) {
    attempts.push({
      tier: 'broadcast_channel',
      status: 'failed',
      reason: err instanceof Error ? err.message : String(err),
    });
  }

  // Tier 4: `< 60 KB` `z1.` URL hash OR air-gapped local download
  if (privacyTier === 'airgapped_local_only') {
    attempts.push({
      tier: 'url_hash',
      status: 'skipped',
      reason: 'External SigCurve URL hash blocked by AIRGAPPED_LOCAL_ONLY privacy shield.',
    });
    attempts.push({ tier: 'local_download', status: 'succeeded' });
    return {
      delivered: true,
      tier: 'local_download',
      attempts,
      downloadArtifacts: buildLocalDownloadArtifacts(payload),
    };
  }

  try {
    // Strip optional pzfxXml when encoding URL hash so compact tables easily stay under 60 KB
    const compactPayload: SigCurveHandoffV1 = { ...payload };
    delete compactPayload.pzfxXml;
    const z1Payload = encodeZ1Handoff(compactPayload, Z1_URL_HANDOFF_MAX_BYTES);
    const handoffUrl = `${webBaseUrl.replace(/#.*$/, '')}#handoff=${z1Payload}`;
    attempts.push({ tier: 'url_hash', status: 'succeeded' });
    return {
      delivered: true,
      tier: 'url_hash',
      attempts,
      handoffUrl,
      z1Payload,
      z1Bytes: z1Payload.length,
    };
  } catch (err) {
    attempts.push({
      tier: 'url_hash',
      status: 'failed',
      reason: err instanceof Error ? err.message : String(err),
    });
    attempts.push({ tier: 'local_download', status: 'succeeded' });
    return {
      delivered: true,
      tier: 'local_download',
      attempts,
      downloadArtifacts: buildLocalDownloadArtifacts(payload),
    };
  }
}
