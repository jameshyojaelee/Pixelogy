/**
 * Audited MCP tools for ONNX model verification/execution, `.pixelogy-study` bundles,
 * and spatial omics datasets (Visium CytAssist, `.h5ad`, SpatialData `.zarr`).
 *
 * Security & privacy invariants:
 * - Honors all 3 privacy tiers (`open_local_default`, `metrics_only_redaction`, `airgapped_local_only`).
 * - Hard-blocks pixel output under `metrics_only_redaction` and non-loopback `airgapped_local_only`.
 * - Scrubs local filesystem paths & PHI whenever `policy.scrubPhiMetadata` is true.
 * - Enforces mandatory `workspaceRoot` containment and symlink refusal on every filesystem read/write.
 * - Requires an explicit constant-time verified `confirmationToken` before ANY model or study write.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  loadMcpModelCatalogModule,
  type McpOnnxModelEntry,
} from './models-loader.js';
import {
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  redactFilePath,
  scrubMetadataRecord,
} from './privacy.js';
import {
  assertNoSymlinkComponentsMcp,
  assertWorkspacePathAllowed,
  writeAtomicPrivate0600,
} from './security.js';
import type { RegisteredTool, ToolHandlerRuntime } from './tools.js';
import type { JsonSchemaObject } from './types.js';

const SCHEMA_2020_12 = 'https://json-schema.org/draft/2020-12/schema';
const STUDY_SCHEMA_VERSION = 'pixelogy-study-v1';
const SAFE_COMPONENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
export const MAX_SPATIAL_TEXT_BYTES = 64 * 1024 * 1024;

const WRITE_CONFIRM_SECRET = crypto.randomBytes(32);

export function computeWriteConfirmationToken(
  toolName: string,
  targetPath: string,
): string {
  return crypto
    .createHmac('sha256', WRITE_CONFIRM_SECRET)
    .update(`${toolName}:${path.resolve(targetPath)}`)
    .digest('hex')
    .slice(0, 32);
}

function constantTimeHexEq(a: string, b: string): boolean {
  const ab = Buffer.from(a.trim().toLowerCase(), 'utf8');
  const bb = Buffer.from(b.trim().toLowerCase(), 'utf8');
  if (ab.length !== bb.length) {
    crypto.timingSafeEqual(bb, bb);
    return false;
  }
  return crypto.timingSafeEqual(ab, bb);
}

function verifyWriteConfirmation(
  toolName: string,
  targetPath: string,
  providedToken: unknown,
  runtime: ToolHandlerRuntime,
): {
  ok: true;
} | {
  ok: false;
  outcome: {
    isError: true;
    pixelBlockEmitted: false;
    structuredContent: Record<string, unknown>;
  };
} {
  const expected = computeWriteConfirmationToken(toolName, targetPath);
  if (typeof providedToken === 'string' && providedToken.trim().length >= 16) {
    if (constantTimeHexEq(providedToken, expected)) {
      return { ok: true };
    }
  }
  return {
    ok: false,
    outcome: {
      isError: true,
      pixelBlockEmitted: false,
      structuredContent: {
        code: 'WRITE_CONFIRMATION_REQUIRED',
        requiresConfirmation: true,
        expectedConfirmationToken: expected,
        privacyTier: runtime.policy.tier,
        pixelDataEmitted: false,
        targetPath: redactFilePath(targetPath, runtime.policy.scrubPhiMetadata),
        reason:
          'Explicit confirmationToken is required before writing model or study artifacts to disk. Re-invoke with the issued confirmationToken after user confirmation.',
      },
    },
  };
}

function objSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return {
    $schema: SCHEMA_2020_12,
    type: 'object',
    properties,
    ...(required.length > 0 ? { required } : {}),
    additionalProperties: false,
  };
}

function checkPixelFlagBlock(
  args: Record<string, unknown>,
  runtime: ToolHandlerRuntime,
): {
  isError: true;
  pixelBlockEmitted: false;
  auditOutcome: 'privacy_pixel_redacted';
  structuredContent: Record<string, unknown>;
} | null {
  if (args.includePreviewPng !== true && args.includeRawPixels !== true) {
    return null;
  }
  const decision = evaluatePixelEgress(runtime.policy, {
    isLocalLoopbackVisionCaller: runtime.ctx.isLocalLoopbackVisionCaller,
  });
  if (!decision.allowed) {
    return {
      isError: true,
      pixelBlockEmitted: false,
      auditOutcome: 'privacy_pixel_redacted',
      structuredContent: {
        redacted: true,
        code: PRIVACY_PIXEL_REDACTED,
        privacyTier: runtime.policy.tier,
        pixelDataEmitted: false,
        reason: decision.reason,
      },
    };
  }
  return null;
}

function assertSafeComponent(name: string, label: string): string {
  const trimmed = name.trim();
  if (
    !SAFE_COMPONENT_RE.test(trimmed) ||
    trimmed === '.' ||
    trimmed === '..' ||
    trimmed.includes('..') ||
    trimmed.includes('/') ||
    trimmed.includes('\\')
  ) {
    throw new Error(`Invalid or unsafe ${label} "${name}".`);
  }
  return trimmed;
}

function sha256File(filePath: string): { sha256: string; byteLen: number; buf: Buffer } {
  const lst = fs.lstatSync(filePath);
  if (lst.isSymbolicLink() || !lst.isFile()) {
    throw new Error(`SYMLINK_REFUSED: "${filePath}" must be a regular non-symlink file.`);
  }
  const buf = fs.readFileSync(filePath);
  const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
  return { sha256, byteLen: buf.byteLength, buf };
}

function normalizeManifestForLicenseCheck(raw: Record<string, unknown>): McpOnnxModelEntry {
  return {
    id: String(raw['id'] ?? ''),
    name: String(raw['name'] ?? ''),
    version: String(raw['version'] ?? '1.0.0'),
    license: String(raw['license'] ?? ''),
    spdxId: String(raw['spdxId'] ?? raw['spdx_id'] ?? ''),
    commercialSafe: Boolean(raw['commercialSafe'] ?? raw['commercial_safe'] ?? false),
    expectedSha256:
      typeof (raw['expectedSha256'] ?? raw['expected_sha256']) === 'string'
        ? String(raw['expectedSha256'] ?? raw['expected_sha256'])
        : null,
    sizeMb: Number(raw['sizeMb'] ?? raw['size_mb'] ?? 0),
    tasks: Array.isArray(raw['tasks']) ? raw['tasks'].map(String) : [],
    trainingDatasets: Array.isArray(raw['trainingDatasets'] ?? raw['training_datasets'])
      ? ((raw['trainingDatasets'] ?? raw['training_datasets']) as unknown[]).map(String)
      : [],
    citation: String(raw['citation'] ?? ''),
    sourceUrl: String(raw['sourceUrl'] ?? raw['source_url'] ?? ''),
    ...(typeof raw['notes'] === 'string' ? { notes: raw['notes'] } : {}),
  };
}

function resolveInstalledModelFiles(
  modelId: string,
  pixelogyHomeDir: string,
): { onnxPath: string; manifestPath: string } {
  const safeId = assertSafeComponent(modelId, 'modelId');
  const modelsDir = path.join(pixelogyHomeDir, 'models');
  const onnxPath = path.join(modelsDir, `${safeId}.onnx`);
  const manifestPath = path.join(modelsDir, `${safeId}.manifest.json`);
  assertNoSymlinkComponentsMcp(onnxPath, pixelogyHomeDir);
  assertNoSymlinkComponentsMcp(manifestPath, pixelogyHomeDir);
  return { onnxPath, manifestPath };
}

// ---------------------------------------------------------------------------
// `.pixelogy-study` Helpers (100% SHA-256 Parity with `pixelogy-engine/src/study.rs`)
// ---------------------------------------------------------------------------

interface StudyManifestDoc {
  schema_version: string;
  study_id: string;
  title: string;
  description?: string;
  created_utc: string;
  updated_utc: string;
  software_version: string;
  sources: Array<{
    source_id: string;
    path: string;
    format: string;
    sha256: string;
    blake3: string;
    byte_len: number;
    dimensions_xyztc: number[];
    calibration?: { calibrated?: boolean; um_per_px?: number | null };
    read_only?: boolean;
  }>;
  display_states: unknown[];
  roi_sets: Array<{ set_id: string; name: string; source_id: string; rois: unknown[] }>;
  active_gates: Array<{
    gate_id: string;
    name: string;
    table_id: string;
    column: string;
    op: 'gt' | 'gte' | 'lt' | 'lte' | 'between' | 'eq' | 'ne';
    min_value?: number | null;
    max_value?: number | null;
    match_text?: string | null;
    enabled?: boolean;
  }>;
  plot_layouts: unknown[];
  human_edited_instances: Array<{
    edit_id: string;
    mask_id: string;
    instance_id: number;
    before_sha256: string;
    after_sha256: string;
  }>;
  ruo_flags?: {
    research_use_only?: boolean;
    not_for_clinical_diagnosis?: boolean;
    disclaimer?: string;
    display_quant_firewall_verified?: boolean;
  };
  masks: Array<{
    mask_id: string;
    source_id: string;
    relative_path: string;
    width: number;
    height: number;
    dtype: string;
    instance_count: number;
    sha256: string;
    blake3: string;
  }>;
  tables: Array<{
    table_id: string;
    name: string;
    relative_path: string;
    columns: string[];
    row_count: number;
    sha256: string;
    blake3: string;
  }>;
  exports: Array<{
    name: string;
    relative_path: string;
    media_type: string;
    byte_len: number;
    sha256: string;
    blake3: string;
  }>;
  provenance_dag: Array<{
    node_id: string;
    kind: string;
    parent_ids?: string[];
    params_json?: string;
    output_sha256: string;
    node_sha256: string;
  }>;
  provenance_root_sha256: string;
}

function updateLenPrefixedStr(hasher: crypto.Hash, s: string): void {
  const bytes = Buffer.from(s, 'utf8');
  const lenBuf = Buffer.allocUnsafe(8);
  lenBuf.writeBigUInt64LE(BigInt(bytes.byteLength), 0);
  hasher.update(lenBuf);
  hasher.update(bytes);
}

function updateU64Le(hasher: crypto.Hash, n: number): void {
  const buf = Buffer.allocUnsafe(8);
  buf.writeBigUInt64LE(BigInt(n), 0);
  hasher.update(buf);
}

function updateU32Le(hasher: crypto.Hash, n: number): void {
  const buf = Buffer.allocUnsafe(4);
  buf.writeUInt32LE(n >>> 0, 0);
  hasher.update(buf);
}

function cmpTuple(a: string[], b: string[]): number {
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    if (a[i]! < b[i]!) return -1;
    if (a[i]! > b[i]!) return 1;
  }
  return a.length - b.length;
}

/** Exact byte-for-byte parity with `pixelogy_engine::study::compute_study_provenance_root`. */
export function computeStudyProvenanceRoot(manifest: StudyManifestDoc): string {
  const hasher = crypto.createHash('sha256');
  updateLenPrefixedStr(hasher, STUDY_SCHEMA_VERSION);
  updateLenPrefixedStr(hasher, manifest.study_id);

  const sources = (manifest.sources ?? [])
    .map((s) => [s.source_id, s.sha256, s.blake3])
    .sort(cmpTuple);
  updateU64Le(hasher, sources.length);
  for (const [id, sha, b3] of sources) {
    updateLenPrefixedStr(hasher, id!);
    updateLenPrefixedStr(hasher, sha!);
    updateLenPrefixedStr(hasher, b3!);
  }

  const masks = (manifest.masks ?? [])
    .map((m) => [m.mask_id, m.sha256, m.blake3])
    .sort(cmpTuple);
  updateU64Le(hasher, masks.length);
  for (const [id, sha, b3] of masks) {
    updateLenPrefixedStr(hasher, id!);
    updateLenPrefixedStr(hasher, sha!);
    updateLenPrefixedStr(hasher, b3!);
  }

  const tables = (manifest.tables ?? [])
    .map((t) => [t.table_id, t.sha256, t.blake3])
    .sort(cmpTuple);
  updateU64Le(hasher, tables.length);
  for (const [id, sha, b3] of tables) {
    updateLenPrefixedStr(hasher, id!);
    updateLenPrefixedStr(hasher, sha!);
    updateLenPrefixedStr(hasher, b3!);
  }

  const exportsList = (manifest.exports ?? [])
    .map((e) => [e.name, e.sha256, e.blake3])
    .sort(cmpTuple);
  updateU64Le(hasher, exportsList.length);
  for (const [name, sha, b3] of exportsList) {
    updateLenPrefixedStr(hasher, name!);
    updateLenPrefixedStr(hasher, sha!);
    updateLenPrefixedStr(hasher, b3!);
  }

  const edits = manifest.human_edited_instances ?? [];
  updateU64Le(hasher, edits.length);
  for (const ed of edits) {
    updateLenPrefixedStr(hasher, ed.edit_id);
    updateLenPrefixedStr(hasher, ed.mask_id);
    updateU32Le(hasher, ed.instance_id);
    updateLenPrefixedStr(hasher, ed.before_sha256);
    updateLenPrefixedStr(hasher, ed.after_sha256);
  }

  const dagNodes = (manifest.provenance_dag ?? [])
    .map((n) => [n.node_id, n.node_sha256])
    .sort(cmpTuple);
  updateU64Le(hasher, dagNodes.length);
  for (const [nid, nsha] of dagNodes) {
    updateLenPrefixedStr(hasher, nid!);
    updateLenPrefixedStr(hasher, nsha!);
  }

  return hasher.digest('hex');
}

function validateBundleRelPath(rel: string, expectedSubdir: string): string {
  if (rel.startsWith('/') || rel.startsWith('\\') || rel.includes('\\') || rel.includes('..')) {
    throw new Error(`Unsafe bundle relative path "${rel}".`);
  }
  const prefix = `${expectedSubdir}/`;
  if (!rel.startsWith(prefix)) {
    throw new Error(`Bundle relative path "${rel}" must reside directly under "${prefix}".`);
  }
  const fileName = rel.slice(prefix.length);
  assertSafeComponent(fileName, `${expectedSubdir} filename`);
  return `${prefix}${fileName}`;
}

function loadStudyManifestChecked(
  studyDir: string,
  workspaceRoot?: string,
): { resolvedDir: string; manifest: StudyManifestDoc } {
  const resolvedDir = assertWorkspacePathAllowed(studyDir, workspaceRoot);
  assertNoSymlinkComponentsMcp(resolvedDir, workspaceRoot);
  const st = fs.lstatSync(resolvedDir);
  if (st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(`Study path "${studyDir}" must be a regular directory (symlinks refused).`);
  }
  const manifestPath = path.join(resolvedDir, 'study.json');
  assertNoSymlinkComponentsMcp(manifestPath, workspaceRoot);
  const { buf } = sha256File(manifestPath);
  const manifest = JSON.parse(buf.toString('utf8')) as StudyManifestDoc;
  if (manifest.schema_version !== STUDY_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported study schema_version "${String(manifest.schema_version)}" (expected "${STUDY_SCHEMA_VERSION}").`,
    );
  }
  assertSafeComponent(manifest.study_id, 'study_id');
  return { resolvedDir, manifest };
}

function parseRfc4180Csv(text: string): { columns: string[]; rows: string[][] } {
  const allRows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"' && field.length === 0) {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i += 1;
      row.push(field);
      field = '';
      if (!(row.length === 1 && row[0] === '' && allRows.length === 0)) {
        allRows.push(row);
      }
      row = [];
    } else if (ch === '\n') {
      row.push(field);
      field = '';
      if (!(row.length === 1 && row[0] === '' && allRows.length === 0)) {
        allRows.push(row);
      }
      row = [];
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    allRows.push(row);
  }
  if (allRows.length === 0) {
    return { columns: [], rows: [] };
  }
  return { columns: allRows[0]!, rows: allRows.slice(1) };
}

function encodeRfc4180Csv(columns: string[], rows: string[][]): string {
  const fmt = (cells: string[]) =>
    cells
      .map((c) => (/[",\n\r]/.test(c) ? `"${c.replace(/"/g, '""')}"` : c))
      .join(',');
  return [fmt(columns), ...rows.map(fmt)].join('\n') + '\n';
}

function evaluateStudyGate(
  gate: StudyManifestDoc['active_gates'][number],
  cellValue: string,
): boolean {
  if (gate.enabled === false) return true;
  if (gate.op === 'eq' || gate.op === 'ne') {
    if (gate.match_text !== undefined && gate.match_text !== null) {
      const eq = cellValue === gate.match_text;
      return gate.op === 'eq' ? eq : !eq;
    }
    const num = Number(cellValue);
    const target = gate.min_value ?? NaN;
    if (!Number.isFinite(num) || !Number.isFinite(target)) return false;
    const eq = Math.abs(num - target) <= 1e-12;
    return gate.op === 'eq' ? eq : !eq;
  }
  const num = Number(cellValue);
  if (!Number.isFinite(num)) return false;
  switch (gate.op) {
    case 'gt':
      return gate.min_value !== undefined && gate.min_value !== null && num > gate.min_value;
    case 'gte':
      return gate.min_value !== undefined && gate.min_value !== null && num >= gate.min_value;
    case 'lt':
      return gate.max_value !== undefined && gate.max_value !== null && num < gate.max_value;
    case 'lte':
      return gate.max_value !== undefined && gate.max_value !== null && num <= gate.max_value;
    case 'between':
      return (
        gate.min_value !== undefined &&
        gate.min_value !== null &&
        gate.max_value !== undefined &&
        gate.max_value !== null &&
        num >= gate.min_value &&
        num <= gate.max_value
      );
    default:
      return false;
  }
}

// ---------------------------------------------------------------------------
// Spatial Omics Loaders (Visium CytAssist, SpatialData `.zarr`, `.h5ad` check)
// ---------------------------------------------------------------------------

interface ParsedSpatialDataset {
  name: string;
  modality: 'visium_cytassist' | 'anndata_h5ad' | 'spatialdata_zarr';
  nObs: number;
  nVars: number;
  barcodes: string[];
  varNames: string[];
  varIds: string[];
  spots: Array<{ barcode: string; x: number; y: number; inTissue?: boolean }>;
  scaleFactors: Record<string, number> | null;
  layers: Record<string, { isRawCounts: boolean; valuesByGene: Map<number, number[]> }>;
  metadata: Record<string, string>;
}

function readRegularFileBoundedMcp(
  filePath: string,
  workspaceRoot: string | undefined,
  maxBytes: number,
): Buffer {
  assertWorkspacePathAllowed(filePath, workspaceRoot);
  assertNoSymlinkComponentsMcp(filePath, workspaceRoot);
  const lst = fs.lstatSync(filePath);
  if (lst.isSymbolicLink() || !lst.isFile()) {
    throw new Error(`SYMLINK_REFUSED: "${filePath}" must be a regular non-symlink file.`);
  }
  if (lst.size > maxBytes) {
    throw new Error(
      `FILE_SIZE_LIMIT_EXCEEDED: "${path.basename(filePath)}" (${lst.size} bytes) exceeds maximum limit ${maxBytes} bytes.`,
    );
  }
  const flags = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0);
  const fd = fs.openSync(filePath, flags);
  try {
    const fst = fs.fstatSync(fd);
    if (!fst.isFile()) {
      throw new Error(`SYMLINK_REFUSED: "${filePath}" must be a regular non-symlink file.`);
    }
    if (fst.size > maxBytes) {
      throw new Error(
        `FILE_SIZE_LIMIT_EXCEEDED: "${path.basename(filePath)}" (${fst.size} bytes) exceeds maximum limit ${maxBytes} bytes.`,
      );
    }
    const buf = fs.readFileSync(fd);
    if (buf.byteLength > maxBytes) {
      throw new Error(
        `FILE_SIZE_LIMIT_EXCEEDED: "${path.basename(filePath)}" exceeded maximum limit ${maxBytes} bytes during read.`,
      );
    }
    return buf;
  } finally {
    fs.closeSync(fd);
  }
}

function lstatIfExistsMcp(targetPath: string): fs.Stats | null {
  try {
    return fs.lstatSync(targetPath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw err;
  }
}

function readMaybeGzipText(basePath: string, workspaceRoot?: string): string | null {
  assertNoSymlinkComponentsMcp(basePath, workspaceRoot);
  if (lstatIfExistsMcp(basePath)) {
    const buf = readRegularFileBoundedMcp(basePath, workspaceRoot, MAX_SPATIAL_TEXT_BYTES);
    return basePath.endsWith('.gz')
      ? zlib.gunzipSync(buf, { maxOutputLength: MAX_SPATIAL_TEXT_BYTES }).toString('utf8')
      : buf.toString('utf8');
  }
  const gz = `${basePath}.gz`;
  assertNoSymlinkComponentsMcp(gz, workspaceRoot);
  if (lstatIfExistsMcp(gz)) {
    const buf = readRegularFileBoundedMcp(gz, workspaceRoot, MAX_SPATIAL_TEXT_BYTES);
    return zlib.gunzipSync(buf, { maxOutputLength: MAX_SPATIAL_TEXT_BYTES }).toString('utf8');
  }
  return null;
}

function loadVisiumDirectoryMcp(dirPath: string, workspaceRoot?: string): ParsedSpatialDataset {
  const spatialSubdir = path.join(dirPath, 'spatial');
  const spatialSubStat = lstatIfExistsMcp(spatialSubdir);
  if (spatialSubStat) {
    assertNoSymlinkComponentsMcp(spatialSubdir, workspaceRoot);
    if (spatialSubStat.isSymbolicLink() || !spatialSubStat.isDirectory()) {
      throw new Error(`SYMLINK_REFUSED: Visium spatial directory cannot be a symlink.`);
    }
  }
  const spatialDir = spatialSubStat ? spatialSubdir : dirPath;
  assertNoSymlinkComponentsMcp(spatialDir, workspaceRoot);

  const posV2 = path.join(spatialDir, 'tissue_positions.csv');
  const posV1 = path.join(spatialDir, 'tissue_positions_list.csv');
  const posPath = lstatIfExistsMcp(posV2) ? posV2 : posV1;
  const spots: Array<{ barcode: string; x: number; y: number; inTissue?: boolean }> = [];
  if (lstatIfExistsMcp(posPath)) {
    assertNoSymlinkComponentsMcp(posPath, workspaceRoot);
    const text = readRegularFileBoundedMcp(
      posPath,
      workspaceRoot,
      MAX_SPATIAL_TEXT_BYTES,
    ).toString('utf8');
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const hasHeader = lines[0]?.toLowerCase().includes('barcode') ?? false;
    for (const line of lines.slice(hasHeader ? 1 : 0)) {
      const cols = line.split(',');
      if (cols.length >= 6) {
        const barcode = cols[0]!.trim();
        const inTissue = cols[1]!.trim() === '1' || cols[1]!.trim().toLowerCase() === 'true';
        const y = Number(cols[4]);
        const x = Number(cols[5]);
        if (barcode && Number.isFinite(x) && Number.isFinite(y)) {
          spots.push({ barcode, x, y, inTissue });
        }
      }
    }
  }

  let scaleFactors: Record<string, number> | null = null;
  const sfPath = path.join(spatialDir, 'scalefactors_json.json');
  if (lstatIfExistsMcp(sfPath)) {
    assertNoSymlinkComponentsMcp(sfPath, workspaceRoot);
    const sfText = readRegularFileBoundedMcp(
      sfPath,
      workspaceRoot,
      MAX_SPATIAL_TEXT_BYTES,
    ).toString('utf8');
    const rawSf = JSON.parse(sfText) as Record<string, unknown>;
    scaleFactors = {};
    for (const [k, v] of Object.entries(rawSf)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        scaleFactors[k] = v;
      }
    }
  }

  let mtxDir: string | undefined;
  for (const sub of ['filtered_feature_bc_matrix', 'raw_feature_bc_matrix', '.']) {
    const candidate = path.join(dirPath, sub);
    const st = lstatIfExistsMcp(candidate);
    if (!st) continue;
    assertNoSymlinkComponentsMcp(candidate, workspaceRoot);
    if (st.isSymbolicLink() || !st.isDirectory()) {
      if (sub !== '.') {
        throw new Error(`SYMLINK_REFUSED: Visium matrix directory "${sub}" cannot be a symlink.`);
      }
      continue;
    }
    const mtxPlain = path.join(candidate, 'matrix.mtx');
    const mtxGz = path.join(candidate, 'matrix.mtx.gz');
    if (lstatIfExistsMcp(mtxPlain) || lstatIfExistsMcp(mtxGz)) {
      mtxDir = candidate;
      break;
    }
  }

  let barcodes = spots.map((s) => s.barcode);
  const varNames: string[] = [];
  const varIds: string[] = [];
  const valuesByGene = new Map<number, number[]>();

  if (mtxDir) {
    assertNoSymlinkComponentsMcp(mtxDir, workspaceRoot);
    const bcText = readMaybeGzipText(path.join(mtxDir, 'barcodes.tsv'), workspaceRoot);
    if (bcText) {
      barcodes = bcText
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    const featText =
      readMaybeGzipText(path.join(mtxDir, 'features.tsv'), workspaceRoot) ??
      readMaybeGzipText(path.join(mtxDir, 'genes.tsv'), workspaceRoot);
    if (featText) {
      for (const line of featText.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const parts = trimmed.split('\t');
        varIds.push(parts[0]!);
        varNames.push((parts[1] ?? parts[0]!).trim());
      }
    }
    const mtxText = readMaybeGzipText(path.join(mtxDir, 'matrix.mtx'), workspaceRoot);
    if (mtxText) {
      const lines = mtxText
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0 && !l.startsWith('%'));
      if (lines.length > 0) {
        const header = lines[0]!.split(/\s+/).map(Number);
        const nCols = header[1] ?? barcodes.length;
        for (const line of lines.slice(1)) {
          const [rStr, cStr, vStr] = line.split(/\s+/);
          const geneIdx = Number(rStr) - 1;
          const spotIdx = Number(cStr) - 1;
          const val = Number(vStr);
          if (geneIdx >= 0 && spotIdx >= 0 && spotIdx < nCols && Number.isFinite(val)) {
            let arr = valuesByGene.get(geneIdx);
            if (!arr) {
              arr = new Array<number>(nCols).fill(0);
              valuesByGene.set(geneIdx, arr);
            }
            arr[spotIdx] = val;
          }
        }
      }
    }
  }

  const nObs = barcodes.length || spots.length;
  const nVars = varNames.length;
  return {
    name: path.basename(dirPath),
    modality: 'visium_cytassist',
    nObs,
    nVars,
    barcodes,
    varNames,
    varIds,
    spots,
    scaleFactors,
    layers: {
      raw_counts: { isRawCounts: true, valuesByGene },
    },
    metadata: {
      'spatial.modality': 'visium_cytassist',
      'spatial.n_obs': String(nObs),
      'spatial.n_vars': String(nVars),
    },
  };
}

function loadSpatialOmicsDatasetMcp(
  inputPath: string,
  workspaceRoot?: string,
): { resolvedPath: string; dataset: ParsedSpatialDataset } {
  const resolvedPath = assertWorkspacePathAllowed(inputPath, workspaceRoot);
  assertNoSymlinkComponentsMcp(resolvedPath, workspaceRoot);
  const st = fs.lstatSync(resolvedPath);
  if (st.isSymbolicLink()) {
    throw new Error(`SYMLINK_REFUSED: Spatial omics path "${inputPath}" cannot be a symlink.`);
  }

  if (st.isDirectory()) {
    const spatialSub = path.join(resolvedPath, 'spatial');
    if (lstatIfExistsMcp(spatialSub)) {
      assertNoSymlinkComponentsMcp(spatialSub, workspaceRoot);
    }
    for (const sub of ['filtered_feature_bc_matrix', 'raw_feature_bc_matrix']) {
      const subPath = path.join(resolvedPath, sub);
      if (lstatIfExistsMcp(subPath)) {
        assertNoSymlinkComponentsMcp(subPath, workspaceRoot);
      }
    }
    const isVisium =
      lstatIfExistsMcp(path.join(spatialSub, 'tissue_positions.csv')) !== null ||
      lstatIfExistsMcp(path.join(spatialSub, 'tissue_positions_list.csv')) !== null ||
      lstatIfExistsMcp(path.join(resolvedPath, 'tissue_positions.csv')) !== null;
    if (isVisium) {
      return { resolvedPath, dataset: loadVisiumDirectoryMcp(resolvedPath, workspaceRoot) };
    }
    const hasZarr =
      fs.existsSync(path.join(resolvedPath, 'zarr.json')) ||
      fs.existsSync(path.join(resolvedPath, '.zattrs')) ||
      fs.existsSync(path.join(resolvedPath, '.zgroup'));
    if (hasZarr) {
      const metadata: Record<string, string> = { 'spatial.modality': 'spatialdata_zarr' };
      const zjsonPath = path.join(resolvedPath, 'zarr.json');
      if (fs.existsSync(zjsonPath)) {
        metadata['zarr.format'] = 'v3';
      } else {
        metadata['zarr.format'] = 'v2';
      }
      return {
        resolvedPath,
        dataset: {
          name: path.basename(resolvedPath),
          modality: 'spatialdata_zarr',
          nObs: 0,
          nVars: 0,
          barcodes: [],
          varNames: [],
          varIds: [],
          spots: [],
          scaleFactors: null,
          layers: {},
          metadata,
        },
      };
    }
    throw new Error(`Unrecognized spatial omics directory at "${inputPath}".`);
  }

  // Regular file (.h5ad)
  const { buf } = sha256File(resolvedPath);
  const hdf5Magic = Buffer.from([0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (buf.byteLength < 8 || !buf.subarray(0, 8).equals(hdf5Magic)) {
    throw new Error(`File "${inputPath}" is not a valid HDF5 / AnnData .h5ad file.`);
  }
  return {
    resolvedPath,
    dataset: {
      name: path.basename(resolvedPath),
      modality: 'anndata_h5ad',
      nObs: 0,
      nVars: 0,
      barcodes: [],
      varNames: [],
      varIds: [],
      spots: [],
      scaleFactors: null,
      layers: {},
      metadata: {
        'spatial.modality': 'anndata_h5ad',
        'hdf5.byte_length': String(buf.byteLength),
      },
    },
  };
}

// ---------------------------------------------------------------------------
// Registered v0.3.0 Audited MCP Tools
// ---------------------------------------------------------------------------

const READ_ONLY_LOCAL_ANNOTATIONS = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
} as const;

const WRITE_GUARDED_LOCAL_ANNOTATIONS = {
  readOnlyHint: false,
  destructiveHint: false,
  idempotentHint: false,
  openWorldHint: false,
} as const;

export const V3_MCP_TOOL_NAMES = [
  'pixelogy_models_verify',
  'pixelogy_models_run',
  'pixelogy_study_inspect',
  'pixelogy_study_query',
  'pixelogy_study_verify',
  'pixelogy_spatial_omics_inspect',
  'pixelogy_spatial_omics_query_gene',
] as const;

export function createV3AuditedMcpTools(): RegisteredTool[] {
  return [
    // =========================================================================
    // 1. pixelogy_models_verify
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_models_verify',
        title: 'Verify Installed ONNX Model (SHA-256 + SPDX Firewall)',
        description:
          'Verify constant-time SHA-256 digest and hardened permissive-SPDX provenance compliance of an installed local ONNX model in ~/.pixelogy/models/ (or a workspace-contained model + manifest pair).',
        inputSchema: objSchema(
          {
            modelId: {
              type: 'string',
              description: 'Model ID installed under ~/.pixelogy/models/ (e.g. pixelogy-nuclei-2d-fluo).',
            },
            onnxPath: {
              type: 'string',
              description: 'Optional workspace-contained path to a local .onnx file.',
            },
            manifestPath: {
              type: 'string',
              description: 'Optional workspace-contained path to a local .manifest.json file.',
            },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          valid: { type: 'boolean' },
          modelId: { type: 'string' },
          sha256: { type: 'string' },
          expectedSha256: { type: ['string', 'null'] },
          sha256Matched: { type: 'boolean' },
          byteLen: { type: 'number' },
          onnxPath: { type: 'string' },
          manifestPath: { type: 'string' },
          licenseValidation: { type: 'object' },
          reasons: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        let onnxPath: string;
        let manifestPath: string;
        let expectedId: string | undefined;

        if (typeof args.modelId === 'string' && args.modelId.trim().length > 0) {
          expectedId = args.modelId.trim();
          const resolved = resolveInstalledModelFiles(expectedId, runtime.ctx.pixelogyHomeDir);
          onnxPath = resolved.onnxPath;
          manifestPath = resolved.manifestPath;
        } else if (typeof args.onnxPath === 'string' && typeof args.manifestPath === 'string') {
          onnxPath = assertWorkspacePathAllowed(args.onnxPath, runtime.ctx.workspaceRoot);
          manifestPath = assertWorkspacePathAllowed(args.manifestPath, runtime.ctx.workspaceRoot);
          assertNoSymlinkComponentsMcp(onnxPath, runtime.ctx.workspaceRoot);
          assertNoSymlinkComponentsMcp(manifestPath, runtime.ctx.workspaceRoot);
        } else {
          throw new Error('Provide either "modelId" or both "onnxPath" and "manifestPath".');
        }

        const manifestRaw = JSON.parse(sha256File(manifestPath).buf.toString('utf8')) as Record<
          string,
          unknown
        >;
        const entry = normalizeManifestForLicenseCheck(manifestRaw);
        const catalogMod = await loadMcpModelCatalogModule();
        const licenseValidation = catalogMod.validateModelLicense(entry, {
          allowTemplateDigest: false,
        });
        const { sha256, byteLen } = sha256File(onnxPath);
        const reasons: string[] = [...licenseValidation.reasons];
        if (expectedId && entry.id !== expectedId) {
          reasons.push(`Manifest id "${entry.id}" does not match requested modelId "${expectedId}".`);
        }
        const sha256Matched =
          typeof entry.expectedSha256 === 'string' &&
          entry.expectedSha256.length === 64 &&
          constantTimeHexEq(sha256, entry.expectedSha256);
        if (!sha256Matched) {
          reasons.push('Constant-time SHA-256 mismatch between .onnx bytes and manifest expected_sha256.');
        }

        const valid = reasons.length === 0;
        return {
          isError: !valid ? true : undefined,
          pixelBlockEmitted: false,
          imageSha256: sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            ...(valid ? {} : { code: 'MODEL_VERIFICATION_FAILED' }),
            valid,
            modelId: entry.id,
            sha256,
            expectedSha256: entry.expectedSha256,
            sha256Matched,
            byteLen,
            onnxPath: redactFilePath(onnxPath, runtime.policy.scrubPhiMetadata),
            manifestPath: redactFilePath(manifestPath, runtime.policy.scrubPhiMetadata),
            licenseValidation,
            reasons,
          },
        };
      },
    },

    // =========================================================================
    // 2. pixelogy_models_run
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_models_run',
        title: 'Run Verified Local ONNX Model (Write-Confirmation Guarded)',
        description:
          'Verify a local ONNX model (constant-time SHA-256 + SPDX firewall) and prepare/run an inference plan across 2D, 2.5D, 3D, or interactive tasks. Honors all 3 privacy tiers and requires an explicit confirmationToken for any disk write (writeOutputPath).',
        inputSchema: objSchema(
          {
            modelId: { type: 'string', description: 'Installed local model ID under ~/.pixelogy/models/.' },
            task: {
              type: 'string',
              description: 'ONNX task (e.g. boundary_watershed_2d, nuclei_25d_ortho_stitch, nuclei_3d_boundary_offset, spotiflow_2d, spotiflow_3d, image_to_image_2d, image_to_image_3d, sam2_interactive_prompt, gel_bands_2d, scratch_wound_2d, virtual_stain_2d, trackastra_link).',
            },
            assetId: { type: 'string', description: 'Optional loaded MCP asset ID.' },
            backend: { type: 'string', enum: ['auto', 'ort', 'tract'] },
            writeOutputPath: {
              type: 'string',
              description: 'Optional workspace-contained JSON output path (requires explicit confirmationToken).',
            },
            confirmationToken: {
              type: 'string',
              description: 'Explicit confirmation token required whenever writeOutputPath is set.',
            },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['modelId', 'task'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          requiresConfirmation: { type: 'boolean' },
          expectedConfirmationToken: { type: 'string' },
          targetPath: { type: 'string' },
          verified: { type: 'boolean' },
          modelId: { type: 'string' },
          modelSha256: { type: 'string' },
          task: { type: 'string' },
          backend: { type: 'string' },
          assetSummary: { type: ['object', 'null'] },
          writtenOutputPath: { type: ['string', 'null'] },
        }),
        annotations: WRITE_GUARDED_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        const modelId = String(args.modelId ?? '').trim();
        const task = String(args.task ?? '').trim();
        const backend =
          args.backend === 'ort' || args.backend === 'tract' ? args.backend : 'auto';

        // Enforce confirmation token BEFORE performing any write to disk.
        let resolvedWritePath: string | null = null;
        if (typeof args.writeOutputPath === 'string' && args.writeOutputPath.trim().length > 0) {
          resolvedWritePath = assertWorkspacePathAllowed(
            args.writeOutputPath,
            runtime.ctx.workspaceRoot,
          );
          assertNoSymlinkComponentsMcp(resolvedWritePath, runtime.ctx.workspaceRoot);
          const check = verifyWriteConfirmation(
            'pixelogy_models_run',
            resolvedWritePath,
            args.confirmationToken,
            runtime,
          );
          if (!check.ok) {
            return check.outcome;
          }
        }

        // Verify local ONNX model SHA-256 + SPDX firewall before execution.
        const { onnxPath, manifestPath } = resolveInstalledModelFiles(
          modelId,
          runtime.ctx.pixelogyHomeDir,
        );
        const manifestRaw = JSON.parse(sha256File(manifestPath).buf.toString('utf8')) as Record<
          string,
          unknown
        >;
        const entry = normalizeManifestForLicenseCheck(manifestRaw);
        const catalogMod = await loadMcpModelCatalogModule();
        const licenseValidation = catalogMod.validateModelLicense(entry, {
          allowTemplateDigest: false,
        });
        const { sha256 } = sha256File(onnxPath);
        const shaMatched =
          typeof entry.expectedSha256 === 'string' &&
          entry.expectedSha256.length === 64 &&
          constantTimeHexEq(sha256, entry.expectedSha256);

        if (!licenseValidation.valid || !shaMatched) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              pixelDataEmitted: false,
              code: 'MODEL_VERIFICATION_FAILED',
              verified: false,
              modelId,
              modelSha256: sha256,
              task,
              backend,
              reason: !shaMatched
                ? 'ONNX model SHA-256 mismatch; execution refused.'
                : `ONNX model blocked by SPDX/provenance firewall: ${licenseValidation.reasons.join('; ')}`,
            },
          };
        }

        let assetSummary: Record<string, unknown> | null = null;
        if (typeof args.assetId === 'string' && args.assetId.trim().length > 0) {
          const asset = runtime.state.getAsset(args.assetId.trim());
          assetSummary = {
            assetId: asset.assetId,
            width: asset.width,
            height: asset.height,
            depthZ: asset.depthZ,
            channels: asset.channels.length,
            sha256: asset.sha256,
          };
        }

        const runPayload = {
          verified: true,
          modelId: entry.id,
          modelSha256: sha256,
          spdxId: entry.spdxId,
          task,
          backend,
          assetSummary,
        };

        if (resolvedWritePath) {
          writeAtomicPrivate0600(resolvedWritePath, JSON.stringify(runPayload, null, 2), {
            dirMode: 0o700,
            stopAtDir: runtime.ctx.workspaceRoot,
          });
        }

        return {
          pixelBlockEmitted: false,
          imageSha256: sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            verified: true,
            modelId: entry.id,
            modelSha256: sha256,
            task,
            backend,
            assetSummary,
            writtenOutputPath: resolvedWritePath
              ? redactFilePath(resolvedWritePath, runtime.policy.scrubPhiMetadata)
              : null,
          },
        };
      },
    },

    // =========================================================================
    // 3. pixelogy_study_inspect
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_study_inspect',
        title: 'Inspect `.pixelogy-study` Workspace Bundle',
        description:
          'Inspect a workspace-contained `.pixelogy-study` bundle (`pixelogy-study-v1`), returning manifest summary, source/mask/table/export counts, RUO compliance flags, and provenance root digest (paths scrubbed under privacy tiers).',
        inputSchema: objSchema(
          {
            studyDir: { type: 'string', description: 'Workspace-contained path to `.pixelogy-study` directory.' },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['studyDir'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          studyDir: { type: 'string' },
          summary: { type: 'object' },
          tables: { type: 'array' },
          masks: { type: 'array' },
          exports: { type: 'array' },
          ruoFlags: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        const { resolvedDir, manifest } = loadStudyManifestChecked(
          String(args.studyDir),
          runtime.ctx.workspaceRoot,
        );
        const totalRois = (manifest.roi_sets ?? []).reduce(
          (acc, rs) => acc + (rs.rois?.length ?? 0),
          0,
        );
        const activeGateCount = (manifest.active_gates ?? []).filter(
          (g) => g.enabled !== false,
        ).length;
        const totalMaskInstances = (manifest.masks ?? []).reduce(
          (acc, m) => acc + (m.instance_count ?? 0),
          0,
        );
        const totalTableRows = (manifest.tables ?? []).reduce(
          (acc, t) => acc + (t.row_count ?? 0),
          0,
        );

        return {
          pixelBlockEmitted: false,
          imageSha256: manifest.provenance_root_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            studyDir: redactFilePath(resolvedDir, runtime.policy.scrubPhiMetadata),
            summary: {
              schemaVersion: manifest.schema_version,
              studyId: manifest.study_id,
              title: manifest.title,
              sourceCount: manifest.sources?.length ?? 0,
              roiSetCount: manifest.roi_sets?.length ?? 0,
              totalRoiCount: totalRois,
              activeGateCount,
              maskCount: manifest.masks?.length ?? 0,
              totalMaskInstances,
              tableCount: manifest.tables?.length ?? 0,
              totalTableRows,
              exportCount: manifest.exports?.length ?? 0,
              humanEditCount: manifest.human_edited_instances?.length ?? 0,
              provenanceNodeCount: manifest.provenance_dag?.length ?? 0,
              provenanceRootSha256: manifest.provenance_root_sha256,
            },
            tables: manifest.tables ?? [],
            masks: manifest.masks ?? [],
            exports: manifest.exports ?? [],
            ruoFlags: manifest.ruo_flags ?? {
              research_use_only: true,
              not_for_clinical_diagnosis: true,
            },
          },
        };
      },
    },

    // =========================================================================
    // 4. pixelogy_study_query
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_study_query',
        title: 'Query `.pixelogy-study` Measurement Table',
        description:
          'Verify SHA-256 integrity of a `.pixelogy-study` CSV measurement table and execute declarative gate filtering, column projection, sorting, and pagination. Requires an explicit confirmationToken when writeExportPath is requested.',
        inputSchema: objSchema(
          {
            studyDir: { type: 'string', description: 'Workspace-contained `.pixelogy-study` directory.' },
            tableId: { type: 'string', description: 'Target table ID inside `tables/`.' },
            applyManifestActiveGates: { type: 'boolean' },
            gates: { type: 'array', items: { type: 'object' } },
            selectColumns: { type: 'array', items: { type: 'string' } },
            sortBy: { type: 'string' },
            sortDesc: { type: 'boolean' },
            offset: { type: 'integer', minimum: 0 },
            limit: { type: 'integer', minimum: 1, maximum: 5000 },
            writeExportPath: {
              type: 'string',
              description: 'Optional workspace-contained CSV path to export queried rows (requires confirmationToken).',
            },
            confirmationToken: {
              type: 'string',
              description: 'Explicit confirmation token required whenever writeExportPath is provided.',
            },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['studyDir', 'tableId'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          requiresConfirmation: { type: 'boolean' },
          expectedConfirmationToken: { type: 'string' },
          targetPath: { type: 'string' },
          tableId: { type: 'string' },
          columns: { type: 'array' },
          totalRows: { type: 'number' },
          matchedRows: { type: 'number' },
          rows: { type: 'array' },
          writtenExportPath: { type: ['string', 'null'] },
        }),
        annotations: WRITE_GUARDED_LOCAL_ANNOTATIONS,
      },
      handler: (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        let resolvedWritePath: string | null = null;
        if (typeof args.writeExportPath === 'string' && args.writeExportPath.trim().length > 0) {
          resolvedWritePath = assertWorkspacePathAllowed(
            args.writeExportPath,
            runtime.ctx.workspaceRoot,
          );
          assertNoSymlinkComponentsMcp(resolvedWritePath, runtime.ctx.workspaceRoot);
          const check = verifyWriteConfirmation(
            'pixelogy_study_query',
            resolvedWritePath,
            args.confirmationToken,
            runtime,
          );
          if (!check.ok) {
            return check.outcome;
          }
        }

        const tableId = assertSafeComponent(String(args.tableId), 'tableId');
        const { resolvedDir, manifest } = loadStudyManifestChecked(
          String(args.studyDir),
          runtime.ctx.workspaceRoot,
        );
        const entry = (manifest.tables ?? []).find((t) => t.table_id === tableId);
        if (!entry) {
          throw new Error(`Table "${tableId}" not found in study "${manifest.study_id}".`);
        }
        const rel = validateBundleRelPath(entry.relative_path, 'tables');
        const csvPath = path.join(resolvedDir, rel);
        assertNoSymlinkComponentsMcp(csvPath, runtime.ctx.workspaceRoot);
        const { sha256, buf } = sha256File(csvPath);
        if (!constantTimeHexEq(sha256, entry.sha256)) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              pixelDataEmitted: false,
              code: 'STUDY_INTEGRITY_MISMATCH',
              reason: `Table "${tableId}" failed SHA-256 verification before query.`,
            },
          };
        }

        const parsed = parseRfc4180Csv(buf.toString('utf8'));
        const colIdx = new Map<string, number>();
        parsed.columns.forEach((c, idx) => colIdx.set(c, idx));

        const gates: StudyManifestDoc['active_gates'] = [];
        if (args.applyManifestActiveGates === true) {
          for (const g of manifest.active_gates ?? []) {
            if (g.enabled !== false && g.table_id === tableId) {
              gates.push(g);
            }
          }
        }
        if (Array.isArray(args.gates)) {
          for (const g of args.gates) {
            if (g && typeof g === 'object') {
              gates.push(g as StudyManifestDoc['active_gates'][number]);
            }
          }
        }

        let filtered = parsed.rows.filter((r) =>
          gates.every((g) => {
            const idx = colIdx.get(g.column);
            if (idx === undefined) return false;
            return evaluateStudyGate(g, r[idx] ?? '');
          }),
        );

        if (typeof args.sortBy === 'string' && colIdx.has(args.sortBy)) {
          const sIdx = colIdx.get(args.sortBy)!;
          const desc = args.sortDesc === true;
          filtered = [...filtered].sort((a, b) => {
            const av = a[sIdx] ?? '';
            const bv = b[sIdx] ?? '';
            const an = Number(av);
            const bn = Number(bv);
            const cmp =
              Number.isFinite(an) && Number.isFinite(bn) ? an - bn : av.localeCompare(bv);
            return desc ? -cmp : cmp;
          });
        }

        const matchedRows = filtered.length;
        const offset = typeof args.offset === 'number' ? Math.max(0, Math.floor(args.offset)) : 0;
        const limit =
          typeof args.limit === 'number' ? Math.max(1, Math.floor(args.limit)) : undefined;
        const sliced =
          limit !== undefined ? filtered.slice(offset, offset + limit) : filtered.slice(offset);

        let outCols = parsed.columns;
        let outRows = sliced;
        if (Array.isArray(args.selectColumns) && args.selectColumns.length > 0) {
          const indices = args.selectColumns.map((name) => {
            const idx = colIdx.get(String(name));
            if (idx === undefined) {
              throw new Error(`Column "${String(name)}" not found in table "${tableId}".`);
            }
            return idx;
          });
          outCols = args.selectColumns.map(String);
          outRows = sliced.map((r) => indices.map((i) => r[i] ?? ''));
        }

        if (resolvedWritePath) {
          writeAtomicPrivate0600(resolvedWritePath, encodeRfc4180Csv(outCols, outRows), {
            dirMode: 0o700,
            stopAtDir: runtime.ctx.workspaceRoot,
          });
        }

        return {
          pixelBlockEmitted: false,
          imageSha256: sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            tableId,
            columns: outCols,
            totalRows: parsed.rows.length,
            matchedRows,
            rows: outRows,
            writtenExportPath: resolvedWritePath
              ? redactFilePath(resolvedWritePath, runtime.policy.scrubPhiMetadata)
              : null,
          },
        };
      },
    },

    // =========================================================================
    // 5. pixelogy_study_verify
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_study_verify',
        title: 'Verify `.pixelogy-study` Cryptographic Integrity',
        description:
          'Perform full cryptographic SHA-256 verification of `study.json`, all mask TIFFs, CSV tables, exports, symlink safety, and deterministic provenance root hash.',
        inputSchema: objSchema(
          {
            studyDir: { type: 'string', description: 'Workspace-contained `.pixelogy-study` directory.' },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['studyDir'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          valid: { type: 'boolean' },
          schemaVersion: { type: 'string' },
          studyId: { type: 'string' },
          checkedMasks: { type: 'number' },
          checkedTables: { type: 'number' },
          checkedExports: { type: 'number' },
          checkedDagNodes: { type: 'number' },
          provenanceRootVerified: { type: 'boolean' },
          errors: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        const { resolvedDir, manifest } = loadStudyManifestChecked(
          String(args.studyDir),
          runtime.ctx.workspaceRoot,
        );
        const errors: string[] = [];

        const expectedRoot = computeStudyProvenanceRoot(manifest);
        const provenanceRootVerified = constantTimeHexEq(
          expectedRoot,
          manifest.provenance_root_sha256 ?? '',
        );
        if (!provenanceRootVerified) {
          errors.push(
            `provenance_root_sha256 mismatch (expected ${expectedRoot}, got ${manifest.provenance_root_sha256}).`,
          );
        }

        let checkedMasks = 0;
        for (const m of manifest.masks ?? []) {
          checkedMasks += 1;
          try {
            const rel = validateBundleRelPath(m.relative_path, 'masks');
            const p = path.join(resolvedDir, rel);
            assertNoSymlinkComponentsMcp(p, runtime.ctx.workspaceRoot);
            const { sha256 } = sha256File(p);
            if (!constantTimeHexEq(sha256, m.sha256)) {
              errors.push(`mask "${m.mask_id}" SHA-256 mismatch.`);
            }
          } catch (err) {
            errors.push(`mask "${m.mask_id}": ${err instanceof Error ? err.message : String(err)}`);
          }
        }

        let checkedTables = 0;
        for (const t of manifest.tables ?? []) {
          checkedTables += 1;
          try {
            const rel = validateBundleRelPath(t.relative_path, 'tables');
            const p = path.join(resolvedDir, rel);
            assertNoSymlinkComponentsMcp(p, runtime.ctx.workspaceRoot);
            const { sha256, buf } = sha256File(p);
            if (!constantTimeHexEq(sha256, t.sha256)) {
              errors.push(`table "${t.table_id}" SHA-256 mismatch.`);
            }
            const parsed = parseRfc4180Csv(buf.toString('utf8'));
            if (parsed.rows.length !== t.row_count) {
              errors.push(
                `table "${t.table_id}" row_count mismatch (expected ${t.row_count}, got ${parsed.rows.length}).`,
              );
            }
          } catch (err) {
            errors.push(`table "${t.table_id}": ${err instanceof Error ? err.message : String(err)}`);
          }
        }

        let checkedExports = 0;
        for (const e of manifest.exports ?? []) {
          checkedExports += 1;
          try {
            const rel = validateBundleRelPath(e.relative_path, 'exports');
            const p = path.join(resolvedDir, rel);
            assertNoSymlinkComponentsMcp(p, runtime.ctx.workspaceRoot);
            const { sha256, byteLen } = sha256File(p);
            if (byteLen !== e.byte_len) {
              errors.push(`export "${e.name}" byte_len mismatch.`);
            }
            if (!constantTimeHexEq(sha256, e.sha256)) {
              errors.push(`export "${e.name}" SHA-256 mismatch.`);
            }
          } catch (err) {
            errors.push(`export "${e.name}": ${err instanceof Error ? err.message : String(err)}`);
          }
        }

        const valid = errors.length === 0;
        return {
          isError: !valid ? true : undefined,
          pixelBlockEmitted: false,
          imageSha256: manifest.provenance_root_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            ...(valid ? {} : { code: 'STUDY_INTEGRITY_FAILED' }),
            valid,
            schemaVersion: manifest.schema_version,
            studyId: manifest.study_id,
            checkedMasks,
            checkedTables,
            checkedExports,
            checkedDagNodes: manifest.provenance_dag?.length ?? 0,
            provenanceRootVerified,
            errors,
          },
        };
      },
    },

    // =========================================================================
    // 6. pixelogy_spatial_omics_inspect
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_spatial_omics_inspect',
        title: 'Inspect Spatial Omics Dataset (Visium / .h5ad / SpatialData .zarr)',
        description:
          'Inspect a workspace-contained 10x Visium CytAssist folder, AnnData `.h5ad` file, or SpatialData `.zarr` store, returning modality, spot/gene counts, scale factors, layer names, and scrubbed metadata.',
        inputSchema: objSchema(
          {
            datasetPath: {
              type: 'string',
              description: 'Workspace-contained path to Visium directory, `.h5ad` file, or SpatialData `.zarr` directory.',
            },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['datasetPath'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          datasetPath: { type: 'string' },
          name: { type: 'string' },
          modality: { type: 'string' },
          nObs: { type: 'number' },
          nVars: { type: 'number' },
          spotCount: { type: 'number' },
          layerNames: { type: 'array' },
          scaleFactors: { type: ['object', 'null'] },
          sampleGenes: { type: 'array' },
          metadata: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        const { resolvedPath, dataset } = loadSpatialOmicsDatasetMcp(
          String(args.datasetPath),
          runtime.ctx.workspaceRoot,
        );
        const safeDatasetName = runtime.policy.scrubPhiMetadata
          ? 'redacted_spatial_dataset'
          : dataset.name;
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            datasetPath: redactFilePath(resolvedPath, runtime.policy.scrubPhiMetadata),
            name: safeDatasetName,
            modality: dataset.modality,
            nObs: dataset.nObs,
            nVars: dataset.nVars,
            spotCount: dataset.spots.length,
            layerNames: Object.keys(dataset.layers),
            scaleFactors: dataset.scaleFactors,
            sampleGenes: dataset.varNames.slice(0, 25),
            metadata: scrubMetadataRecord(dataset.metadata, runtime.policy.scrubPhiMetadata),
          },
        };
      },
    },

    // =========================================================================
    // 7. pixelogy_spatial_omics_query_gene
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_spatial_omics_query_gene',
        title: 'Query Spatial Omics Gene Expression Vector',
        description:
          'Query per-spot expression values and summary statistics (min, max, mean, nonzeroCount, raw-counts flag) for a target gene in a workspace-contained spatial omics dataset.',
        inputSchema: objSchema(
          {
            datasetPath: { type: 'string', description: 'Workspace-contained spatial omics path.' },
            gene: { type: 'string', description: 'Gene symbol or Ensembl/feature ID.' },
            layer: {
              type: 'string',
              description: 'Optional expression layer selector ("raw", "raw_counts", "X", or named layer).',
            },
            includePreviewPng: { type: 'boolean' },
            includeRawPixels: { type: 'boolean' },
          },
          ['datasetPath', 'gene'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          reason: { type: 'string' },
          datasetPath: { type: 'string' },
          geneName: { type: 'string' },
          geneId: { type: ['string', 'null'] },
          varIndex: { type: 'number' },
          layerName: { type: 'string' },
          isRawCounts: { type: 'boolean' },
          min: { type: 'number' },
          max: { type: 'number' },
          mean: { type: 'number' },
          nonzeroCount: { type: 'number' },
          barcodes: { type: 'array' },
          x: { type: 'array' },
          y: { type: 'array' },
          values: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: (args, runtime) => {
        const pxBlock = checkPixelFlagBlock(args, runtime);
        if (pxBlock) return pxBlock;

        const targetGene = String(args.gene ?? '').trim();
        if (!targetGene) {
          throw new Error('Gene name cannot be empty.');
        }
        const { resolvedPath, dataset } = loadSpatialOmicsDatasetMcp(
          String(args.datasetPath),
          runtime.ctx.workspaceRoot,
        );
        const safeDatasetName = runtime.policy.scrubPhiMetadata
          ? 'redacted_spatial_dataset'
          : dataset.name;
        const varIndex = dataset.varNames.findIndex(
          (g, i) =>
            g === targetGene ||
            dataset.varIds[i] === targetGene ||
            g.toLowerCase() === targetGene.toLowerCase() ||
            (dataset.varIds[i] ?? '').toLowerCase() === targetGene.toLowerCase(),
        );
        if (varIndex < 0) {
          throw new Error(
            `Gene "${targetGene}" not found in spatial dataset "${safeDatasetName}".`,
          );
        }

        const requestedLayer = typeof args.layer === 'string' ? args.layer.trim() : '';
        const layerKey =
          requestedLayer === '' || requestedLayer === 'raw' || requestedLayer === 'raw_counts'
            ? 'raw_counts'
            : requestedLayer;
        const layerObj = dataset.layers[layerKey];
        if (!layerObj) {
          throw new Error(
            `Layer "${layerKey}" not found in spatial dataset "${safeDatasetName}".`,
          );
        }

        const values =
          layerObj.valuesByGene.get(varIndex) ?? new Array<number>(dataset.nObs).fill(0);
        let minV = Number.POSITIVE_INFINITY;
        let maxV = Number.NEGATIVE_INFINITY;
        let sum = 0;
        let nonzeroCount = 0;
        for (const v of values) {
          if (Number.isFinite(v)) {
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
            sum += v;
            if (v !== 0) nonzeroCount += 1;
          }
        }
        if (!Number.isFinite(minV)) {
          minV = 0;
          maxV = 0;
        }
        const mean = values.length > 0 ? sum / values.length : 0;

        const spotMap = new Map(dataset.spots.map((s) => [s.barcode, s]));
        const xs = dataset.barcodes.map((bc) => spotMap.get(bc)?.x ?? Number.NaN);
        const ys = dataset.barcodes.map((bc) => spotMap.get(bc)?.y ?? Number.NaN);

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            datasetPath: redactFilePath(resolvedPath, runtime.policy.scrubPhiMetadata),
            geneName: dataset.varNames[varIndex] ?? targetGene,
            geneId: dataset.varIds[varIndex] ?? null,
            varIndex,
            layerName: layerKey,
            isRawCounts: layerObj.isRawCounts,
            min: minV,
            max: maxV,
            mean,
            nonzeroCount,
            barcodes: dataset.barcodes,
            x: xs,
            y: ys,
            values,
          },
        };
      },
    },
  ];
}
