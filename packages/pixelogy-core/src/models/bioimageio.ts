/**
 * Clean-room BioImage.IO `rdf.yaml` model descriptor parser and provenance gate,
 * matching Rust `pixelogy_engine::onnx::parse_bioimageio_rdf_yaml`.
 *
 * Extracts `name`, `license`, `inputs`, `outputs`, `weights.onnx.source`,
 * `weights.onnx.sha256`, `preprocessing`, `test_inputs`, and `test_outputs`,
 * then enforces Pixelogy's strict permissive SPDX allowlist and restricted-dataset
 * firewall via `validateModelLicense`.
 *
 * - Default (`allowResearchOnlyNoncommercial = false`): blocks non-commercial
 *   licenses (CC-BY-NC, Research-Use-Only) and restricted datasets (TissueNet,
 *   MoNuSeg, PanNuke, LIVECell, Cellpose, DeepCell, etc.), stamping
 *   `provenanceTier: 'permissive_verified_upstream'` and `commercialSafe: true`.
 * - Opt-in (`allowResearchOnlyNoncommercial = true`): still unconditionally blocks
 *   copyleft (GPL/LGPL/AGPL/CC-BY-SA/ShareAlike), invalid/placeholder SHA-256,
 *   and non-HTTPS URLs, while permitting non-commercial research models with
 *   `provenanceTier: 'community_bioimageio'` and `commercialSafe: false`.
 */

import {
  ALLOWED_MODEL_SPDX_IDS,
  MAX_MODEL_ID_LEN,
  isSafeModelId,
  normalizeAuditText,
  validateModelLicense,
  type ModelLicenseValidation,
  type ModelProvenanceTier,
  type OnnxModelEntry,
} from './catalog.js';
import { OnnxLicenseViolationError } from './onnx-runner.js';

export interface BioImageIoTensorSpec {
  readonly name: string;
  readonly axes?: string;
  readonly preprocessing: readonly string[];
}

export interface BioImageIoParseOptions {
  /**
   * When true, permits non-commercial research-only models (e.g. CC-BY-NC-4.0 or
   * research-only training datasets) with `provenanceTier: 'community_bioimageio'`
   * and `commercialSafe: false`. Copyleft (GPL/LGPL/AGPL/CC-BY-SA) and integrity
   * failures remain unconditionally blocked.
   */
  readonly allowResearchOnlyNoncommercial?: boolean;
}

export interface BioImageIoParseResult {
  readonly id: string;
  readonly name: string;
  readonly license: string;
  readonly inputs: readonly BioImageIoTensorSpec[];
  readonly outputs: readonly BioImageIoTensorSpec[];
  readonly onnxSourceUrl: string;
  readonly onnxSha256: string;
  readonly preprocessing: readonly string[];
  readonly testInputs: readonly string[];
  readonly testOutputs: readonly string[];
  readonly provenanceTier: ModelProvenanceTier;
  readonly commercialSafe: boolean;
  readonly manifest: OnnxModelEntry;
  readonly validation: ModelLicenseValidation;
}

type SimpleYaml =
  | { readonly kind: 'null' }
  | { readonly kind: 'scalar'; readonly value: string }
  | { readonly kind: 'seq'; readonly items: readonly SimpleYaml[] }
  | { readonly kind: 'map'; readonly entries: ReadonlyMap<string, SimpleYaml> };

interface YamlLine {
  readonly indent: number;
  readonly content: string;
  readonly rawAfterIndent: string;
}

function asScalar(node: SimpleYaml | undefined): string | undefined {
  return node?.kind === 'scalar' ? node.value : undefined;
}

function asSeq(node: SimpleYaml | undefined): readonly SimpleYaml[] | undefined {
  return node?.kind === 'seq' ? node.items : undefined;
}

function asMap(node: SimpleYaml | undefined): ReadonlyMap<string, SimpleYaml> | undefined {
  return node?.kind === 'map' ? node.entries : undefined;
}

function getField(node: SimpleYaml | undefined, key: string): SimpleYaml | undefined {
  return asMap(node)?.get(key);
}

function stripYamlComment(line: string): string {
  let inSingle = false;
  let inDouble = false;
  let prevWs = true;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]!;
    if (ch === '\\' && inDouble) {
      i += 1;
      prevWs = false;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      prevWs = false;
    } else if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      prevWs = false;
    } else if (ch === '#' && !inSingle && !inDouble && prevWs) {
      return line.slice(0, i).trimEnd();
    } else {
      prevWs = ch === ' ' || ch === '\t';
    }
  }
  return line.trimEnd();
}

function unquoteYamlScalar(raw: string): string {
  const s = raw.trim();
  if (s.length >= 2 && s.startsWith('"') && s.endsWith('"')) {
    const inner = s.slice(1, -1);
    let out = '';
    for (let i = 0; i < inner.length; i += 1) {
      const ch = inner[i]!;
      if (ch === '\\' && i + 1 < inner.length) {
        const next = inner[i + 1]!;
        i += 1;
        if (next === 'n') out += '\n';
        else if (next === 't') out += '\t';
        else if (next === '"') out += '"';
        else if (next === '\\') out += '\\';
        else out += `\\${next}`;
      } else {
        out += ch;
      }
    }
    return out;
  }
  if (s.length >= 2 && s.startsWith("'") && s.endsWith("'")) {
    return s.slice(1, -1).replace(/''/g, "'");
  }
  return s;
}

function splitYamlFlowItems(inner: string): string[] {
  const items: string[] = [];
  let cur = '';
  let inSingle = false;
  let inDouble = false;
  let depth = 0;
  let prevEscape = false;

  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i]!;
    if (prevEscape) {
      cur += ch;
      prevEscape = false;
      continue;
    }
    if (ch === '\\' && inDouble) {
      cur += ch;
      prevEscape = true;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      cur += ch;
    } else if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      cur += ch;
    } else if (!inSingle && !inDouble) {
      if (ch === '[' || ch === '{') {
        depth += 1;
        cur += ch;
      } else if (ch === ']' || ch === '}') {
        depth = Math.max(0, depth - 1);
        cur += ch;
      } else if (ch === ',' && depth === 0) {
        const t = cur.trim();
        if (t.length > 0) items.push(t);
        cur = '';
      } else {
        cur += ch;
      }
    } else {
      cur += ch;
    }
  }
  const tail = cur.trim();
  if (tail.length > 0) items.push(tail);
  return items;
}

function splitYamlKeyVal(s: string): [string, string] | null {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i]!;
    if (ch === '\\' && inDouble) {
      i += 1;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
    } else if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
    } else if (ch === ':' && !inSingle && !inDouble) {
      const next = s[i + 1];
      if (next === undefined || next === ' ' || next === '\t') {
        const key = unquoteYamlScalar(s.slice(0, i).trim());
        const val = s.slice(i + 1).trim();
        if (key.length > 0) {
          return [key, val];
        }
      }
    }
  }
  return null;
}

function parseYamlInlineValue(raw: string): SimpleYaml {
  const s = raw.trim();
  if (!s || s === 'null' || s === '~') {
    return { kind: 'null' };
  }
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1);
    return {
      kind: 'seq',
      items: splitYamlFlowItems(inner).map(parseYamlInlineValue),
    };
  }
  if (s.startsWith('{') && s.endsWith('}')) {
    const inner = s.slice(1, -1);
    const entries = new Map<string, SimpleYaml>();
    for (const item of splitYamlFlowItems(inner)) {
      const kv = splitYamlKeyVal(item);
      if (kv) {
        entries.set(kv[0], parseYamlInlineValue(kv[1]));
      }
    }
    return { kind: 'map', entries };
  }
  return { kind: 'scalar', value: unquoteYamlScalar(s) };
}

function parseYamlBlockScalar(
  lines: readonly YamlLine[],
  state: { pos: number },
  minIndent: number,
): SimpleYaml {
  const parts: string[] = [];
  while (state.pos < lines.length && lines[state.pos]!.indent >= minIndent) {
    parts.push(lines[state.pos]!.rawAfterIndent);
    state.pos += 1;
  }
  return { kind: 'scalar', value: parts.join(' ') };
}

function parseYamlBlock(
  lines: readonly YamlLine[],
  state: { pos: number },
  minIndent: number,
): SimpleYaml {
  if (state.pos >= lines.length || lines[state.pos]!.indent < minIndent) {
    return { kind: 'null' };
  }
  const baseIndent = lines[state.pos]!.indent;
  const firstContent = lines[state.pos]!.content;

  if (firstContent === '-' || firstContent.startsWith('- ')) {
    const items: SimpleYaml[] = [];
    while (state.pos < lines.length && lines[state.pos]!.indent === baseIndent) {
      const content = lines[state.pos]!.content;
      if (content !== '-' && !content.startsWith('- ')) break;
      const rest = content.length > 2 ? content.slice(2).trim() : '';
      state.pos += 1;

      if (!rest) {
        if (state.pos < lines.length && lines[state.pos]!.indent > baseIndent) {
          items.push(parseYamlBlock(lines, state, baseIndent + 1));
        } else {
          items.push({ kind: 'null' });
        }
      } else {
        const kv = splitYamlKeyVal(rest);
        if (kv) {
          const [k, v] = kv;
          const entries = new Map<string, SimpleYaml>();
          const itemIndent = baseIndent + 2;
          let firstVal: SimpleYaml;
          if (!v) {
            firstVal =
              state.pos < lines.length && lines[state.pos]!.indent > itemIndent
                ? parseYamlBlock(lines, state, itemIndent + 1)
                : { kind: 'null' };
          } else if (v === '|' || v === '>' || v === '|-' || v === '>-') {
            firstVal = parseYamlBlockScalar(lines, state, itemIndent + 1);
          } else {
            firstVal = parseYamlInlineValue(v);
          }
          entries.set(k, firstVal);

          while (state.pos < lines.length && lines[state.pos]!.indent >= itemIndent) {
            if (lines[state.pos]!.indent > itemIndent) {
              state.pos += 1;
              continue;
            }
            const lineContent = lines[state.pos]!.content;
            if (lineContent === '-' || lineContent.startsWith('- ')) break;
            const mkv = splitYamlKeyVal(lineContent);
            if (mkv) {
              const [mk, mv] = mkv;
              state.pos += 1;
              let mval: SimpleYaml;
              if (!mv) {
                mval =
                  state.pos < lines.length && lines[state.pos]!.indent > itemIndent
                    ? parseYamlBlock(lines, state, itemIndent + 1)
                    : { kind: 'null' };
              } else if (mv === '|' || mv === '>' || mv === '|-' || mv === '>-') {
                mval = parseYamlBlockScalar(lines, state, itemIndent + 1);
              } else {
                mval = parseYamlInlineValue(mv);
              }
              entries.set(mk, mval);
            } else {
              state.pos += 1;
            }
          }
          items.push({ kind: 'map', entries });
        } else {
          items.push(parseYamlInlineValue(rest));
        }
      }
    }
    return { kind: 'seq', items };
  }

  const entries = new Map<string, SimpleYaml>();
  while (state.pos < lines.length && lines[state.pos]!.indent === baseIndent) {
    const lineContent = lines[state.pos]!.content;
    if (lineContent === '-' || lineContent.startsWith('- ')) break;
    const kv = splitYamlKeyVal(lineContent);
    if (kv) {
      const [k, v] = kv;
      state.pos += 1;
      let val: SimpleYaml;
      if (!v) {
        val =
          state.pos < lines.length && lines[state.pos]!.indent > baseIndent
            ? parseYamlBlock(lines, state, baseIndent + 1)
            : { kind: 'null' };
      } else if (v === '|' || v === '>' || v === '|-' || v === '>-') {
        val = parseYamlBlockScalar(lines, state, baseIndent + 1);
      } else {
        val = parseYamlInlineValue(v);
      }
      entries.set(k, val);
    } else {
      state.pos += 1;
    }
  }
  return { kind: 'map', entries };
}

function parseSimpleYaml(yamlText: string): SimpleYaml {
  if (!yamlText.trim()) {
    throw new Error('BioImage.IO rdf.yaml input cannot be empty');
  }
  const lines: YamlLine[] = [];
  for (const rawLine of yamlText.split(/\r?\n/)) {
    const stripped = stripYamlComment(rawLine);
    const trimmed = stripped.trim();
    if (!trimmed || trimmed === '---' || trimmed === '...') continue;
    let indent = 0;
    while (indent < rawLine.length && (rawLine[indent] === ' ' || rawLine[indent] === '\t')) {
      indent += 1;
    }
    lines.push({
      indent,
      content: trimmed,
      rawAfterIndent: rawLine.trim(),
    });
  }
  if (lines.length === 0) {
    throw new Error('BioImage.IO rdf.yaml contains no YAML entries');
  }
  const state = { pos: 0 };
  return parseYamlBlock(lines, state, 0);
}

function slugifyBioImageIoId(raw: string): string {
  let out = '';
  let prevDash = false;
  for (const ch of raw) {
    const low = ch.toLowerCase();
    if (/[a-z0-9_.]/.test(low)) {
      out += low;
      prevDash = false;
    } else if (!prevDash && out.length > 0) {
      out += '-';
      prevDash = true;
    }
    if (out.length >= MAX_MODEL_ID_LEN) break;
  }
  const trimmed = out.replace(/^[-.]+|[-.]+$/g, '').replace(/\.\.+/g, '-');
  return trimmed || 'bioimageio-model';
}

function collectYamlStrings(node: SimpleYaml | undefined, out: string[]): void {
  if (!node || node.kind === 'null') return;
  if (node.kind === 'scalar') {
    const t = node.value.trim();
    if (t) out.push(t);
    return;
  }
  if (node.kind === 'seq') {
    for (const item of node.items) collectYamlStrings(item, out);
    return;
  }
  for (const v of node.entries.values()) collectYamlStrings(v, out);
}

function extractBioImageIoTensors(
  node: SimpleYaml | undefined,
  allPreprocessing: string[],
  testTensors: string[],
): BioImageIoTensorSpec[] {
  const seq = asSeq(node);
  if (!seq) return [];
  const specs: BioImageIoTensorSpec[] = [];

  for (let idx = 0; idx < seq.length; idx += 1) {
    const item = seq[idx]!;
    const rawName = (asScalar(getField(item, 'name')) ?? asScalar(getField(item, 'id')) ?? '').trim();
    const name = rawName || `tensor_${idx}`;

    const axesNode = getField(item, 'axes');
    let axes: string | undefined;
    if (axesNode?.kind === 'scalar') {
      const t = axesNode.value.trim();
      if (t) axes = t;
    } else if (axesNode?.kind === 'seq') {
      const parts: string[] = [];
      for (const a of axesNode.items) {
        const s =
          asScalar(a) ?? asScalar(getField(a, 'type')) ?? asScalar(getField(a, 'id'));
        if (s && s.trim()) parts.push(s.trim());
      }
      if (parts.length > 0) axes = parts.join(',');
    }

    const preprocessing: string[] = [];
    const pSeq = asSeq(getField(item, 'preprocessing'));
    if (pSeq) {
      for (const pItem of pSeq) {
        const pname = (
          asScalar(getField(pItem, 'id')) ??
          asScalar(getField(pItem, 'name')) ??
          asScalar(pItem) ??
          ''
        ).trim();
        if (pname) {
          preprocessing.push(pname);
          allPreprocessing.push(pname);
        }
      }
    }

    const tt = asScalar(getField(getField(item, 'test_tensor'), 'source'))?.trim();
    if (tt) testTensors.push(tt);

    specs.push({
      name,
      ...(axes !== undefined ? { axes } : {}),
      preprocessing,
    });
  }

  return specs;
}

function isReasonCopyleftOrStructural(reason: string): boolean {
  const low = reason.toLowerCase();
  return (
    low.includes('gpl') ||
    low.includes('lgpl') ||
    low.includes('agpl') ||
    low.includes('sharealike') ||
    low.includes('by-sa') ||
    low.includes('copyleft') ||
    low.includes('expectedsha256') ||
    low.includes('model id') ||
    low.includes('sourceurl') ||
    low.includes('downloadurl') ||
    low.includes('sizemb') ||
    low.includes('placeholder')
  );
}

/**
 * Parse and provenance-validate a BioImage.IO `rdf.yaml` model descriptor.
 *
 * Throws `Error` on malformed/incomplete descriptors and `OnnxLicenseViolationError`
 * when blocked by Pixelogy's permissive license / dataset provenance firewall.
 */
export function parseBioImageIoRdfYaml(
  yamlText: string,
  options: BioImageIoParseOptions = {},
): BioImageIoParseResult {
  const allowResearchOnlyNoncommercial = Boolean(options.allowResearchOnlyNoncommercial);
  const doc = parseSimpleYaml(yamlText);
  const root = asMap(doc);
  if (!root) {
    throw new Error('BioImage.IO rdf.yaml root must be a YAML mapping');
  }

  const name = (asScalar(root.get('name')) ?? '').trim();
  if (!name) {
    throw new Error("BioImage.IO rdf.yaml missing required 'name' field");
  }

  const rawId = (asScalar(root.get('id')) ?? '').trim() || name;
  const id = isSafeModelId(rawId) ? rawId : slugifyBioImageIoId(rawId);

  const license = (asScalar(root.get('license')) ?? '').trim();
  if (!license) {
    throw new Error("BioImage.IO rdf.yaml missing required 'license' field");
  }

  const onnxWeights = getField(root.get('weights'), 'onnx');
  if (!onnxWeights || onnxWeights.kind !== 'map') {
    throw new Error("BioImage.IO rdf.yaml missing required 'weights.onnx' section");
  }

  const onnxSourceUrl = (asScalar(getField(onnxWeights, 'source')) ?? '').trim();
  if (!onnxSourceUrl) {
    throw new Error("BioImage.IO rdf.yaml missing required 'weights.onnx.source' field");
  }

  const onnxSha256 = (asScalar(getField(onnxWeights, 'sha256')) ?? '').trim().toLowerCase();
  if (!onnxSha256) {
    throw new Error("BioImage.IO rdf.yaml missing required 'weights.onnx.sha256' field");
  }

  const preprocessing: string[] = [];
  const testInputs: string[] = [];
  const testOutputs: string[] = [];

  collectYamlStrings(root.get('test_inputs'), testInputs);
  collectYamlStrings(root.get('test_outputs'), testOutputs);

  const inputs = extractBioImageIoTensors(root.get('inputs'), preprocessing, testInputs);
  const outputs = extractBioImageIoTensors(root.get('outputs'), [], testOutputs);

  if (inputs.length === 0) {
    throw new Error('BioImage.IO rdf.yaml must declare at least one input tensor');
  }
  if (outputs.length === 0) {
    throw new Error('BioImage.IO rdf.yaml must declare at least one output tensor');
  }

  const trainingDatasets: string[] = [];
  collectYamlStrings(root.get('training_data'), trainingDatasets);
  collectYamlStrings(root.get('training_datasets'), trainingDatasets);
  if (trainingDatasets.length === 0) {
    trainingDatasets.push('bioimageio-declared-upstream');
  }

  const citeParts: string[] = [];
  collectYamlStrings(root.get('cite'), citeParts);
  const citation = citeParts.join(' | ');

  const notesParts: string[] = [];
  for (const key of ['description', 'tags', 'documentation', 'git_repo'] as const) {
    collectYamlStrings(root.get(key), notesParts);
  }
  const notes = notesParts.length > 0 ? notesParts.join(' | ') : undefined;

  const version =
    (asScalar(root.get('version')) ?? asScalar(root.get('format_version')) ?? '').trim() || '0.5.0';

  const sourceUrl =
    onnxSourceUrl.startsWith('https://') || onnxSourceUrl.startsWith('http://')
      ? onnxSourceUrl
      : '';

  const is3d = inputs.some((inp) => (inp.axes ?? '').toLowerCase().includes('z'));

  const baseManifest: OnnxModelEntry = {
    id,
    name,
    version,
    license,
    spdxId: license,
    commercialSafe: true,
    expectedSha256: onnxSha256,
    requiresUserWeights: false,
    sizeMb: 1.0,
    tier: is3d ? 'tier_b_gpu_ort' : 'tier_a_tract',
    runtime: is3d ? 'webgpu_ort' : 'tract_onnx_cpu',
    supports2d: !is3d,
    supports3d: is3d,
    downloadUrl: onnxSourceUrl,
    provenanceTier: 'permissive_verified_upstream',
    tasks: [is3d ? 'cell_segmentation_3d' : 'cell_boundary_watershed_2d'],
    trainingDatasets,
    citation,
    sourceUrl,
    ...(notes !== undefined ? { notes } : {}),
  };

  const validation = validateModelLicense(baseManifest, { allowTemplateDigest: false });
  if (validation.valid) {
    return {
      id,
      name,
      license,
      inputs,
      outputs,
      onnxSourceUrl,
      onnxSha256,
      preprocessing,
      testInputs,
      testOutputs,
      provenanceTier: 'permissive_verified_upstream',
      commercialSafe: true,
      manifest: baseManifest,
      validation,
    };
  }

  if (!allowResearchOnlyNoncommercial) {
    throw new OnnxLicenseViolationError(id, validation.reasons);
  }

  // Even under explicit research-only non-commercial opt-in, never permit copyleft
  // (GPL/LGPL/AGPL/CC-BY-SA/ShareAlike) or structural/integrity violations.
  const hardBlocks = validation.reasons.filter(isReasonCopyleftOrStructural);
  if (hardBlocks.length > 0) {
    throw new OnnxLicenseViolationError(id, hardBlocks);
  }

  const licCompact = normalizeAuditText(license)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
  const isPermissiveOrNc =
    ALLOWED_MODEL_SPDX_IDS.has(license) ||
    licCompact.startsWith('ccbync') ||
    licCompact.startsWith('ccby4') ||
    licCompact === 'ccby' ||
    licCompact.includes('noncommercial') ||
    licCompact.includes('researchuseonly') ||
    licCompact.includes('academiconly');

  if (!isPermissiveOrNc) {
    throw new OnnxLicenseViolationError(id, [
      `BioImage.IO model '${name}' license '${license}' is neither permissive nor recognized non-commercial`,
    ]);
  }

  const communityManifest: OnnxModelEntry = {
    ...baseManifest,
    commercialSafe: false,
    provenanceTier: 'community_bioimageio',
  };

  return {
    id,
    name,
    license,
    inputs,
    outputs,
    onnxSourceUrl,
    onnxSha256,
    preprocessing,
    testInputs,
    testOutputs,
    provenanceTier: 'community_bioimageio',
    commercialSafe: false,
    manifest: communityManifest,
    validation,
  };
}
