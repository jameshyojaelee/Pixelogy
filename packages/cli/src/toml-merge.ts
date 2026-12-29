/**
 * Comment-preserving surgical TOML merger & structural validator for OpenAI Codex CLI
 * (`~/.codex/config.toml`).
 *
 * Handles:
 * - Preserving ALL user comments (`# ...`), inline comments, blank lines, and sibling sections
 * - Proper `[[array_of_tables]]` section boundaries (never absorbed into preceding `[table]`)
 * - Quoted & dotted table headers (`[mcp_servers."pixelogy"]` / `[mcp_servers.pixelogy]`)
 * - Multi-line arrays (`args = [\n  "...",\n]`), multi-line triple-quoted strings, and inline tables
 * - Removing conflicting inline `env = { ... }` when writing `[mcp_servers.pixelogy.env]`
 */

export interface CodexMcpServerEntry {
  command: string;
  args: string[];
  env?: Record<string, string>;
  /** Optional env keys to explicitly clear (e.g. `['PIXELOGY_PRIVACY_MODE']` on `--privacy open`). */
  removeEnvKeys?: string[];
}

interface ParsedTableHeader {
  kind: 'table' | 'array_table';
  normalizedPath: string;
}

const TOML_BARE_KEY_RE = /^[A-Za-z0-9_-]+$/;

function validateAndFormatTomlKey(key: string, label: string): string {
  if (
    typeof key !== 'string' ||
    key.length === 0 ||
    key === '__proto__' ||
    key === 'constructor' ||
    key === 'prototype'
  ) {
    throw new Error(`Invalid TOML ${label} key "${String(key)}".`);
  }
  for (let i = 0; i < key.length; i += 1) {
    const code = key.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) {
      throw new Error(`Invalid control character in TOML ${label} key.`);
    }
  }
  return TOML_BARE_KEY_RE.test(key) ? key : escapeTomlString(key);
}

/**
 * Splits top-level comma-separated entries inside a TOML inline table `{ ... }` while
 * respecting nested strings, arrays, and inline tables, removing any keys in `removeKeys`.
 * Returns `null` if no entries remain (caller should drop the line completely), or the
 * rewritten inline table string `{ ... }` if other keys remain.
 */
function stripKeysFromInlineTable(inlineRaw: string, removeKeys: Set<string>): string | null {
  const commentIdx = findUnquotedComment(inlineRaw);
  const withoutComment = (commentIdx >= 0 ? inlineRaw.slice(0, commentIdx) : inlineRaw).trim();
  if (!withoutComment.startsWith('{') || !withoutComment.endsWith('}')) {
    return inlineRaw;
  }
  const inner = withoutComment.slice(1, -1);
  const entries: string[] = [];
  let start = 0;
  let inDouble = false;
  let inSingle = false;
  let escaped = false;
  let braceDepth = 0;
  let bracketDepth = 0;

  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') escaped = true;
      else if (ch === '"') inDouble = false;
      continue;
    }
    if (inSingle) {
      if (ch === "'") inSingle = false;
      continue;
    }
    if (ch === '"') inDouble = true;
    else if (ch === "'") inSingle = true;
    else if (ch === '{') braceDepth += 1;
    else if (ch === '}') braceDepth -= 1;
    else if (ch === '[') bracketDepth += 1;
    else if (ch === ']') bracketDepth -= 1;
    else if (ch === ',' && braceDepth === 0 && bracketDepth === 0) {
      entries.push(inner.slice(start, i).trim());
      start = i + 1;
    }
  }
  const last = inner.slice(start).trim();
  if (last.length > 0) {
    entries.push(last);
  }

  const kept: string[] = [];
  let modified = false;
  for (const item of entries) {
    if (!item) continue;
    const eqIdx = findUnquotedEquals(item);
    if (eqIdx <= 0) {
      kept.push(item);
      continue;
    }
    const lhs = item.slice(0, eqIdx).trim();
    const segs = parseDottedKeySegments(lhs);
    if (segs && (removeKeys.has(segs.join('.')) || removeKeys.has(segs[0]!))) {
      modified = true;
      continue;
    }
    kept.push(item);
  }

  if (!modified) {
    return inlineRaw;
  }
  if (kept.length === 0) {
    return null;
  }
  const trailingComment = commentIdx >= 0 ? `  ${inlineRaw.slice(commentIdx).trim()}` : '';
  return `{ ${kept.join(', ')} }${trailingComment}`;
}

function escapeTomlString(value: string): string {
  let out = '"';
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i]!;
    const code = value.charCodeAt(i);
    if (ch === '\\') out += '\\\\';
    else if (ch === '"') out += '\\"';
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (code === 0x08) out += '\\b';
    else if (code === 0x0c) out += '\\f';
    else if (code < 0x20 || code === 0x7f) {
      out += `\\u${code.toString(16).padStart(4, '0')}`;
    } else {
      out += ch;
    }
  }
  out += '"';
  return out;
}

function formatTomlStringArray(values: string[]): string {
  return `[${values.map(escapeTomlString).join(', ')}]`;
}

function findUnquotedComment(line: string): number {
  let inDouble = false;
  let inSingle = false;
  let escaped = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble && ch === '\\') {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      inDouble = !inDouble;
    } else if (!inDouble && ch === "'") {
      inSingle = !inSingle;
    } else if (!inDouble && !inSingle && ch === '#') {
      return i;
    }
  }
  return -1;
}

/**
 * Splits a TOML dotted key/header path respecting quoted segments
 * (e.g. `mcp_servers."pixelogy"` -> `["mcp_servers", "pixelogy"]`).
 */
function parseDottedKeySegments(rawPath: string): string[] | null {
  const segments: string[] = [];
  let i = 0;
  const n = rawPath.length;

  while (i < n) {
    while (i < n && (rawPath[i] === ' ' || rawPath[i] === '\t')) i += 1;
    if (i >= n) return null;

    let seg = '';
    const ch = rawPath[i]!;
    if (ch === '"' || ch === "'") {
      const quote = ch;
      i += 1;
      let closed = false;
      while (i < n) {
        const c = rawPath[i]!;
        if (quote === '"' && c === '\\' && i + 1 < n) {
          seg += rawPath[i + 1]!;
          i += 2;
          continue;
        }
        if (c === quote) {
          closed = true;
          i += 1;
          break;
        }
        seg += c;
        i += 1;
      }
      if (!closed) return null;
    } else {
      const start = i;
      while (i < n && /[A-Za-z0-9_-]/.test(rawPath[i]!)) {
        i += 1;
      }
      seg = rawPath.slice(start, i);
      if (seg.length === 0) return null;
    }

    segments.push(seg);
    while (i < n && (rawPath[i] === ' ' || rawPath[i] === '\t')) i += 1;
    if (i < n) {
      if (rawPath[i] !== '.') return null;
      i += 1;
      if (i >= n) return null;
    }
  }
  return segments.length > 0 ? segments : null;
}

function parseTableHeader(line: string): ParsedTableHeader | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith('[')) {
    return null;
  }
  const commentIdx = findUnquotedComment(trimmed);
  const withoutComment = (commentIdx >= 0 ? trimmed.slice(0, commentIdx) : trimmed).trim();

  let kind: 'table' | 'array_table' = 'table';
  let inner: string;
  if (withoutComment.startsWith('[[') && withoutComment.endsWith(']]')) {
    kind = 'array_table';
    inner = withoutComment.slice(2, -2).trim();
  } else if (withoutComment.startsWith('[') && withoutComment.endsWith(']')) {
    inner = withoutComment.slice(1, -1).trim();
  } else {
    return null;
  }

  const segs = parseDottedKeySegments(inner);
  if (!segs) {
    return null;
  }
  return { kind, normalizedPath: segs.join('.') };
}

function findUnquotedEquals(line: string): number {
  let inDouble = false;
  let inSingle = false;
  let escaped = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble && ch === '\\') {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      inDouble = !inDouble;
    } else if (!inDouble && ch === "'") {
      inSingle = !inSingle;
    } else if (!inDouble && !inSingle) {
      if (ch === '#') return -1;
      if (ch === '=') return i;
    }
  }
  return -1;
}

interface ValueScanState {
  bracketDepth: number;
  braceDepth: number;
  multilineQuote: '"""' | "'''" | null;
}

function advanceValueState(fragment: string, state: ValueScanState): ValueScanState {
  let { bracketDepth, braceDepth, multilineQuote } = state;
  let inDouble = false;
  let inSingle = false;
  let escaped = false;

  for (let i = 0; i < fragment.length; i += 1) {
    const ch = fragment[i]!;
    if (multilineQuote) {
      if (multilineQuote === '"""' && ch === '\\') {
        i += 1;
        continue;
      }
      if (fragment.startsWith(multilineQuote, i)) {
        // TOML v1.0 allows 1 or 2 quotes immediately inside a closing `"""` / `'''`
        // (i.e. 4 or 5 consecutive quotes total). Consume up to 2 extra quotes so they
        // do not reopen a spurious single-line string literal (P0-XS-3).
        const qChar = multilineQuote[0]!;
        let extra = 0;
        while (extra < 2 && i + 3 + extra < fragment.length && fragment[i + 3 + extra] === qChar) {
          extra += 1;
        }
        multilineQuote = null;
        i += 2 + extra;
      }
      continue;
    }
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inDouble = false;
      }
      continue;
    }
    if (inSingle) {
      if (ch === "'") {
        inSingle = false;
      }
      continue;
    }
    if (ch === '#') {
      break;
    }
    if (fragment.startsWith('"""', i)) {
      multilineQuote = '"""';
      i += 2;
      continue;
    }
    if (fragment.startsWith("'''", i)) {
      multilineQuote = "'''";
      i += 2;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
    } else if (ch === "'") {
      inSingle = true;
    } else if (ch === '[') {
      bracketDepth += 1;
    } else if (ch === ']') {
      bracketDepth -= 1;
    } else if (ch === '{') {
      braceDepth += 1;
    } else if (ch === '}') {
      braceDepth -= 1;
    }
  }

  if (inDouble || inSingle || escaped) {
    throw new Error(`Unterminated single-line TOML string literal: ${fragment}`);
  }

  return { bracketDepth, braceDepth, multilineQuote };
}

function isValueIncomplete(state: ValueScanState): boolean {
  return state.bracketDepth > 0 || state.braceDepth > 0 || state.multilineQuote !== null;
}

function extractAssignmentKey(line: string): { key: string; valuePart: string } | null {
  const trimmed = line.trim();
  if (trimmed.length === 0 || trimmed.startsWith('#') || trimmed.startsWith('[')) {
    return null;
  }
  const eqIdx = findUnquotedEquals(line);
  if (eqIdx <= 0) {
    return null;
  }
  const lhs = line.slice(0, eqIdx).trim();
  const segs = parseDottedKeySegments(lhs);
  if (!segs) {
    return null;
  }
  return {
    key: segs.join('.'),
    valuePart: line.slice(eqIdx + 1),
  };
}

function updateSectionLines(
  sectionLines: string[],
  updates: Array<[string, string]>,
  removeKeys: Set<string> = new Set(),
  removeKeyPrefixes: Set<string> = new Set(),
  stripInlineEnvKeys: Set<string> = new Set(),
): string[] {
  const result: string[] = [sectionLines[0]!];
  const remaining = new Map<string, string>(updates);

  const shouldRemoveKey = (key: string): boolean => {
    if (removeKeys.has(key)) return true;
    for (const prefix of removeKeyPrefixes) {
      if (key === prefix || key.startsWith(`${prefix}.`)) {
        return true;
      }
    }
    return false;
  };

  let i = 1;
  while (i < sectionLines.length) {
    const line = sectionLines[i]!;
    const assigned = extractAssignmentKey(line);
    if (!assigned) {
      result.push(line);
      i += 1;
      continue;
    }

    // Measure complete multi-line span of this key assignment
    let spanEnd = i;
    let state = advanceValueState(assigned.valuePart, {
      bracketDepth: 0,
      braceDepth: 0,
      multilineQuote: null,
    });
    while (isValueIncomplete(state) && spanEnd + 1 < sectionLines.length) {
      spanEnd += 1;
      state = advanceValueState(sectionLines[spanEnd]!, state);
    }

    if (shouldRemoveKey(assigned.key)) {
      // Drop conflicting key span cleanly (e.g. inline `env = { ... }` or dotted `env.*` replaced by `[mcp_servers.pixelogy.env]`)
      i = spanEnd + 1;
      continue;
    }

    if (assigned.key === 'env' && stripInlineEnvKeys.size > 0) {
      const fullValuePart =
        spanEnd === i
          ? assigned.valuePart
          : [assigned.valuePart, ...sectionLines.slice(i + 1, spanEnd + 1)].join(' ');
      const stripped = stripKeysFromInlineTable(fullValuePart, stripInlineEnvKeys);
      if (stripped === null) {
        i = spanEnd + 1;
        continue;
      }
      if (stripped !== fullValuePart) {
        result.push(`env = ${stripped}`);
        i = spanEnd + 1;
        continue;
      }
    }

    if (remaining.has(assigned.key)) {
      const commentIdx = spanEnd === i ? findUnquotedComment(line) : -1;
      const inlineComment = commentIdx >= 0 ? `  ${line.slice(commentIdx).trim()}` : '';
      const formattedKey = assigned.key
        .split('.')
        .map((seg) => validateAndFormatTomlKey(seg, 'assignment'))
        .join('.');
      result.push(`${formattedKey} = ${remaining.get(assigned.key)!}${inlineComment}`);
      remaining.delete(assigned.key);
      i = spanEnd + 1;
      continue;
    }

    for (let k = i; k <= spanEnd; k += 1) {
      result.push(sectionLines[k]!);
    }
    i = spanEnd + 1;
  }

  if (remaining.size > 0) {
    let insertAt = result.length;
    while (insertAt > 1 && result[insertAt - 1]!.trim() === '') {
      insertAt -= 1;
    }
    const newLines = Array.from(remaining.entries()).map(([k, v]) => {
      const formattedKey = validateAndFormatTomlKey(k, 'assignment');
      return `${formattedKey} = ${v}`;
    });
    result.splice(insertAt, 0, ...newLines);
  }
  return result;
}

export function mergeCodexTomlMcpServer(
  existingToml: string,
  serverKey: string,
  entry: CodexMcpServerEntry,
): string {
  const formattedServerKey = validateAndFormatTomlKey(serverKey, 'server');
  const eol = existingToml.includes('\r\n') ? '\r\n' : '\n';
  const mainNormalizedPath = `mcp_servers.${serverKey}`;
  const envNormalizedPath = `mcp_servers.${serverKey}.env`;
  const mainHeaderFormatted = `mcp_servers.${formattedServerKey}`;
  const envHeaderFormatted = `mcp_servers.${formattedServerKey}.env`;

  const mainUpdates: Array<[string, string]> = [
    ['command', escapeTomlString(entry.command)],
    ['args', formatTomlStringArray(entry.args)],
  ];
  const envEntries = Object.entries(entry.env ?? {}).map(([k, v]): [string, string] => {
    validateAndFormatTomlKey(k, 'env');
    return [k, escapeTomlString(v)];
  });

  if (existingToml.trim().length === 0) {
    const blocks: string[] = [
      `[${mainHeaderFormatted}]`,
      ...mainUpdates.map(([k, v]) => `${k} = ${v}`),
    ];
    if (envEntries.length > 0) {
      blocks.push(
        '',
        `[${envHeaderFormatted}]`,
        ...envEntries.map(([k, v]) => `${validateAndFormatTomlKey(k, 'env')} = ${v}`),
      );
    }
    return `${blocks.join(eol)}${eol}`;
  }

  // Validate existing TOML before modifying so malformed / unclosed-string configs fail cleanly before .bak (P0-XS-3).
  validateTomlStructure(existingToml);

  const rawLines = existingToml.replace(/\r\n/g, '\n').split('\n');
  const hadTrailingNewline = existingToml.endsWith('\n');
  if (hadTrailingNewline && rawLines.at(-1) === '') {
    rawLines.pop();
  }

  interface TomlBlock {
    header: ParsedTableHeader | null;
    lines: string[];
  }
  const blocks: TomlBlock[] = [];
  let current: TomlBlock = { header: null, lines: [] };
  let activeValueState: ValueScanState = {
    bracketDepth: 0,
    braceDepth: 0,
    multilineQuote: null,
  };

  for (const line of rawLines) {
    if (isValueIncomplete(activeValueState)) {
      current.lines.push(line);
      activeValueState = advanceValueState(line, activeValueState);
      continue;
    }
    const parsedHeader = parseTableHeader(line);
    if (parsedHeader !== null) {
      blocks.push(current);
      current = { header: parsedHeader, lines: [line] };
      continue;
    }
    current.lines.push(line);
    const assigned = extractAssignmentKey(line);
    if (assigned) {
      activeValueState = advanceValueState(assigned.valuePart, {
        bracketDepth: 0,
        braceDepth: 0,
        multilineQuote: null,
      });
    }
  }
  blocks.push(current);

  let mainFound = false;
  let envFound = false;
  const removeEnvKeys = new Set(entry.removeEnvKeys ?? []);
  const removeFromMainExact = new Set<string>();
  const removeFromMainPrefixes = new Set<string>();
  const stripInlineEnvKeys = new Set<string>();
  if (envEntries.length > 0) {
    removeFromMainPrefixes.add('env');
  } else if (removeEnvKeys.size > 0) {
    for (const k of removeEnvKeys) {
      removeFromMainExact.add(`env.${k}`);
      stripInlineEnvKeys.add(k);
    }
  }

  for (let bIdx = 0; bIdx < blocks.length; bIdx += 1) {
    const block = blocks[bIdx]!;
    if (block.header === null) {
      // Remove dotted root keys `mcp_servers.<serverKey>` / `mcp_servers.<serverKey>.*` that would
      // conflict with `[mcp_servers.<serverKey>]` (P0-XS-3).
      if (block.lines.length > 0) {
        const synthetic = ['', ...block.lines];
        const cleaned = updateSectionLines(
          synthetic,
          [],
          new Set(),
          new Set([mainNormalizedPath]),
        );
        block.lines = cleaned.slice(1);
      }
    } else if (block.header.kind === 'table' && block.header.normalizedPath === 'mcp_servers') {
      // Remove inline `<serverKey> = { ... }` or `<serverKey>.*` inside `[mcp_servers]` before
      // writing `[mcp_servers.<serverKey>]` (P0-XS-3).
      block.lines = updateSectionLines(
        block.lines,
        [],
        new Set(),
        new Set([serverKey]),
      );
    } else if (block.header?.kind === 'table' && block.header.normalizedPath === mainNormalizedPath) {
      block.lines = updateSectionLines(
        block.lines,
        mainUpdates,
        removeFromMainExact,
        removeFromMainPrefixes,
        stripInlineEnvKeys,
      );
      mainFound = true;
    } else if (block.header?.kind === 'table' && block.header.normalizedPath === envNormalizedPath) {
      if (envEntries.length > 0 || removeEnvKeys.size > 0) {
        block.lines = updateSectionLines(block.lines, envEntries, removeEnvKeys);
      }
      envFound = true;
    }
  }

  if (!mainFound) {
    const lastBlock = blocks.at(-1);
    const needsLeadingBlank =
      lastBlock && lastBlock.lines.length > 0 && lastBlock.lines.at(-1)!.trim() !== '';
    blocks.push({
      header: { kind: 'table', normalizedPath: mainNormalizedPath },
      lines: [
        ...(needsLeadingBlank ? [''] : []),
        `[${mainHeaderFormatted}]`,
        ...mainUpdates.map(([k, v]) => `${k} = ${v}`),
      ],
    });
  }

  if (envEntries.length > 0 && !envFound) {
    const mainIdx = blocks.findIndex(
      (b) => b.header?.kind === 'table' && b.header.normalizedPath === mainNormalizedPath,
    );
    const envBlock: TomlBlock = {
      header: { kind: 'table', normalizedPath: envNormalizedPath },
      lines: [
        '',
        `[${envHeaderFormatted}]`,
        ...envEntries.map(([k, v]) => `${validateAndFormatTomlKey(k, 'env')} = ${v}`),
      ],
    };
    if (mainIdx >= 0) {
      blocks.splice(mainIdx + 1, 0, envBlock);
    } else {
      blocks.push(envBlock);
    }
  }

  const merged = `${blocks.flatMap((b) => b.lines).join(eol)}${eol}`;
  validateTomlStructure(merged);
  return merged;
}

/**
 * State-machine TOML structural validator supporting multi-line arrays, inline tables,
 * multi-line triple-quoted strings, `[[array_of_tables]]` scoped subtables, quoted headers,
 * dotted-key prefix conflicts, and duplicate table/key conflict detection prior to atomic rename.
 */
export function validateTomlStructure(tomlText: string): void {
  const lines = tomlText.replace(/\r\n/g, '\n').split('\n');
  let valueState: ValueScanState = {
    bracketDepth: 0,
    braceDepth: 0,
    multilineQuote: null,
  };
  const seenTables = new Set<string>();
  let currentTable = '';
  let activeArrayTablePath: string | null = null;
  let activeArrayTableScope = '';
  const keysInTable = new Map<string, Set<string>>();
  const dottedPrefixesInTable = new Map<string, Set<string>>();
  keysInTable.set(currentTable, new Set());
  dottedPrefixesInTable.set(currentTable, new Set());

  const ensureTableMaps = (tableScope: string) => {
    if (!keysInTable.has(tableScope)) keysInTable.set(tableScope, new Set());
    if (!dottedPrefixesInTable.has(tableScope)) dottedPrefixesInTable.set(tableScope, new Set());
  };

  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i]!;

    if (isValueIncomplete(valueState)) {
      valueState = advanceValueState(raw, valueState);
      if (valueState.bracketDepth < 0 || valueState.braceDepth < 0) {
        throw new Error(`Unbalanced TOML delimiter at line ${i + 1}: ${raw}`);
      }
      continue;
    }

    const commentIdx = findUnquotedComment(raw);
    const line = (commentIdx >= 0 ? raw.slice(0, commentIdx) : raw).trim();
    if (line.length === 0) {
      continue;
    }

    if (line.startsWith('[')) {
      const header = parseTableHeader(raw);
      if (!header) {
        throw new Error(`Invalid TOML table header at line ${i + 1}: ${raw}`);
      }
      if (header.kind === 'table') {
        // Scope subtables belonging to the active [[array_of_tables]] element independently
        let scopedHeader = header.normalizedPath;
        if (
          activeArrayTablePath &&
          header.normalizedPath.startsWith(`${activeArrayTablePath}.`)
        ) {
          const suffix = header.normalizedPath.slice(activeArrayTablePath.length);
          scopedHeader = `${activeArrayTableScope}${suffix}`;
        } else {
          activeArrayTablePath = null;
          activeArrayTableScope = '';
        }

        if (seenTables.has(scopedHeader)) {
          throw new Error(
            `Duplicate TOML table header [${header.normalizedPath}] at line ${i + 1}.`,
          );
        }
        seenTables.add(scopedHeader);

        // Check ALL ancestor tables for direct key OR dotted-key prefix conflicts with this table
        const segments = scopedHeader.split('.');
        for (let split = 0; split < segments.length; split += 1) {
          const ancestorScope = segments.slice(0, split).join('.');
          const childRelPath = segments.slice(split).join('.');
          if (keysInTable.get(ancestorScope)?.has(childRelPath)) {
            throw new Error(
              `TOML conflict at line ${i + 1}: key "${childRelPath}" in [${ancestorScope || 'root'}] conflicts with [${header.normalizedPath}].`,
            );
          }
          if (dottedPrefixesInTable.get(ancestorScope)?.has(childRelPath)) {
            throw new Error(
              `TOML conflict at line ${i + 1}: dotted key prefix "${childRelPath}" in [${ancestorScope || 'root'}] conflicts with [${header.normalizedPath}].`,
            );
          }
        }

        currentTable = scopedHeader;
        ensureTableMaps(currentTable);
      } else {
        // Array of tables: each [[...]] starts a fresh key & subtable scope
        activeArrayTablePath = header.normalizedPath;
        activeArrayTableScope = `${header.normalizedPath}::${i}`;
        currentTable = activeArrayTableScope;
        ensureTableMaps(currentTable);
      }
      continue;
    }

    const assigned = extractAssignmentKey(raw);
    if (!assigned) {
      throw new Error(`Invalid TOML key/value assignment at line ${i + 1}: ${raw}`);
    }

    ensureTableMaps(currentTable);
    const tableKeys = keysInTable.get(currentTable)!;
    const tablePrefixes = dottedPrefixesInTable.get(currentTable)!;

    if (tableKeys.has(assigned.key) || tablePrefixes.has(assigned.key)) {
      throw new Error(
        `Duplicate TOML key "${assigned.key}" in [${currentTable || 'root'}] at line ${i + 1}.`,
      );
    }

    // Check dotted-key prefix collisions within current table AND against already-seen subtables
    const keyParts = assigned.key.split('.');
    for (let p = 1; p < keyParts.length; p += 1) {
      const prefix = keyParts.slice(0, p).join('.');
      if (tableKeys.has(prefix)) {
        throw new Error(
          `TOML conflict at line ${i + 1}: key "${assigned.key}" conflicts with scalar key "${prefix}" in [${currentTable || 'root'}].`,
        );
      }
      const fullSubtablePath = currentTable ? `${currentTable}.${prefix}` : prefix;
      if (seenTables.has(fullSubtablePath)) {
        throw new Error(
          `TOML conflict at line ${i + 1}: dotted key "${assigned.key}" conflicts with existing table [${fullSubtablePath}].`,
        );
      }
      tablePrefixes.add(prefix);
    }

    const fullAssignedPath = currentTable ? `${currentTable}.${assigned.key}` : assigned.key;
    if (seenTables.has(fullAssignedPath)) {
      throw new Error(
        `TOML conflict at line ${i + 1}: key "${assigned.key}" conflicts with existing table [${fullAssignedPath}].`,
      );
    }
    tableKeys.add(assigned.key);

    const rhs = assigned.valuePart.trim();
    if (rhs.length === 0 || rhs.startsWith('#')) {
      throw new Error(`Missing TOML value for key "${assigned.key}" at line ${i + 1}.`);
    }

    valueState = advanceValueState(assigned.valuePart, {
      bracketDepth: 0,
      braceDepth: 0,
      multilineQuote: null,
    });
    if (valueState.bracketDepth < 0 || valueState.braceDepth < 0) {
      throw new Error(`Unbalanced TOML delimiter at line ${i + 1}: ${raw}`);
    }
  }

  if (isValueIncomplete(valueState)) {
    throw new Error('Unterminated multi-line TOML array, inline table, or string.');
  }
}
