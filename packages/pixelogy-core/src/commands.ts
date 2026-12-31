import {
  ActorType,
  AuditLogEvent,
  BioImageCommandOp,
  DisplayGroup,
  DisplayGroupSchema,
  DisplayNode,
  DisplayNodeSchema,
  OverlayItem,
  OverlayItemSchema,
  OverlayStatus,
  PixelogyWorkspaceV1,
  PixelogyWorkspaceV1Schema,
  PrivacyTier,
  RawAsset,
  RawAssetSchema,
  RecipeStep,
  RecipeStepSchema,
  RecipeV1,
  RecipeV1Schema,
  UndoHistoryEntry,
  UndoHistoryEntrySchema,
  isForbiddenRetouchOp,
} from '@pixelogy/data';
import { canonicalJson, deepClone, sha256Hex } from './utils/hash.js';
import { PIXELOGY_VERSION } from './version.js';

// ---------------------------------------------------------------------------
// Structured Integrity & Governance Errors
// ---------------------------------------------------------------------------

export class FirewallViolationError extends Error {
  readonly code = 'FIREWALL_VIOLATION';
  readonly details: Record<string, unknown>;

  constructor(message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'FirewallViolationError';
    this.details = details;
  }
}

export class HumanApprovalRequiredError extends Error {
  readonly code = 'HUMAN_APPROVAL_REQUIRED';
  readonly details: Record<string, unknown>;

  constructor(message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'HumanApprovalRequiredError';
    this.details = details;
  }
}

export class OverlayTransitionError extends Error {
  readonly code = 'INVALID_OVERLAY_TRANSITION';
  readonly details: Record<string, unknown>;

  constructor(message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'OverlayTransitionError';
    this.details = details;
  }
}

// ---------------------------------------------------------------------------
// Types & Options
// ---------------------------------------------------------------------------

export interface DispatchOptions {
  actor?: ActorType;
  user?: string;
  agentId?: string;
  toolCallId?: string;
  timestamp?: string;
  cmdId?: string;
}

export interface StepExecutionResult {
  cacheKey: string;
  cacheHit: boolean;
  output?: Record<string, unknown>;
}

export type StepExecutor = (
  step: RecipeStep,
  workspace: Readonly<PixelogyWorkspaceV1>,
) => Record<string, unknown>;

export interface DispatchResult {
  entry: UndoHistoryEntry;
  state: PixelogyWorkspaceV1;
  stateHash: string;
  execution: StepExecutionResult;
}

export interface UndoResult {
  undone: boolean;
  entry?: UndoHistoryEntry;
  state: PixelogyWorkspaceV1;
  stateHash: string;
}

export interface RedoResult {
  redone: boolean;
  entry?: UndoHistoryEntry;
  cacheHit: boolean;
  state: PixelogyWorkspaceV1;
  stateHash: string;
}

export interface DispatcherChangeEvent {
  kind: 'dispatch' | 'display' | 'asset' | 'acknowledge' | 'undo' | 'redo';
  stateHash: string;
  undoDepth: number;
  redoDepth: number;
}

export interface FirewallCheckResult {
  ok: boolean;
  violations: string[];
}

export interface CreateWorkspaceOptions {
  workspaceId?: string;
  name: string;
  recipeId?: string;
  recipeName?: string;
  softwareVersion?: string;
  privacyTier?: PrivacyTier;
  createdUtc?: string;
  seed?: number;
  rawAssets?: RawAsset[];
}

interface InternalHistoryFrame {
  entry: UndoHistoryEntry;
  beforeState: PixelogyWorkspaceV1;
  afterState: PixelogyWorkspaceV1;
}

// ---------------------------------------------------------------------------
// Workspace Factory & Firewall Verifier
// ---------------------------------------------------------------------------

export function createWorkspace(options: CreateWorkspaceOptions): PixelogyWorkspaceV1 {
  const now = options.createdUtc ?? new Date().toISOString();
  const workspaceId = options.workspaceId ?? `ws_${sha256Hex(`${options.name}:${now}`).slice(0, 16)}`;
  const recipeId = options.recipeId ?? `rcp_${workspaceId.slice(3)}`;

  const workspace: PixelogyWorkspaceV1 = {
    schema_version: 'bioimg-workspace-v1',
    workspace_id: workspaceId,
    name: options.name,
    created_utc: now,
    updated_utc: now,
    privacy_tier: options.privacyTier ?? 'open_local_default',
    software: {
      name: 'Pixelogy',
      version: options.softwareVersion ?? PIXELOGY_VERSION,
    },
    raw_assets: options.rawAssets ?? [],
    replicate_hierarchy: [],
    quant_dag: {
      schemaVersion: 'bioimg-recipe-v1',
      recipeId,
      name: options.recipeName ?? `${options.name} Recipe`,
      createdAt: now,
      engineVersion: options.softwareVersion ?? PIXELOGY_VERSION,
      determinism: {
        prng: 'chacha8',
        seed: options.seed ?? 42,
        floatPolicy: 'exact-u64-i128-and-neumaier-f64',
        rawInputHashRequired: true,
      },
      steps: [],
    },
    display_dag: {
      display_groups: [],
      nodes: [],
    },
    overlays: [],
    figures: [],
    audit_log: [],
  };

  return PixelogyWorkspaceV1Schema.parse(workspace);
}

const STRICT_FORBIDDEN_RETOUCH_BASENAMES = [
  'clone_stamp',
  'healing_brush',
  'spot_healing',
  'content_aware',
  'local_dodge_burn',
  'eraser',
  'genai_inpaint',
] as const;

function isStrictlyForbiddenOp(op: unknown, context: 'quant' | 'display'): boolean {
  if (typeof op !== 'string') return false;
  const trimmed = op.trim();
  const lower = trimmed.toLowerCase();
  const stripped = lower.replace(/^(?:display|retouch)\./, '');
  if (context === 'quant') {
    if (
      isForbiddenRetouchOp(trimmed) ||
      isForbiddenRetouchOp(stripped) ||
      lower.startsWith('display.') ||
      lower.startsWith('retouch.')
    ) {
      return true;
    }
  } else {
    if (isForbiddenRetouchOp(stripped) || lower.startsWith('retouch.')) {
      return true;
    }
  }
  if (stripped === 'patch' || /(?:^|[._-])patch(?:$|[._-])/.test(stripped)) {
    return true;
  }
  return STRICT_FORBIDDEN_RETOUCH_BASENAMES.some(
    (forbidden) => stripped === forbidden || stripped.includes(forbidden),
  );
}

/**
 * Verifies the structural QuantNode <-> DisplayNode firewall and ensures
 * zero prohibited pixel-retouching operators exist anywhere in the workspace.
 */
export function verifyWorkspaceFirewall(workspace: PixelogyWorkspaceV1): FirewallCheckResult {
  const violations: string[] = [];

  const parsed = PixelogyWorkspaceV1Schema.safeParse(workspace);
  if (!parsed.success) {
    for (const issue of parsed.error.issues) {
      violations.push(`Schema violation at ${issue.path.join('.')}: ${issue.message}`);
    }
  }

  const ws = (workspace && typeof workspace === 'object' ? workspace : null) as
    | Partial<PixelogyWorkspaceV1>
    | null;
  const displayNodes = Array.isArray(ws?.display_dag?.nodes) ? ws.display_dag.nodes : [];
  const quantSteps = Array.isArray(ws?.quant_dag?.steps) ? ws.quant_dag.steps : [];

  const displayNodeIds = new Set(
    displayNodes
      .filter((node): node is DisplayNode => Boolean(node && typeof node.node_id === 'string'))
      .map((node) => node.node_id),
  );

  for (const step of quantSteps) {
    if (!step || typeof step !== 'object') continue;
    if (isStrictlyForbiddenOp(step.op, 'quant')) {
      violations.push(`Prohibited operator "${step.op}" in quant_dag step "${step.stepId}".`);
    }
    for (const inputId of Array.isArray(step.inputs) ? step.inputs : []) {
      if (typeof inputId !== 'string') continue;
      const normalizedRef = inputId.split(':')[0] ?? inputId;
      if (displayNodeIds.has(inputId) || displayNodeIds.has(normalizedRef)) {
        violations.push(
          `Firewall violation: quant_dag step "${step.stepId}" cannot consume display_dag node "${inputId}".`,
        );
      }
    }
  }

  for (const node of displayNodes) {
    if (!node || typeof node !== 'object') continue;
    if (isStrictlyForbiddenOp(node.op, 'display')) {
      violations.push(`Prohibited pixel-retouching operator "${node.op}" in display_dag node "${node.node_id}".`);
    }
  }

  return {
    ok: violations.length === 0,
    violations,
  };
}

// ---------------------------------------------------------------------------
// Event-Sourced Command Dispatcher + Unlimited Non-Destructive Undo/Redo
// ---------------------------------------------------------------------------

export class CommandDispatcher {
  private state: PixelogyWorkspaceV1;
  private readonly undoStack: InternalHistoryFrame[] = [];
  private readonly redoStack: InternalHistoryFrame[] = [];
  private readonly resultCache = new Map<string, Record<string, unknown>>();
  private readonly maxCacheEntries: number;
  private readonly executors = new Map<BioImageCommandOp, StepExecutor>();
  private readonly listeners = new Set<(event: DispatcherChangeEvent) => void>();
  private seqCounter = 0;
  private cacheHits = 0;
  private cacheMisses = 0;

  constructor(initialWorkspace: PixelogyWorkspaceV1, options?: { maxCacheEntries?: number }) {
    const check = verifyWorkspaceFirewall(initialWorkspace);
    if (!check.ok) {
      throw new FirewallViolationError(
        `Initial workspace failed firewall validation: ${check.violations.join('; ')}`,
        { violations: check.violations },
      );
    }
    this.state = deepClone(PixelogyWorkspaceV1Schema.parse(initialWorkspace));
    this.maxCacheEntries = Math.max(16, options?.maxCacheEntries ?? 256);
  }

  registerExecutor(op: BioImageCommandOp, executor: StepExecutor): void {
    this.executors.set(op, executor);
  }

  subscribe(listener: (event: DispatcherChangeEvent) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  getState(): PixelogyWorkspaceV1 {
    return deepClone(this.state);
  }

  getStateHash(): string {
    return sha256Hex(canonicalJson(this.state));
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  getUndoHistory(): UndoHistoryEntry[] {
    return this.undoStack.map((frame) => deepClone(frame.entry));
  }

  getRedoHistory(): UndoHistoryEntry[] {
    return this.redoStack.map((frame) => deepClone(frame.entry));
  }

  getOverlays(status?: OverlayStatus): OverlayItem[] {
    const items = status
      ? this.state.overlays.filter((item) => item.status === status)
      : this.state.overlays;
    return deepClone(items);
  }

  getCacheStats(): { entries: number; hits: number; misses: number; maxEntries: number } {
    return {
      entries: this.resultCache.size,
      hits: this.cacheHits,
      misses: this.cacheMisses,
      maxEntries: this.maxCacheEntries,
    };
  }

  /**
   * Dispatch a `RecipeV1` quantitative / workflow / HITL overlay command.
   * Strictly enforces:
   * - Structural exclusion of prohibited retouch ops and `display.*` ops in `quant_dag`
   * - Compile-time & runtime QuantNode <-/-> DisplayNode firewall
   * - HITL `proposed -> accepted | rejected` state machine with AI self-approval ban
   */
  dispatch(
    rawStep: {
      stepId: string;
      op: string;
      inputs?: string[];
      params?: Record<string, unknown>;
      parityBadge?: RecipeStep['parityBadge'];
      comment?: string;
    },
    options: DispatchOptions = {},
  ): DispatchResult {
    // 1. Structural ban on prohibited retouching and display.* leaks into quant_dag
    const clonedRawStep = deepClone(rawStep);
    if (isStrictlyForbiddenOp(clonedRawStep.op, 'quant')) {
      throw new FirewallViolationError(
        `Operation "${clonedRawStep.op}" is structurally prohibited in Pixelogy's quantitative pipeline.`,
        { stepId: clonedRawStep.stepId, op: clonedRawStep.op },
      );
    }

    const step = deepClone(
      RecipeStepSchema.parse({
        ...clonedRawStep,
        params: clonedRawStep.params ?? {},
      }),
    );

    // 1b. Reject duplicate stepId BEFORE running any side-effecting executor or mutating cache
    if (this.state.quant_dag.steps.some((existing) => existing.stepId === step.stepId)) {
      throw new FirewallViolationError(
        `Duplicate quant_dag stepId "${step.stepId}"; every step in quant_dag must have a unique stepId.`,
        { stepId: step.stepId, op: step.op },
      );
    }

    // 2. Enforce DisplayNode -> QuantNode firewall
    const displayNodeIds = new Set(this.state.display_dag.nodes.map((node) => node.node_id));
    for (const inputRef of step.inputs ?? []) {
      const nodeKey = inputRef.split(':')[0] ?? inputRef;
      if (displayNodeIds.has(inputRef) || displayNodeIds.has(nodeKey)) {
        throw new FirewallViolationError(
          `Firewall violation: quant_dag step "${step.stepId}" (${step.op}) cannot consume display_dag node "${inputRef}".`,
          { stepId: step.stepId, op: step.op, forbiddenInput: inputRef },
        );
      }
    }

    const actor: ActorType = options.actor ?? 'human_gui';
    const timestamp = options.timestamp ?? new Date().toISOString();
    const beforeState = deepClone(this.state);
    const parentStateHash = sha256Hex(canonicalJson(beforeState));
    const nextState = deepClone(this.state);

    // 3. Apply domain-specific state transitions (HITL overlays, calibration, etc.)
    const inversePatch: Record<string, unknown> = {
      prevStepCount: beforeState.quant_dag.steps.length,
    };

    if (step.op === 'overlay.propose') {
      this.applyOverlayPropose(nextState, step, actor, timestamp, inversePatch);
    } else if (step.op === 'overlay.accept') {
      this.applyOverlayTransition(nextState, step, actor, timestamp, 'accepted', inversePatch);
    } else if (step.op === 'overlay.reject') {
      this.applyOverlayTransition(nextState, step, actor, timestamp, 'rejected', inversePatch);
    } else if (step.op === 'io.setCalibration') {
      this.applyCalibrationUpdate(nextState, step, inversePatch);
    }

    // 4. Append step to quant_dag and provenance audit log
    nextState.quant_dag.steps.push(deepClone(step));
    nextState.updated_utc = timestamp;
    nextState.audit_log.push(
      this.makeAuditEvent(timestamp, actor, options, `dispatch:${step.op}`, step.stepId, {
        params: deepClone(step.params),
        inputs: step.inputs ? [...step.inputs] : undefined,
      }),
    );

    // 5. Content-addressed deterministic cache key
    const cacheKey = this.computeResultCacheKey(nextState, step);
    const execution = this.executeWithCache(step, nextState, cacheKey);

    // 6. Final firewall & schema verification before committing (run firewall first so violations throw FirewallViolationError)
    const firewallCheck = verifyWorkspaceFirewall(nextState);
    if (!firewallCheck.ok) {
      throw new FirewallViolationError(
        `Post-dispatch firewall check failed: ${firewallCheck.violations.join('; ')}`,
        { violations: firewallCheck.violations },
      );
    }
    const validatedNext = deepClone(PixelogyWorkspaceV1Schema.parse(nextState));

    const cmdId = options.cmdId ?? this.nextId('cmd');
    const entry = deepClone(
      UndoHistoryEntrySchema.parse({
        cmdId,
        parentStateHash,
        command: deepClone(step),
        inversePatch: deepClone(inversePatch),
        resultCacheKey: cacheKey,
        actor,
        timestamp,
      }),
    );

    this.state = deepClone(validatedNext);
    this.undoStack.push({
      entry: deepClone(entry),
      beforeState,
      afterState: deepClone(validatedNext),
    });
    this.redoStack.length = 0;

    const stateHash = this.getStateHash();
    this.emit({
      kind: 'dispatch',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return {
      entry: deepClone(entry),
      state: deepClone(validatedNext),
      stateHash,
      execution,
    };
  }

  /**
   * Add or update a `DisplayNode` inside `display_dag` without touching `quant_dag`.
   * Rejects prohibited retouching operations and blocks non-human actors from mutating locked DisplayGroups.
   */
  dispatchDisplayNode(
    rawNode: Omit<DisplayNode, 'op'> & { op: string },
    options: DispatchOptions = {},
  ): { state: PixelogyWorkspaceV1; stateHash: string; node: DisplayNode } {
    const clonedRawNode = deepClone(rawNode);
    if (isStrictlyForbiddenOp(clonedRawNode.op, 'display')) {
      throw new FirewallViolationError(
        `Prohibited pixel-retouching operator "${clonedRawNode.op}" is forbidden in display_dag.`,
        { nodeId: clonedRawNode.node_id, op: clonedRawNode.op },
      );
    }

    const node = deepClone(DisplayNodeSchema.parse(clonedRawNode));
    const actor: ActorType = options.actor ?? 'human_gui';
    const timestamp = options.timestamp ?? new Date().toISOString();

    const existingNode = this.state.display_dag.nodes.find((n) => n.node_id === node.node_id);
    if (actor !== 'human_gui') {
      const affectedGroups = new Set<string>();
      if (existingNode?.display_group) affectedGroups.add(existingNode.display_group);
      if (node.display_group) affectedGroups.add(node.display_group);
      for (const groupId of affectedGroups) {
        const group = this.state.display_dag.display_groups.find((g) => g.group_id === groupId);
        if (group?.locked_contrast) {
          throw new HumanApprovalRequiredError(
            `Non-human actor "${actor}" cannot modify display node "${node.node_id}" bound to locked DisplayGroup "${group.group_id}" without human GUI sign-off.`,
            { nodeId: node.node_id, groupId: group.group_id, actor },
          );
        }
      }
    }

    const beforeState = deepClone(this.state);
    const parentStateHash = sha256Hex(canonicalJson(beforeState));
    const nextState = deepClone(this.state);

    const existingIdx = nextState.display_dag.nodes.findIndex((n) => n.node_id === node.node_id);
    if (existingIdx >= 0) {
      nextState.display_dag.nodes[existingIdx] = deepClone(node);
    } else {
      nextState.display_dag.nodes.push(deepClone(node));
    }

    nextState.updated_utc = timestamp;
    nextState.audit_log.push(
      this.makeAuditEvent(timestamp, actor, options, 'display:upsert_node', node.node_id, {
        op: node.op,
        display_group: node.display_group,
      }),
    );

    const firewallCheck = verifyWorkspaceFirewall(nextState);
    if (!firewallCheck.ok) {
      throw new FirewallViolationError(
        `Display node firewall check failed: ${firewallCheck.violations.join('; ')}`,
        { violations: firewallCheck.violations },
      );
    }
    const validatedNext = deepClone(PixelogyWorkspaceV1Schema.parse(nextState));

    const syntheticStep = RecipeStepSchema.parse({
      stepId: `meta_display_${node.node_id}`,
      op: 'io.assignMetadata',
      params: { displayNodeId: node.node_id, op: node.op, isolatedDisplayDag: true },
    });
    const entry = deepClone(
      UndoHistoryEntrySchema.parse({
        cmdId: options.cmdId ?? this.nextId('cmd'),
        parentStateHash,
        command: syntheticStep,
        inversePatch: { displayNodeId: node.node_id, existed: existingIdx >= 0 },
        actor,
        timestamp,
      }),
    );

    this.state = deepClone(validatedNext);
    this.undoStack.push({ entry: deepClone(entry), beforeState, afterState: deepClone(validatedNext) });
    this.redoStack.length = 0;

    const stateHash = this.getStateHash();
    this.emit({
      kind: 'display',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return { state: deepClone(validatedNext), stateHash, node: deepClone(node) };
  }

  /**
   * Create or update a `DisplayGroup` (synchronized contrast lock across conditions).
   * Non-human actors cannot mutate an already-locked `DisplayGroup` without human sign-off.
   */
  upsertDisplayGroup(
    rawGroup: DisplayGroup,
    options: DispatchOptions = {},
  ): { state: PixelogyWorkspaceV1; stateHash: string; group: DisplayGroup } {
    const group = deepClone(DisplayGroupSchema.parse(deepClone(rawGroup)));
    const actor: ActorType = options.actor ?? 'human_gui';
    const timestamp = options.timestamp ?? new Date().toISOString();

    const existingIdx = this.state.display_dag.display_groups.findIndex((g) => g.group_id === group.group_id);
    if (existingIdx >= 0) {
      const existing = this.state.display_dag.display_groups[existingIdx]!;
      if (existing.locked_contrast && actor !== 'human_gui') {
        throw new HumanApprovalRequiredError(
          `Non-human actor "${actor}" cannot mutate locked DisplayGroup "${group.group_id}" without human GUI sign-off.`,
          { groupId: group.group_id, actor },
        );
      }
    }

    const beforeState = deepClone(this.state);
    const parentStateHash = sha256Hex(canonicalJson(beforeState));
    const nextState = deepClone(this.state);

    if (existingIdx >= 0) {
      nextState.display_dag.display_groups[existingIdx] = deepClone(group);
    } else {
      nextState.display_dag.display_groups.push(deepClone(group));
    }

    nextState.updated_utc = timestamp;
    nextState.audit_log.push(
      this.makeAuditEvent(timestamp, actor, options, 'display:upsert_group', group.group_id, {
        locked_contrast: group.locked_contrast,
        channels: Object.keys(group.channel_settings),
      }),
    );

    const validatedNext = deepClone(PixelogyWorkspaceV1Schema.parse(nextState));
    const entry = deepClone(
      UndoHistoryEntrySchema.parse({
        cmdId: options.cmdId ?? this.nextId('cmd'),
        parentStateHash,
        command: {
          stepId: `meta_group_${group.group_id}`,
          op: 'io.assignMetadata',
          params: { displayGroupId: group.group_id, isolatedDisplayDag: true },
        },
        actor,
        timestamp,
      }),
    );

    this.state = deepClone(validatedNext);
    this.undoStack.push({ entry: deepClone(entry), beforeState, afterState: deepClone(validatedNext) });
    this.redoStack.length = 0;

    const stateHash = this.getStateHash();
    this.emit({
      kind: 'display',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return { state: deepClone(validatedNext), stateHash, group: deepClone(group) };
  }

  /**
   * Register an immutable raw image asset. Raw assets cannot be overwritten once registered.
   */
  addRawAsset(
    rawAsset: RawAsset,
    options: DispatchOptions = {},
  ): { state: PixelogyWorkspaceV1; stateHash: string; asset: RawAsset } {
    const asset = deepClone(RawAssetSchema.parse(deepClone(rawAsset)));
    if (this.state.raw_assets.some((existing) => existing.asset_id === asset.asset_id)) {
      throw new FirewallViolationError(
        `Raw asset "${asset.asset_id}" already exists; immutable raw assets cannot be overwritten.`,
        { assetId: asset.asset_id },
      );
    }

    const actor: ActorType = options.actor ?? 'human_gui';
    const timestamp = options.timestamp ?? new Date().toISOString();
    const beforeState = deepClone(this.state);
    const parentStateHash = sha256Hex(canonicalJson(beforeState));
    const nextState = deepClone(this.state);

    nextState.raw_assets.push(deepClone(asset));
    nextState.updated_utc = timestamp;
    nextState.audit_log.push({
      event_id: this.nextId('evt'),
      timestamp_utc: timestamp,
      actor: {
        type: actor,
        user: options.user,
        agent_id: options.agentId,
        tool_call_id: options.toolCallId,
      },
      action: 'import_raw_asset',
      target: asset.asset_id,
      sha256_verified: true,
    });

    const validatedNext = deepClone(PixelogyWorkspaceV1Schema.parse(nextState));
    const entry = deepClone(
      UndoHistoryEntrySchema.parse({
        cmdId: options.cmdId ?? this.nextId('cmd'),
        parentStateHash,
        command: {
          stepId: `io_open_${asset.asset_id}`,
          op: 'io.open',
          params: { assetId: asset.asset_id, uri: asset.uri, sha256: asset.sha256 },
        },
        actor,
        timestamp,
      }),
    );

    this.state = deepClone(validatedNext);
    this.undoStack.push({ entry: deepClone(entry), beforeState, afterState: deepClone(validatedNext) });
    this.redoStack.length = 0;

    const stateHash = this.getStateHash();
    this.emit({
      kind: 'asset',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return { state: deepClone(validatedNext), stateHash, asset: deepClone(asset) };
  }

  /**
   * Acknowledge a Reviewer #2 WARNING finding with a mandatory scientific justification.
   * - Non-human actors CANNOT silently waive warnings/errors (`HumanApprovalRequiredError`).
   * - ERROR-severity blockers CANNOT be waived (`FirewallViolationError`).
   */
  acknowledgeIntegrityWarning(
    ruleId: string,
    justification: string,
    options: DispatchOptions = {},
  ): { state: PixelogyWorkspaceV1; stateHash: string } {
    const actor: ActorType = options.actor ?? 'human_gui';
    if (actor !== 'human_gui') {
      throw new HumanApprovalRequiredError(
        `Non-human actor "${actor}" cannot waive Reviewer #2 integrity finding "${ruleId}" without human GUI sign-off.`,
        { ruleId, actor },
      );
    }
    const trimmed = justification.trim();
    if (trimmed.length === 0) {
      throw new HumanApprovalRequiredError(
        `Acknowledging Reviewer #2 warning "${ruleId}" requires a non-empty scientific justification.`,
        { ruleId },
      );
    }

    if (!this.state.integrity_verdict) {
      throw new Error('Workspace has no integrity_verdict to acknowledge.');
    }

    const beforeState = deepClone(this.state);
    const parentStateHash = sha256Hex(canonicalJson(beforeState));
    const nextState = deepClone(this.state);
    const timestamp = options.timestamp ?? new Date().toISOString();

    const matching = nextState.integrity_verdict!.findings.filter((f) => f.rule_id === ruleId);
    if (matching.length === 0) {
      throw new Error(`Integrity finding "${ruleId}" not found in workspace integrity_verdict.`);
    }
    for (const finding of matching) {
      if (finding.severity === 'error') {
        throw new FirewallViolationError(
          `Reviewer #2 ERROR blocker "${ruleId}" cannot be waived; resolve the underlying issue before export.`,
          { ruleId },
        );
      }
      finding.acknowledged = true;
      finding.acknowledgement_note = trimmed;
    }

    nextState.updated_utc = timestamp;
    nextState.audit_log.push({
      event_id: this.nextId('evt'),
      timestamp_utc: timestamp,
      actor: { type: actor, user: options.user },
      action: 'audit:acknowledge_warning',
      target: ruleId,
      justification: trimmed,
    });

    const validatedNext = deepClone(PixelogyWorkspaceV1Schema.parse(nextState));
    const entry = deepClone(
      UndoHistoryEntrySchema.parse({
        cmdId: options.cmdId ?? this.nextId('cmd'),
        parentStateHash,
        command: {
          stepId: `audit_ack_${ruleId}_${this.seqCounter}`,
          op: 'audit.reviewer2',
          params: { acknowledgedRuleId: ruleId, justification: trimmed },
        },
        actor,
        timestamp,
      }),
    );

    this.state = deepClone(validatedNext);
    this.undoStack.push({ entry: deepClone(entry), beforeState, afterState: deepClone(validatedNext) });
    this.redoStack.length = 0;

    const stateHash = this.getStateHash();
    this.emit({
      kind: 'acknowledge',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return { state: deepClone(validatedNext), stateHash };
  }

  /**
   * Unlimited non-destructive Undo: restores the exact prior workspace snapshot.
   */
  undo(): UndoResult {
    const frame = this.undoStack.pop();
    if (!frame) {
      return {
        undone: false,
        state: this.getState(),
        stateHash: this.getStateHash(),
      };
    }

    this.state = deepClone(frame.beforeState);
    this.redoStack.push(frame);
    const stateHash = this.getStateHash();
    this.emit({
      kind: 'undo',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return {
      undone: true,
      entry: deepClone(frame.entry),
      state: this.getState(),
      stateHash,
    };
  }

  /**
   * Non-destructive Redo: replays the undone command deterministically and reports LRU cache status.
   */
  redo(): RedoResult {
    const frame = this.redoStack.pop();
    if (!frame) {
      return {
        redone: false,
        cacheHit: false,
        state: this.getState(),
        stateHash: this.getStateHash(),
      };
    }

    const cacheKey = frame.entry.resultCacheKey;
    const cacheHit = cacheKey ? this.resultCache.has(cacheKey) : false;
    if (cacheHit) {
      this.cacheHits += 1;
    }

    this.state = deepClone(frame.afterState);
    this.undoStack.push(frame);
    const stateHash = this.getStateHash();
    this.emit({
      kind: 'redo',
      stateHash,
      undoDepth: this.undoStack.length,
      redoDepth: this.redoStack.length,
    });

    return {
      redone: true,
      entry: deepClone(frame.entry),
      cacheHit,
      state: this.getState(),
      stateHash,
    };
  }

  /**
   * Export a clean, standalone `RecipeV1` suitable for headless batch/HPC execution
   * and 1-click Python / ImageJ transpilation.
   * Automatically strips rejected `overlay.*` proposals and preserves deterministic ordering.
   */
  exportCleanRecipe(): RecipeV1 {
    const rejectedOverlayIds = new Set(
      this.state.overlays.filter((item) => item.status === 'rejected').map((item) => item.overlay_id),
    );
    const proposedOverlayIds = new Set(
      this.state.overlays.filter((item) => item.status === 'proposed').map((item) => item.overlay_id),
    );

    const cleanSteps = this.state.quant_dag.steps.filter((step) => {
      if (step.op === 'overlay.reject') {
        return false;
      }
      if (step.op === 'overlay.propose' || step.op === 'overlay.accept') {
        const overlayId = typeof step.params['overlay_id'] === 'string'
          ? step.params['overlay_id']
          : typeof step.params['overlayId'] === 'string'
            ? step.params['overlayId']
            : undefined;
        if (overlayId && (rejectedOverlayIds.has(overlayId) || proposedOverlayIds.has(overlayId))) {
          return false;
        }
      }
      return true;
    });

    return RecipeV1Schema.parse({
      ...deepClone(this.state.quant_dag),
      steps: cleanSteps,
    });
  }

  // -------------------------------------------------------------------------
  // Internal Helpers
  // -------------------------------------------------------------------------

  private applyOverlayPropose(
    nextState: PixelogyWorkspaceV1,
    step: RecipeStep,
    actor: ActorType,
    timestamp: string,
    inversePatch: Record<string, unknown>,
  ): void {
    const params = step.params;
    const overlayId = String(params['overlay_id'] ?? params['overlayId'] ?? this.nextId('ovl'));
    // Persist resolved overlay_id onto step.params so exportCleanRecipe() always tracks auto-ID proposals
    params['overlay_id'] = overlayId;
    const assetId = String(
      params['asset_id'] ?? params['assetId'] ?? nextState.raw_assets[0]?.asset_id ?? 'raw_default',
    );
    const kind = (params['kind'] ?? 'roi_rect') as OverlayItem['kind'];
    const label = String(params['label'] ?? `Proposed ${kind}`);
    const colorHex = typeof params['color_hex'] === 'string'
      ? params['color_hex']
      : typeof params['colorHex'] === 'string'
        ? params['colorHex']
        : '#56B4E9';
    const geometryPx = deepClone((params['geometry_px'] ?? params['geometryPx'] ?? {}) as Record<string, unknown>);
    const geometryUm = params['geometry_um'] !== undefined || params['geometryUm'] !== undefined
      ? deepClone((params['geometry_um'] ?? params['geometryUm']) as Record<string, unknown>)
      : undefined;
    const proposalId = typeof params['proposal_id'] === 'string'
      ? params['proposal_id']
      : typeof params['proposalId'] === 'string'
        ? params['proposalId']
        : `prop_${step.stepId}`;

    // Always force HITL staging status = 'proposed' regardless of caller params!
    const overlay = OverlayItemSchema.parse({
      overlay_id: overlayId,
      asset_id: assetId,
      kind,
      label,
      status: 'proposed',
      actor,
      proposal_id: proposalId,
      color_hex: colorHex,
      geometry_px: geometryPx,
      geometry_um: geometryUm,
      created_utc: timestamp,
      updated_utc: timestamp,
    });

    const existingIdx = nextState.overlays.findIndex((item) => item.overlay_id === overlayId);
    if (existingIdx >= 0) {
      const existing = nextState.overlays[existingIdx]!;
      if ((existing.status !== 'proposed' || existing.actor === 'human_gui') && actor !== 'human_gui') {
        throw new HumanApprovalRequiredError(
          `Non-human actor "${actor}" cannot overwrite overlay "${overlayId}" (status="${existing.status}", actor="${existing.actor}") without human GUI sign-off.`,
          { overlayId, existingStatus: existing.status, existingActor: existing.actor, actor },
        );
      }
      inversePatch['previousOverlay'] = deepClone(existing);
      nextState.overlays[existingIdx] = overlay;
    } else {
      inversePatch['createdOverlayId'] = overlayId;
      nextState.overlays.push(overlay);
    }
  }

  private applyOverlayTransition(
    nextState: PixelogyWorkspaceV1,
    step: RecipeStep,
    actor: ActorType,
    timestamp: string,
    targetStatus: 'accepted' | 'rejected',
    inversePatch: Record<string, unknown>,
  ): void {
    if (actor !== 'human_gui') {
      throw new HumanApprovalRequiredError(
        `Non-human actor "${actor}" cannot ${targetStatus === 'accepted' ? 'accept' : 'reject'} proposed overlays; human GUI sign-off is mandatory.`,
        { stepId: step.stepId, op: step.op, actor },
      );
    }

    const overlayId = String(step.params['overlay_id'] ?? step.params['overlayId'] ?? '');
    if (!overlayId) {
      throw new OverlayTransitionError(`${step.op} requires params.overlay_id.`, { stepId: step.stepId });
    }

    const idx = nextState.overlays.findIndex((item) => item.overlay_id === overlayId);
    if (idx < 0) {
      throw new OverlayTransitionError(`Overlay "${overlayId}" does not exist.`, { overlayId });
    }

    const current = nextState.overlays[idx]!;
    if (current.status !== 'proposed') {
      throw new OverlayTransitionError(
        `Invalid HITL overlay transition: cannot move overlay "${overlayId}" from "${current.status}" to "${targetStatus}". Only "proposed" overlays can be accepted or rejected.`,
        { overlayId, currentStatus: current.status, targetStatus },
      );
    }

    inversePatch['previousOverlay'] = deepClone(current);
    const editedGeometryPx = (step.params['edited_geometry_px'] ?? step.params['editedGeometryPx']) as
      | Record<string, unknown>
      | undefined;

    nextState.overlays[idx] = OverlayItemSchema.parse({
      ...current,
      status: targetStatus,
      actor,
      geometry_px: editedGeometryPx ? deepClone(editedGeometryPx) : current.geometry_px,
      updated_utc: timestamp,
    });
  }

  private applyCalibrationUpdate(
    nextState: PixelogyWorkspaceV1,
    step: RecipeStep,
    inversePatch: Record<string, unknown>,
  ): void {
    const assetId = typeof step.params['assetId'] === 'string'
      ? step.params['assetId']
      : typeof step.params['asset_id'] === 'string'
        ? step.params['asset_id']
        : undefined;
    if (!assetId) return;

    const asset = nextState.raw_assets.find((item) => item.asset_id === assetId);
    if (!asset) return;

    inversePatch['previousCalibration'] = deepClone(asset.pixel_calibration);
    const pxX = step.params['physicalSizeX'] ?? step.params['physical_size_x'];
    const pxY = step.params['physicalSizeY'] ?? step.params['physical_size_y'];
    const pxZ = step.params['physicalSizeZ'] ?? step.params['physical_size_z'];
    if (typeof pxX === 'number' && Number.isFinite(pxX) && pxX > 0) {
      asset.pixel_calibration.physical_size_x = pxX;
    }
    if (typeof pxY === 'number' && Number.isFinite(pxY) && pxY > 0) {
      asset.pixel_calibration.physical_size_y = pxY;
    }
    if (typeof pxZ === 'number' && Number.isFinite(pxZ) && pxZ > 0) {
      asset.pixel_calibration.physical_size_z = pxZ;
    }
    if (typeof step.params['unit'] === 'string' && step.params['unit'].trim().length > 0) {
      asset.pixel_calibration.unit = step.params['unit'];
    }
    asset.pixel_calibration.source = 'manual_command';
  }

  private computeResultCacheKey(state: PixelogyWorkspaceV1, step: RecipeStep): string {
    const assetDigest = state.raw_assets
      .map((asset) => ({
        asset_id: asset.asset_id,
        sha256: asset.sha256,
        pixel_calibration: asset.pixel_calibration,
      }))
      .sort((a, b) => a.asset_id.localeCompare(b.asset_id));
    const upstreamSteps = state.quant_dag.steps.slice(0, -1).map((s) => ({
      stepId: s.stepId,
      op: s.op,
      inputs: s.inputs ?? [],
      params: s.params,
    }));
    return sha256Hex(
      canonicalJson({
        assets: assetDigest,
        seed: state.quant_dag.determinism.seed,
        upstreamSteps,
        op: step.op,
        inputs: step.inputs ?? [],
        params: step.params,
      }),
    );
  }

  private executeWithCache(
    step: RecipeStep,
    workspace: PixelogyWorkspaceV1,
    cacheKey: string,
  ): StepExecutionResult {
    const cached = this.resultCache.get(cacheKey);
    if (cached !== undefined) {
      this.cacheHits += 1;
      // Refresh LRU ordering
      this.resultCache.delete(cacheKey);
      this.resultCache.set(cacheKey, cached);
      return { cacheKey, cacheHit: true, output: deepClone(cached) };
    }

    this.cacheMisses += 1;
    const executor = this.executors.get(step.op);
    const output = executor
      ? executor(deepClone(step), deepClone(workspace))
      : { executed: true, op: step.op, stepId: step.stepId };

    if (this.resultCache.size >= this.maxCacheEntries) {
      const oldestKey = this.resultCache.keys().next().value;
      if (oldestKey !== undefined) {
        this.resultCache.delete(oldestKey);
      }
    }
    const storedOutput = deepClone(output);
    this.resultCache.set(cacheKey, storedOutput);
    return { cacheKey, cacheHit: false, output: deepClone(storedOutput) };
  }

  private makeAuditEvent(
    timestamp: string,
    actor: ActorType,
    options: DispatchOptions,
    action: string,
    target: string,
    paramsDiff?: Record<string, unknown>,
  ): AuditLogEvent {
    return {
      event_id: this.nextId('evt'),
      timestamp_utc: timestamp,
      actor: {
        type: actor,
        user: options.user,
        agent_id: options.agentId,
        tool_call_id: options.toolCallId,
      },
      action,
      target,
      params_diff: paramsDiff,
    };
  }

  private nextId(prefix: string): string {
    this.seqCounter += 1;
    return `${prefix}_${String(this.seqCounter).padStart(5, '0')}`;
  }

  private emit(event: DispatcherChangeEvent): void {
    for (const listener of this.listeners) {
      listener(event);
    }
  }
}
