import { z } from 'zod';
import { PrivacyTierSchema } from './ai.js';
import { FigureSceneIRSchema, JournalPresetIdSchema } from './figure.js';
import { ActorTypeSchema, RecipeV1Schema } from './recipe.js';

/**
 * Canonical `.pixelogy.json` (`bioimg-workspace-v1`) workspace schema.
 *
 * Enforces:
 * - Immutable `raw_assets[]` with SHA-256 / BLAKE3 / OME-Zarr Merkle provenance
 * - Type-firewalled `quant_dag` (RecipeV1) vs `display_dag`
 * - HITL `overlays[]` (`status: "proposed" | "accepted" | "rejected"`)
 * - Biological replicate hierarchy (`experiment_id -> biological_replicate_id -> technical_replicate_id -> object_id`)
 * - Embedded `figures[]` (`FigureSceneIR[]`), `audit_log[]`, and `integrity_verdict`
 */

export const BiologicalReplicateHierarchySchema = z.object({
  experiment_id: z.string().min(1),
  biological_replicate_id: z.string().min(1),
  technical_replicate_id: z.string().min(1),
  object_id: z.string().min(1).optional(),
  condition: z.string().min(1),
  donor_label: z.string().optional(),
  timepoint: z.string().optional(),
  dose: z.string().optional(),
});
export type BiologicalReplicateHierarchy = z.infer<typeof BiologicalReplicateHierarchySchema>;

export const RawHistogramSummarySchema = z.object({
  min: z.number().finite(),
  p01: z.number().finite(),
  median: z.number().finite(),
  p99: z.number().finite(),
  max: z.number().finite(),
  saturated_pixels: z.number().int().nonnegative(),
  zero_pixels: z.number().int().nonnegative(),
});
export type RawHistogramSummary = z.infer<typeof RawHistogramSummarySchema>;

export const PixelCalibrationSchema = z.object({
  um_per_px: z.number().finite().positive().nullable().optional(),
  physical_size_x: z.number().finite().positive().nullable().optional(),
  physical_size_y: z.number().finite().positive().nullable().optional(),
  physical_size_z: z.number().finite().positive().nullable().optional(),
  unit: z.string().default('um'),
  time_increment_s: z.number().finite().positive().nullable().optional(),
  source: z.string().default('uncalibrated'),
});
export type PixelCalibration = z.infer<typeof PixelCalibrationSchema>;

export const RawAssetSchema = z
  .object({
    asset_id: z.string().min(1),
    uri: z.string().min(1),
    modality: z.string().min(1),
    hash_mode: z.enum(['full_file_sha256', 'streaming_sha256_blake3', 'ome_zarr_chunk_merkle']),
    sha256: z.string().regex(/^[0-9a-fA-F]{64}$/),
    blake3: z.string().regex(/^[0-9a-fA-F]{64}$/),
    chunk_merkle_root: z.string().regex(/^[0-9a-fA-F]{64}$/).optional(),
    file_bytes: z.number().int().nonnegative(),
    dimensions: z.object({
      T: z.number().int().positive(),
      C: z.number().int().positive(),
      Z: z.number().int().positive(),
      Y: z.number().int().positive(),
      X: z.number().int().positive(),
    }),
    dtype: z.enum(['uint8', 'uint12', 'uint16', 'int16', 'float16', 'float32', 'float64']),
    effective_bit_depth: z.number().int().min(8).max(64),
    detector_ceiling: z.number().finite().positive(),
    pixel_calibration: PixelCalibrationSchema,
    acquisition_metadata: z.record(z.string(), z.unknown()).default({}),
    raw_histogram_summary: z.record(z.string(), RawHistogramSummarySchema).default({}),
    replicate_hierarchy: BiologicalReplicateHierarchySchema.optional(),
  })
  .superRefine((asset, ctx) => {
    if (asset.hash_mode === 'ome_zarr_chunk_merkle' && !asset.chunk_merkle_root) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['chunk_merkle_root'],
        message: 'RawAsset requires chunk_merkle_root when hash_mode is "ome_zarr_chunk_merkle"',
      });
    }
  });
export type RawAsset = z.infer<typeof RawAssetSchema>;

export const DisplayChannelSettingsSchema = z
  .object({
    min: z.number().finite(),
    max: z.number().finite(),
    gamma: z.number().positive().finite().default(1.0),
    invert: z.boolean().default(false),
    lut: z.string().default('grayscale'),
    visible: z.boolean().default(true),
    color_hex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).optional(),
  })
  .refine((c) => c.min < c.max, {
    message: 'DisplayChannelSettings requires min < max',
    path: ['max'],
  });
export type DisplayChannelSettings = z.infer<typeof DisplayChannelSettingsSchema>;

export const DisplayGroupSchema = z.object({
  group_id: z.string().min(1),
  name: z.string().min(1).optional(),
  locked_contrast: z.boolean().default(true),
  channel_settings: z.record(z.string(), DisplayChannelSettingsSchema),
});
export type DisplayGroup = z.infer<typeof DisplayGroupSchema>;

/**
 * Explicit allowlist of non-destructive display operations permitted in `display_dag`.
 * Prohibited pixel-retouching tools (clone stamp, healing brush, spot healing, patch,
 * local dodge/burn, eraser, GenAI inpaint) are structurally unrepresentable.
 */
export const DisplayOpSchema = z.enum([
  'display.window_level',
  'display.set_lut',
  'display.setLut',
  'display.set_contrast',
  'display.setMinMax',
  'display.invert',
  'display.gamma',
  'display.composite_merge',
  'display.hilo_overlay',
  'display.cvd_simulation',
  'display.projection',
  'display.crop',
  'display.splice_lanes',
  'display.annotate_scale_bar',
  'display.render_overlays',
  'blot.strip_extract',
]);
export type DisplayOp = z.infer<typeof DisplayOpSchema>;

export const DisplayNodeSchema = z.object({
  node_id: z.string().min(1),
  domain: z.literal('display'),
  op: DisplayOpSchema,
  inputs: z.array(z.string().min(1)),
  display_group: z.string().min(1).optional(),
  params: z.record(z.string(), z.unknown()).default({}),
});
export type DisplayNode = z.infer<typeof DisplayNodeSchema>;

export const DisplayDagSchema = z.object({
  display_groups: z.array(DisplayGroupSchema).default([]),
  nodes: z.array(DisplayNodeSchema).default([]),
});
export type DisplayDag = z.infer<typeof DisplayDagSchema>;

export const OverlayStatusSchema = z.enum(['proposed', 'accepted', 'rejected']);
export type OverlayStatus = z.infer<typeof OverlayStatusSchema>;

export const OverlayItemSchema = z
  .object({
    overlay_id: z.string().min(1),
    asset_id: z.string().min(1),
    kind: z.enum(['roi_rect', 'roi_polygon', 'roi_line', 'blot_lane', 'blot_band', 'cell_mask', 'puncta', 'spatial_gate']),
    label: z.string().min(1),
    status: OverlayStatusSchema.default('accepted'),
    actor: ActorTypeSchema.default('human_gui'),
    proposal_id: z.string().min(1).optional(),
    color_hex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#56B4E9'),
    geometry_px: z.record(z.string(), z.unknown()),
    geometry_um: z.record(z.string(), z.unknown()).optional(),
    replicate_hierarchy: BiologicalReplicateHierarchySchema.optional(),
    created_utc: z.string().datetime({ offset: true }),
    updated_utc: z.string().datetime({ offset: true }).optional(),
  })
  .refine((item) => item.status !== 'accepted' || item.actor === 'human_gui', {
    message: 'Only human_gui actors can hold status="accepted" overlays; human sign-off is required',
    path: ['status'],
  });
export type OverlayItem = z.infer<typeof OverlayItemSchema>;

export const AuditLogEventSchema = z.object({
  event_id: z.string().min(1),
  timestamp_utc: z.string().datetime({ offset: true }),
  actor: z.object({
    type: ActorTypeSchema,
    user: z.string().optional(),
    agent_id: z.string().optional(),
    tool_call_id: z.string().optional(),
  }),
  action: z.string().min(1),
  target: z.string().min(1),
  sha256_verified: z.boolean().optional(),
  params_diff: z.record(z.string(), z.unknown()).optional(),
  justification: z.string().optional(),
});
export type AuditLogEvent = z.infer<typeof AuditLogEventSchema>;

export const Reviewer2RuleIdSchema = z.enum([
  'INT-001',
  'INT-002',
  'INT-003',
  'INT-004',
  'INT-005',
  'INT-006',
  'INT-007',
  'INT-008',
  'INT-009',
  'INT-010',
  'INT-011',
]);
export type Reviewer2RuleId = z.infer<typeof Reviewer2RuleIdSchema>;

export const RustJournalProfileSchema = z.enum([
  'nature_portfolio',
  'cell_press',
  'science_aaas',
  'jbc_asbmb',
  'embo_press',
  'e_life',
  'plos',
  'quarep_limi',
]);
export type RustJournalProfile = z.infer<typeof RustJournalProfileSchema>;

export const IntegrityJournalProfileSchema = z.union([
  JournalPresetIdSchema,
  RustJournalProfileSchema,
]);
export type IntegrityJournalProfile = z.infer<typeof IntegrityJournalProfileSchema>;

export const DuplicationMatchSchema = z.object({
  panel_a: z.string().min(1),
  panel_b: z.string().min(1),
  transform: z.string().min(1),
  ncc: z.number().finite(),
  phash_hamming: z.number().int().nonnegative(),
});
export type DuplicationMatch = z.infer<typeof DuplicationMatchSchema>;

export const IntegrityFindingSchema = z
  .object({
    rule_id: Reviewer2RuleIdSchema,
    code: z.string().min(1).optional(),
    severity: z.enum(['error', 'warning', 'info']),
    title: z.string().min(1).optional(),
    message: z.string().min(1),
    target_id: z.string().optional(),
    panel_ids: z.array(z.string().min(1)).optional(),
    remediation: z.string().optional(),
    acknowledged: z.boolean().default(false),
    acknowledgement_note: z.string().optional(),
  })
  .superRefine((f, ctx) => {
    if (f.severity === 'error' && f.acknowledged) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['acknowledged'],
        message: 'ERROR-severity Reviewer #2 findings cannot be acknowledged or waived',
      });
    }
    if (f.acknowledged && (!f.acknowledgement_note || f.acknowledgement_note.trim().length === 0)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['acknowledgement_note'],
        message: 'Acknowledged Reviewer #2 findings require a non-empty acknowledgement_note',
      });
    }
  });
export type IntegrityFinding = z.infer<typeof IntegrityFindingSchema>;

export const IntegrityVerdictSchema = z
  .object({
    auditor_version: z.string().min(1),
    journal_profile: IntegrityJournalProfileSchema,
    error_count: z.number().int().nonnegative().optional(),
    warning_count: z.number().int().nonnegative().optional(),
    info_count: z.number().int().nonnegative().optional(),
    errors: z.number().int().nonnegative().optional(),
    warnings: z.number().int().nonnegative().optional(),
    infos: z.number().int().nonnegative().optional(),
    passed: z.boolean(),
    findings: z.array(IntegrityFindingSchema).default([]),
    duplication_matches: z.array(DuplicationMatchSchema).optional(),
    checked_utc: z.string().datetime({ offset: true }).optional(),
  })
  .superRefine((v, ctx) => {
    if (v.error_count === undefined && v.errors === undefined) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['error_count'],
        message: 'IntegrityVerdict requires either error_count or errors',
      });
    }
    if (v.warning_count === undefined && v.warnings === undefined) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['warning_count'],
        message: 'IntegrityVerdict requires either warning_count or warnings',
      });
    }
    if (v.error_count !== undefined && v.errors !== undefined && v.error_count !== v.errors) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['error_count'],
        message: `IntegrityVerdict mismatch between error_count (${v.error_count}) and errors (${v.errors})`,
      });
    }
    if (v.warning_count !== undefined && v.warnings !== undefined && v.warning_count !== v.warnings) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['warning_count'],
        message: `IntegrityVerdict mismatch between warning_count (${v.warning_count}) and warnings (${v.warnings})`,
      });
    }
    if (v.info_count !== undefined && v.infos !== undefined && v.info_count !== v.infos) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['info_count'],
        message: `IntegrityVerdict mismatch between info_count (${v.info_count}) and infos (${v.infos})`,
      });
    }

    const effectiveErrors = v.error_count ?? v.errors ?? 0;
    if (effectiveErrors > 0 && v.passed) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['passed'],
        message: 'IntegrityVerdict cannot set passed=true when errors > 0',
      });
    }
    const errorFindings = v.findings.filter((f) => f.severity === 'error').length;
    if (errorFindings > 0 && v.passed) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['passed'],
        message: 'IntegrityVerdict cannot set passed=true when error-severity findings are present',
      });
    }
    if (errorFindings > effectiveErrors) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: [v.error_count !== undefined ? 'error_count' : 'errors'],
        message: `IntegrityVerdict errors count (${effectiveErrors}) is lower than error findings (${errorFindings})`,
      });
    }
  });
export type IntegrityVerdict = z.infer<typeof IntegrityVerdictSchema>;

export const PixelogyWorkspaceV1Schema = z
  .object({
    $schema: z.string().url().optional(),
    schema_version: z.literal('bioimg-workspace-v1'),
    workspace_id: z.string().min(1),
    name: z.string().min(1),
    created_utc: z.string().datetime({ offset: true }),
    updated_utc: z.string().datetime({ offset: true }).optional(),
    privacy_tier: PrivacyTierSchema.default('open_local_default'),
    software: z.object({
      name: z.string().default('Pixelogy'),
      version: z.string().min(1),
      git_commit: z.string().optional(),
    }),
    raw_assets: z.array(RawAssetSchema),
    replicate_hierarchy: z.array(BiologicalReplicateHierarchySchema).default([]),
    quant_dag: RecipeV1Schema,
    display_dag: DisplayDagSchema.default({ display_groups: [], nodes: [] }),
    overlays: z.array(OverlayItemSchema).default([]),
    figures: z.array(FigureSceneIRSchema).default([]),
    audit_log: z.array(AuditLogEventSchema).default([]),
    integrity_verdict: IntegrityVerdictSchema.optional(),
  })
  .superRefine((ws, ctx) => {
    const seenAssetIds = new Set<string>();
    for (let i = 0; i < ws.raw_assets.length; i += 1) {
      const id = ws.raw_assets[i]!.asset_id;
      if (seenAssetIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['raw_assets', i, 'asset_id'],
          message: `Duplicate raw_assets asset_id "${id}"`,
        });
      }
      seenAssetIds.add(id);
    }

    const seenStepIds = new Set<string>();
    for (let i = 0; i < ws.quant_dag.steps.length; i += 1) {
      const id = ws.quant_dag.steps[i]!.stepId;
      if (seenStepIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['quant_dag', 'steps', i, 'stepId'],
          message: `Duplicate quant_dag stepId "${id}"`,
        });
      }
      seenStepIds.add(id);
    }

    const displayGroupIds = new Set<string>();
    for (let i = 0; i < ws.display_dag.display_groups.length; i += 1) {
      const id = ws.display_dag.display_groups[i]!.group_id;
      if (displayGroupIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['display_dag', 'display_groups', i, 'group_id'],
          message: `Duplicate display_dag display_groups group_id "${id}"`,
        });
      }
      displayGroupIds.add(id);
    }

    const displayNodeIds = new Set<string>();
    for (let i = 0; i < ws.display_dag.nodes.length; i += 1) {
      const id = ws.display_dag.nodes[i]!.node_id;
      if (displayNodeIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['display_dag', 'nodes', i, 'node_id'],
          message: `Duplicate display_dag node_id "${id}"`,
        });
      }
      displayNodeIds.add(id);
    }

    const seenOverlayIds = new Set<string>();
    for (let i = 0; i < ws.overlays.length; i += 1) {
      const id = ws.overlays[i]!.overlay_id;
      if (seenOverlayIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['overlays', i, 'overlay_id'],
          message: `Duplicate overlays overlay_id "${id}"`,
        });
      }
      seenOverlayIds.add(id);
    }

    const seenFigureIds = new Set<string>();
    for (let i = 0; i < ws.figures.length; i += 1) {
      const id = ws.figures[i]!.figureId;
      if (seenFigureIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['figures', i, 'figureId'],
          message: `Duplicate figures figureId "${id}"`,
        });
      }
      seenFigureIds.add(id);
    }

    for (let i = 0; i < ws.quant_dag.steps.length; i += 1) {
      const step = ws.quant_dag.steps[i]!;
      for (const inputId of step.inputs ?? []) {
        const baseId = inputId.split(':')[0]?.trim() ?? inputId;
        if (displayNodeIds.has(inputId) || displayNodeIds.has(baseId)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['quant_dag', 'steps', i, 'inputs'],
            message: `Firewall violation: quant_dag step "${step.stepId}" cannot consume display_dag node "${inputId}".`,
          });
        }
      }
    }
  });
export type PixelogyWorkspaceV1 = z.infer<typeof PixelogyWorkspaceV1Schema>;
