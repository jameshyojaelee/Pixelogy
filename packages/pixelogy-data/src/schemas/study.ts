import { z } from 'zod';

/**
 * Portable `.pixelogy-study` workspace bundle schemas (`pixelogy-study-v1`),
 * matching `crates/pixelogy-engine/src/study.rs`.
 */

const SHA256_RE = /^[0-9a-f]{64}$/i;

export const STUDY_SCHEMA_VERSION = 'pixelogy-study-v1' as const;

export const StudyCalibrationSchema = z.object({
  um_per_px: z.number().finite().positive().nullable().optional(),
  voxel_size_um: z
    .tuple([z.number().finite().positive(), z.number().finite().positive(), z.number().finite().positive()])
    .nullable()
    .optional(),
  calibrated: z.boolean().default(false),
});
export type StudyCalibration = z.infer<typeof StudyCalibrationSchema>;

export const StudySourceRefSchema = z.object({
  source_id: z.string().min(1),
  path: z.string().min(1),
  format: z.string().min(1),
  sha256: z.string().regex(SHA256_RE),
  blake3: z.string().regex(SHA256_RE),
  byte_len: z.number().int().nonnegative(),
  dimensions_xyztc: z.tuple([
    z.number().int().nonnegative(),
    z.number().int().nonnegative(),
    z.number().int().nonnegative(),
    z.number().int().nonnegative(),
    z.number().int().nonnegative(),
  ]),
  calibration: StudyCalibrationSchema.default({ calibrated: false }),
  read_only: z.literal(true).default(true),
});
export type StudySourceRef = z.infer<typeof StudySourceRefSchema>;

export const ChannelDisplayStateSchema = z.object({
  source_id: z.string().min(1),
  channel_index: z.number().int().nonnegative(),
  channel_name: z.string().min(1),
  lut_name: z.string().min(1),
  min_val: z.number().finite(),
  max_val: z.number().finite(),
  gamma: z.number().finite().positive().default(1.0),
  invert: z.boolean().default(false),
  visible: z.boolean().default(true),
  color_hex: z.string().regex(/^#[0-9A-Fa-f]{6}$/),
});
export type ChannelDisplayState = z.infer<typeof ChannelDisplayStateSchema>;

export const StudyRoiKindSchema = z.enum(['rect', 'polygon', 'ellipse', 'point', 'mask_instance']);
export type StudyRoiKind = z.infer<typeof StudyRoiKindSchema>;

export const StudyRoiSchema = z.object({
  roi_id: z.string().min(1),
  label: z.string().min(1),
  kind: StudyRoiKindSchema,
  z_slice: z.number().int().nonnegative().nullable().optional(),
  t_frame: z.number().int().nonnegative().nullable().optional(),
  coordinates: z.array(z.tuple([z.number().finite(), z.number().finite()])).default([]),
  instance_id: z.number().int().nonnegative().nullable().optional(),
  metadata: z.record(z.string(), z.string()).default({}),
});
export type StudyRoi = z.infer<typeof StudyRoiSchema>;

export const StudyRoiSetSchema = z.object({
  set_id: z.string().min(1),
  name: z.string().min(1),
  source_id: z.string().min(1),
  rois: z.array(StudyRoiSchema).default([]),
});
export type StudyRoiSet = z.infer<typeof StudyRoiSetSchema>;

export const GateOpSchema = z.enum(['gt', 'gte', 'lt', 'lte', 'between', 'eq', 'ne']);
export type GateOp = z.infer<typeof GateOpSchema>;

export const StudyGateSchema = z.object({
  gate_id: z.string().min(1),
  name: z.string().min(1),
  table_id: z.string().min(1),
  column: z.string().min(1),
  op: GateOpSchema,
  min_value: z.number().finite().nullable().optional(),
  max_value: z.number().finite().nullable().optional(),
  match_text: z.string().nullable().optional(),
  enabled: z.boolean().default(true),
});
export type StudyGate = z.infer<typeof StudyGateSchema>;

export const StudyPlotKindSchema = z.enum([
  'scatter',
  'histogram',
  'violin',
  'box_plot',
  'line',
  'bar',
  'heatmap',
]);
export type StudyPlotKind = z.infer<typeof StudyPlotKindSchema>;

export const StudyPlotLayoutSchema = z.object({
  plot_id: z.string().min(1),
  title: z.string().min(1),
  kind: StudyPlotKindSchema,
  table_id: z.string().min(1),
  x_column: z.string().min(1),
  y_column: z.string().nullable().optional(),
  group_column: z.string().nullable().optional(),
  gate_ids: z.array(z.string()).default([]),
});
export type StudyPlotLayout = z.infer<typeof StudyPlotLayoutSchema>;

export const HumanEditActionSchema = z.enum([
  'split',
  'merge',
  'delete',
  'add',
  'relabel',
  'boundary_refine',
]);
export type HumanEditAction = z.infer<typeof HumanEditActionSchema>;

export const HumanEditRecordSchema = z.object({
  edit_id: z.string().min(1),
  timestamp_utc: z.string().min(1),
  mask_id: z.string().min(1),
  instance_id: z.number().int().nonnegative(),
  action: HumanEditActionSchema,
  reviewer: z.string().min(1),
  note: z.string().default(''),
  before_sha256: z.string().regex(SHA256_RE),
  after_sha256: z.string().regex(SHA256_RE),
});
export type HumanEditRecord = z.infer<typeof HumanEditRecordSchema>;

export const RuoComplianceFlagsSchema = z.object({
  research_use_only: z.boolean().default(true),
  not_for_clinical_diagnosis: z.boolean().default(true),
  disclaimer: z
    .string()
    .default('Research Use Only (RUO). Not validated or cleared for clinical diagnostic use.'),
  display_quant_firewall_verified: z.boolean().default(true),
});
export type RuoComplianceFlags = z.infer<typeof RuoComplianceFlagsSchema>;

export const StudyProvenanceNodeSchema = z.object({
  node_id: z.string().min(1),
  kind: z.string().min(1),
  parent_ids: z.array(z.string()).default([]),
  params_json: z.string().default(''),
  output_sha256: z.string().regex(SHA256_RE),
  node_sha256: z.string().regex(SHA256_RE),
});
export type StudyProvenanceNode = z.infer<typeof StudyProvenanceNodeSchema>;

export const StudyMaskDtypeSchema = z.enum(['u8', 'u16']);
export type StudyMaskDtype = z.infer<typeof StudyMaskDtypeSchema>;

export const StudyMaskEntrySchema = z.object({
  mask_id: z.string().min(1),
  source_id: z.string().min(1),
  relative_path: z.string().min(1),
  width: z.number().int().positive(),
  height: z.number().int().positive(),
  dtype: StudyMaskDtypeSchema,
  instance_count: z.number().int().nonnegative(),
  sha256: z.string().regex(SHA256_RE),
  blake3: z.string().regex(SHA256_RE),
});
export type StudyMaskEntry = z.infer<typeof StudyMaskEntrySchema>;

export const StudyTableEntrySchema = z.object({
  table_id: z.string().min(1),
  name: z.string().min(1),
  relative_path: z.string().min(1),
  columns: z.array(z.string()),
  row_count: z.number().int().nonnegative(),
  sha256: z.string().regex(SHA256_RE),
  blake3: z.string().regex(SHA256_RE),
});
export type StudyTableEntry = z.infer<typeof StudyTableEntrySchema>;

export const StudyExportEntrySchema = z.object({
  name: z.string().min(1),
  relative_path: z.string().min(1),
  media_type: z.string().min(1),
  byte_len: z.number().int().nonnegative(),
  sha256: z.string().regex(SHA256_RE),
  blake3: z.string().regex(SHA256_RE),
});
export type StudyExportEntry = z.infer<typeof StudyExportEntrySchema>;

export const StudyManifestSchema = z.object({
  schema_version: z.literal(STUDY_SCHEMA_VERSION),
  study_id: z.string().min(1),
  title: z.string().min(1),
  description: z.string().default(''),
  created_utc: z.string().min(1),
  updated_utc: z.string().min(1),
  software_version: z.string().min(1),
  sources: z.array(StudySourceRefSchema).default([]),
  display_states: z.array(ChannelDisplayStateSchema).default([]),
  roi_sets: z.array(StudyRoiSetSchema).default([]),
  active_gates: z.array(StudyGateSchema).default([]),
  plot_layouts: z.array(StudyPlotLayoutSchema).default([]),
  human_edited_instances: z.array(HumanEditRecordSchema).default([]),
  ruo_flags: RuoComplianceFlagsSchema.default({}),
  masks: z.array(StudyMaskEntrySchema).default([]),
  tables: z.array(StudyTableEntrySchema).default([]),
  exports: z.array(StudyExportEntrySchema).default([]),
  provenance_dag: z.array(StudyProvenanceNodeSchema).default([]),
  provenance_root_sha256: z.string().default(''),
});
export type StudyManifest = z.infer<typeof StudyManifestSchema>;
