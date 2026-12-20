import { z } from 'zod';

/**
 * Shared deterministic command and recipe schema (`RecipeV1`) driving:
 * - Studio GUI & event-sourced Undo/Redo
 * - Headless HPC & npm CLI (`--json`)
 * - STDIO & Streamable HTTP MCP Server
 * - 1-click zero-lock-in Python (`scikit-image`/`tifffile`/`napari`) and ImageJ `.ijm` transpiler
 */

export const ModalitySchema = z.enum([
  'western_blot',
  'dna_gel',
  'fluorescence_2d',
  'fluorescence_3d_zstack',
  'multiplex_if_spatial',
  'brightfield_histology',
  'colony_assay',
  'spheroid_assay',
  'wound_healing_assay',
  // V2 bio-imaging modalities
  'emsa_gel_shift',
  'dige_2d_page',
  'cytokine_array',
  'tlc_plate',
  'fish_cytogenetics',
  'comet_assay',
  'frap_kinetics',
  'microbiology_plate',
  'pathology_ihc',
  'electron_microscopy',
  'physiology_behavior',
  'preclinical_3d',
  'biophysics_flim_smlm',
]);
export type Modality = z.infer<typeof ModalitySchema>;

export const CodeParityBadgeSchema = z.enum([
  'EXACT',
  'APPROXIMATE',
  'EXTERNAL_MODEL_REQUIRED',
]);
export type CodeParityBadge = z.infer<typeof CodeParityBadgeSchema>;

export const ActorTypeSchema = z.enum(['human_gui', 'mcp_ai_agent', 'cli_sync', 'hpc_batch']);
export type ActorType = z.infer<typeof ActorTypeSchema>;

export const DeterminismConfigSchema = z.object({
  prng: z.enum(['chacha8', 'pcg32']).default('chacha8'),
  seed: z.number().int().nonnegative().default(42),
  floatPolicy: z
    .enum(['ieee754-f64-accumulators', 'exact-u64-i128-and-neumaier-f64'])
    .default('exact-u64-i128-and-neumaier-f64'),
  rawInputHashRequired: z.boolean().default(true),
});
export type DeterminismConfig = z.infer<typeof DeterminismConfigSchema>;

export const InputContractSchema = z.object({
  modality: ModalitySchema,
  requiredChannels: z.array(z.string().min(1)).default([]),
  expectedBitDepth: z.array(z.union([z.literal(8), z.literal(12), z.literal(14), z.literal(16), z.literal(32)])).default([16]),
  rejectSaturatedFractionAbove: z.number().min(0).max(1).default(0.005),
});
export type InputContract = z.infer<typeof InputContractSchema>;

/**
 * Forbidden destructive pixel-retouching operations are structurally excluded
 * from `BioImageCommandOpSchema` and rejected by `isForbiddenRetouchOp`.
 */
export const FORBIDDEN_RETOUCH_OPS = [
  'retouch.clone_stamp',
  'retouch.healing_brush',
  'retouch.spot_healing',
  'retouch.patch',
  'retouch.content_aware_fill',
  'retouch.local_dodge_burn',
  'retouch.eraser',
  'retouch.genai_inpaint',
] as const;

export const BioImageCommandOpSchema = z.enum([
  // io.*
  'io.open',
  'io.setCalibration',
  'io.assignMetadata',
  // preprocess.*
  'preprocess.flatfield',
  'preprocess.subtractBackground',
  'preprocess.gaussian',
  'preprocess.median',
  'preprocess.deconvolveRL',
  'preprocess.frangiVesselness',
  'preprocess.registerPhaseCrossCorr',
  'preprocess.spectralUnmixNnls',
  // blot.* & gel.*
  'blot.detectLanes',
  'blot.editLanes',
  'blot.detectBands',
  'blot.quantifyBands',
  'blot.quantifyDotGrid',
  'gel.calibrateLadder',
  'gel.matchExpectedBands',
  // segment.*
  'segment.threshold',
  'segment.watershed',
  'segment.objects3d',
  'segment.pixelClassifier',
  'segment.instansegOnnx',
  'segment.cellposeOnnx',
  'segment.stardistOnnx',
  'segment.microSamOnnx',
  'segment.expandCytoplasmRing',
  // roi.*
  'roi.create',
  'roi.update',
  'roi.delete',
  'roi.importGeoJson',
  'roi.importImageJRoi',
  'roi.booleanOp',
  // quant.*
  'quant.colocalization',
  'quant.nuclearCytoplasmic',
  'quant.puncta',
  'quant.colony',
  'quant.spheroid',
  'quant.woundHealing',
  'quant.singleCellTable',
  'quant.spatialRipley',
  'quant.lineProfile',
  'quant.kymograph',
  // V2 molbio.*
  'molbio.emsa',
  'molbio.dige2dPage',
  'molbio.cytokineArray',
  'molbio.tlcPlate',
  // V2 cellbio.*
  'cellbio.fishDots',
  'cellbio.cometAssay',
  'cellbio.frap',
  // V2 microbio.*
  'microbio.kirbyBauer',
  'microbio.viralPlaque',
  'microbio.colonyScreen',
  'microbio.elispot',
  'microbio.hemocytometer',
  'microbio.transwell',
  'microbio.organoidViability',
  // V2 pathology.* (RUO)
  'pathology.ihcScore',
  'pathology.brightfieldStain',
  'pathology.stereologyCavalieri',
  'pathology.stereologyFractionator',
  // V2 em.*
  'em.mitochondria',
  'em.myelinGRatio',
  'em.vesiclesNanoparticles',
  'em.fftDSpacing',
  // V2 physio.*
  'physio.beatKinetics',
  'physio.arenaBehavior',
  'physio.casaMotility',
  'physio.dendriticSpines',
  'physio.miniscopeCnmf',
  'physio.plantMorphology',
  'physio.microfluidicDroplets',
  'physio.contactAngle',
  // V2 preclinical.* (RUO)
  'preclinical.ivisFlux',
  'preclinical.microCtBone',
  'preclinical.tumorVolume3d',
  // V2 biophysics.*
  'biophysics.flimPhasor',
  'biophysics.flimDecay',
  'biophysics.smlmDbscan',
  'biophysics.smlmFrc',
  // audit.*
  'audit.checkSaturation',
  'audit.reviewer2',
  'audit.scanManuscript',
  'audit.verifyProvenance',
  // overlay.* (HITL staging)
  'overlay.propose',
  'overlay.accept',
  'overlay.reject',
  // handoff.*
  'handoff.sigcurve',
  'handoff.flowcyto',
  'handoff.importPstash',
]);
export type BioImageCommandOp = z.infer<typeof BioImageCommandOpSchema>;

export const RecipeStepSchema = z
  .object({
    stepId: z.string().min(1),
    op: BioImageCommandOpSchema,
    inputs: z.array(z.string().min(1)).optional(),
    params: z.record(z.string(), z.unknown()).default({}),
    parityBadge: CodeParityBadgeSchema.optional(),
    comment: z.string().optional(),
  })
  .strict();
export type RecipeStep = z.infer<typeof RecipeStepSchema>;

export const RecipeExportTargetsSchema = z
  .object({
    sigcurve: z
      .object({
        studyTitle: z.string().min(1),
        yTitle: z.string().min(1),
        yUnits: z.string().optional(),
      })
      .optional(),
    flowcyto: z
      .object({
        fcsVersion: z.enum(['3.1', '3.2']).default('3.1'),
        enableSpatialBackSync: z.boolean().default(true),
      })
      .optional(),
  })
  .optional();

export const RecipeV1Schema = z.object({
  $schema: z.string().url().optional(),
  schemaVersion: z.literal('bioimg-recipe-v1'),
  recipeId: z.string().min(1),
  name: z.string().min(1),
  description: z.string().optional(),
  createdAt: z.string().datetime({ offset: true }),
  engineVersion: z.string().min(1),
  determinism: DeterminismConfigSchema.default({
    prng: 'chacha8',
    seed: 42,
    floatPolicy: 'exact-u64-i128-and-neumaier-f64',
    rawInputHashRequired: true,
  }),
  inputContract: InputContractSchema.optional(),
  steps: z.array(RecipeStepSchema),
  exportTargets: RecipeExportTargetsSchema,
});
export type RecipeV1 = z.infer<typeof RecipeV1Schema>;

export const UndoHistoryEntrySchema = z.object({
  cmdId: z.string().min(1),
  parentStateHash: z.string().min(1),
  command: RecipeStepSchema,
  inversePatch: z.record(z.string(), z.unknown()).optional(),
  resultCacheKey: z.string().optional(),
  actor: ActorTypeSchema,
  timestamp: z.string().datetime({ offset: true }),
});
export type UndoHistoryEntry = z.infer<typeof UndoHistoryEntrySchema>;

const FORBIDDEN_RETOUCH_TOKENS = [
  'clone_stamp',
  'healing_brush',
  'spot_healing',
  'content_aware',
  'local_dodge_burn',
  'dodge_burn',
  'eraser',
  'genai_inpaint',
  'inpaint',
] as const;

const FORBIDDEN_PATCH_WORD_RE = /(?:^|[._-])patch(?:$|[._-])/;

export function isForbiddenRetouchOp(op: string): boolean {
  const lower = op.trim().toLowerCase();
  if ((FORBIDDEN_RETOUCH_OPS as readonly string[]).includes(lower)) {
    return true;
  }
  if (lower.startsWith('retouch.') || lower.startsWith('display.')) {
    return true;
  }
  const stripped = lower.includes('.') ? lower.slice(lower.indexOf('.') + 1) : lower;
  if (FORBIDDEN_PATCH_WORD_RE.test(lower) || FORBIDDEN_PATCH_WORD_RE.test(stripped)) {
    return true;
  }
  for (const token of FORBIDDEN_RETOUCH_TOKENS) {
    if (lower.includes(token) || stripped === token) {
      return true;
    }
  }
  return false;
}
