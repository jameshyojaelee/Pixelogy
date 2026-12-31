/**
 * MCP tools for Whole-Slide Pathology AI, Tumor-Margin Signed Distance Bands,
 * 1-Click Morphology Search & Tissue Patch Embeddings / Slide Attention-MIL,
 * Cell Phenotyping with Spatial-Gap / Slide Holdout Validation,
 * Multi-Stain Serial-Section Registration, and Edge-Aware Smart Tissue Wand.
 */

import {
  clusterPatchEmbeddingsWasm,
  computeEmbeddingPcaRgbWasm,
  computeTumorMarginBandsWasm,
  extractCellFeaturesWasm,
  extractPatchEmbeddingsWasm,
  findSimilarTissueWasm,
  predictAttentionMilWasm,
  rasterizePolygonMaskWasm,
  registerSerialSlidesWasm,
  runSmartTissueWandWasm,
  trainAttentionMilWasm,
  trainValidateCellPhenotyperWasm,
  transferPolygonsWasm,
  type LabeledCellPoint,
  type SlideEmbeddingBag,
  type TransferredPolygon,
} from '@pixelogy/data';
import {
  assertWsiNotHeavilyDownsampled,
  computeAssetMetrologyQc,
  type LoadedImageAsset,
} from './engine.js';
import { evaluatePixelEgress, PRIVACY_PIXEL_REDACTED } from './privacy.js';
import type { RegisteredTool, ToolHandlerRuntime } from './tools.js';
import type { JsonSchemaObject } from './types.js';

const SCHEMA_2020_12 = 'https://json-schema.org/draft/2020-12/schema';
const PATHOLOGY_AI_RUO_NOTICE = 'Research Use Only — Not for Clinical Diagnosis (RUO)' as const;

function checkV2PixelEgressBlock(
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
        reason: decision.reason,
      },
    };
  }
  return null;
}

const READ_ONLY_LOCAL_ANNOTATIONS = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
} as const;

function objSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return {
    $schema: SCHEMA_2020_12,
    type: 'object',
    properties,
    ...(required.length ? { required } : {}),
    additionalProperties: false,
  };
}

function v2PathologyOutputSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return objSchema(
    {
      privacyTier: { type: 'string' },
      pixelDataEmitted: { type: 'boolean' },
      metrologyQc: { type: 'object' },
      redacted: { type: 'boolean' },
      code: { type: 'string' },
      reason: { type: 'string' },
      ...properties,
    },
    required,
  );
}

function v2PathologyInputSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return objSchema(
    {
      ...properties,
      allowDownsampledWsi: {
        type: 'boolean',
        description:
          'Explicit opt-in required to run quantitative analyses on >2x downsampled WSI pyramid overviews.',
      },
      includePreviewPng: {
        type: 'boolean',
        description:
          'Optional pixel preview flag (HARD-BLOCKED under metrics_only_redaction & non-loopback airgapped_local_only).',
      },
      includeRawPixels: {
        type: 'boolean',
        description:
          'Optional raw pixel output flag (HARD-BLOCKED under metrics_only_redaction & non-loopback airgapped_local_only).',
      },
    },
    required,
  );
}

function extractAssetPlanesF64(asset: LoadedImageAsset): {
  planes: Float64Array[];
  width: number;
  height: number;
  isBrightfield: boolean;
} {
  const { width, height } = asset;
  const n = width * height;
  const planes: Float64Array[] = [];
  for (const src of asset.planes) {
    const arr = new Float64Array(n);
    const len = Math.min(n, src.length);
    for (let i = 0; i < len; i++) {
      arr[i] = Number(src[i] ?? 0);
    }
    planes.push(arr);
  }
  const isBrightfield =
    planes.length === 3 &&
    ['aperio_svs', 'hamamatsu_ndpi', 'mirax_mrxs', 'png', 'jpeg', 'tiff'].includes(
      String(asset.format ?? '').toLowerCase(),
    );
  return { planes, width, height, isBrightfield };
}

export function createPathologyAiMcpTools(): RegisteredTool[] {
  return [
    {
      descriptor: {
        name: 'pixelogy_tumor_margin_bands',
        title: 'Tumor-Margin Signed Distance Bands (RUO)',
        description:
          'Compute signed interior/exterior distance band areas and cell densities (cells/mm^2 when calibrated; null physical units when uncalibrated) around a polygon ROI boundary.',
        inputSchema: v2PathologyInputSchema(
          {
            assetId: { type: 'string', description: 'Loaded asset ID.' },
            polygonPx: {
              type: 'array',
              description: 'Closed polygon vertices [[x_px, y_px], ...] defining the tumor/compartment border.',
              items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
              minItems: 3,
            },
            bandEdges: {
              type: 'array',
              description: 'Strictly increasing band edges (um when calibrated, px otherwise), e.g. [-100, -50, 0, 50, 150, 300].',
              items: { type: 'number' },
              minItems: 2,
            },
            cells: {
              type: 'array',
              description: 'Labeled cell points [{ x_px, y_px, phenotype }].',
              items: {
                type: 'object',
                properties: {
                  x_px: { type: 'number' },
                  y_px: { type: 'number' },
                  phenotype: { type: 'string' },
                },
                required: ['x_px', 'y_px', 'phenotype'],
                additionalProperties: false,
              },
            },
          },
          ['assetId', 'polygonPx', 'bandEdges', 'cells'],
        ),
        outputSchema: v2PathologyOutputSchema({
          report: { type: 'object' },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const asset = runtime.state.getAsset(String(args.assetId));
        assertWsiNotHeavilyDownsampled(
          asset,
          'pixelogy_tumor_margin_bands',
          args.allowDownsampledWsi === true,
        );
        const polygon = args.polygonPx as Array<[number, number]>;
        const bandEdges = args.bandEdges as number[];
        const cells = args.cells as LabeledCellPoint[];
        const mask = await rasterizePolygonMaskWasm(polygon, asset.width, asset.height);
        const umPerPx =
          typeof asset.pixelSizeUm === 'number' && asset.pixelSizeUm > 0
            ? asset.pixelSizeUm
            : null;
        const report = await computeTumorMarginBandsWasm(
          mask,
          asset.width,
          asset.height,
          umPerPx,
          bandEdges,
          cells,
        );
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            report,
            ruoNotice: report.ruo_notice || PATHOLOGY_AI_RUO_NOTICE,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pixelogy_find_similar_tissue',
        title: 'Find Similar Tissue & Embedding Explorer (RUO)',
        description:
          'Extract multi-scale tissue patch embeddings across brightfield (H&E/IHC) or multiplex IF slides, run 1-click cosine-similarity morphology search from clicked example points, and compute PCA variance & k-means cluster summaries.',
        inputSchema: v2PathologyInputSchema(
          {
            assetId: { type: 'string', description: 'Loaded asset ID.' },
            positivePointsPx: {
              type: 'array',
              description: 'Positive example tissue coordinates [[x_px, y_px], ...].',
              items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
              minItems: 1,
            },
            negativePointsPx: {
              type: 'array',
              description: 'Optional negative example coordinates [[x_px, y_px], ...].',
              items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
            },
            patchSize: { type: 'integer', minimum: 4, maximum: 256 },
            topK: { type: 'integer', minimum: 1, maximum: 200 },
            clusters: { type: 'integer', minimum: 2, maximum: 16 },
          },
          ['assetId', 'positivePointsPx'],
        ),
        outputSchema: v2PathologyOutputSchema({
          gridSummary: { type: 'object' },
          similarity: { type: 'object' },
          pcaExplainedVarianceRatio: { type: 'array' },
          clusters: { type: ['object', 'null'] },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const asset = runtime.state.getAsset(String(args.assetId));
        assertWsiNotHeavilyDownsampled(
          asset,
          'pixelogy_find_similar_tissue',
          args.allowDownsampledWsi === true,
        );
        const { planes, width, height, isBrightfield } = extractAssetPlanesF64(asset);
        const patchSize = typeof args.patchSize === 'number' ? args.patchSize : 16;
        const grid = await extractPatchEmbeddingsWasm(planes, width, height, patchSize, isBrightfield);
        const similarity = await findSimilarTissueWasm(
          grid,
          args.positivePointsPx as Array<[number, number]>,
          (args.negativePointsPx as Array<[number, number]> | undefined) ?? [],
          typeof args.topK === 'number' ? args.topK : 20,
        );
        const pca = await computeEmbeddingPcaRgbWasm(grid, 42);
        const k = typeof args.clusters === 'number' ? args.clusters : 3;
        const clusterSummary =
          grid.tissue_patch_count >= k ? await clusterPatchEmbeddingsWasm(grid, k, 42) : null;

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            gridSummary: {
              gridCols: grid.grid_cols,
              gridRows: grid.grid_rows,
              patchSize: grid.patch_size,
              embeddingDim: grid.embedding_dim,
              tissuePatchCount: grid.tissue_patch_count,
              modality: grid.modality,
            },
            similarity: {
              queryPatchIndices: similarity.query_patch_indices,
              meanTissueSimilarity: similarity.mean_tissue_similarity,
              highSimilarityFraction: similarity.high_similarity_fraction,
              topMatches: similarity.top_matches,
            },
            pcaExplainedVarianceRatio: pca.explained_variance_ratio,
            clusters: clusterSummary
              ? {
                  k: clusterSummary.k,
                  meanIntraCosine: clusterSummary.mean_intra_cosine,
                  summaries: clusterSummary.summaries,
                }
              : null,
            ruoNotice: 'Research Use Only (Not for Clinical Diagnosis)',
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pixelogy_slide_embeddings_mil',
        title: 'Slide-Level Attention-MIL Classifier (RUO)',
        description:
          'Train a pure-Rust gated Attention-MIL classifier from slide-level labels and patch embedding bags with automatic slide-level cross-validation and top-attention patch attribution.',
        inputSchema: v2PathologyInputSchema(
          {
            bags: {
              type: 'array',
              minItems: 2,
              items: {
                type: 'object',
                properties: {
                  slide_id: { type: 'string' },
                  label: { type: 'integer', minimum: 0 },
                  patch_embeddings: {
                    type: 'array',
                    items: { type: 'array', items: { type: 'number' } },
                    minItems: 1,
                  },
                },
                required: ['slide_id', 'label', 'patch_embeddings'],
                additionalProperties: false,
              },
            },
            epochs: { type: 'integer', minimum: 5, maximum: 400 },
            hiddenDim: { type: 'integer', minimum: 4, maximum: 128 },
            predictBag: {
              type: 'object',
              properties: {
                slide_id: { type: 'string' },
                label: { type: 'integer', minimum: 0 },
                patch_embeddings: {
                  type: 'array',
                  items: { type: 'array', items: { type: 'number' } },
                  minItems: 1,
                },
              },
              required: ['slide_id', 'patch_embeddings'],
              additionalProperties: false,
            },
          },
          ['bags'],
        ),
        outputSchema: v2PathologyOutputSchema({
          training: { type: 'object' },
          prediction: { type: ['object', 'null'] },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const bags = args.bags as SlideEmbeddingBag[];
        const report = await trainAttentionMilWasm(bags, {
          ...(typeof args.epochs === 'number' ? { epochs: args.epochs } : {}),
          ...(typeof args.hiddenDim === 'number' ? { hidden_dim: args.hiddenDim } : {}),
        });
        let prediction = null;
        if (args.predictBag && typeof args.predictBag === 'object') {
          const rawBag = args.predictBag as {
            slide_id: string;
            label?: number;
            patch_embeddings: number[][];
          };
          prediction = await predictAttentionMilWasm(
            report.model,
            { slide_id: rawBag.slide_id, label: rawBag.label ?? 0, patch_embeddings: rawBag.patch_embeddings },
            10,
          );
        }
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            training: {
              numSlides: report.num_slides,
              numClasses: report.num_classes,
              trainAccuracy: report.train_accuracy,
              cvAccuracy: report.cv_accuracy,
              cvBalancedAccuracy: report.cv_balanced_accuracy,
              cvConfusionMatrix: report.cv_confusion_matrix,
              finalLoss: report.final_loss,
            },
            prediction,
            ruoNotice: report.ruo_notice,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pixelogy_phenotype_cells',
        title: 'Cell Phenotyper with Spatial-Gap & Slide Holdout (RUO)',
        description:
          'Extract per-cell core and microenvironment ring features from a loaded brightfield or multiplex IF image, train a deterministic cell phenotyper, validate via spatial-gap or leave-slide-out holdout, and classify all cells.',
        inputSchema: v2PathologyInputSchema(
          {
            assetId: { type: 'string', description: 'Loaded asset ID.' },
            cells: {
              type: 'array',
              minItems: 4,
              items: {
                type: 'object',
                properties: {
                  cell_id: { type: 'integer', minimum: 1 },
                  x_px: { type: 'number' },
                  y_px: { type: 'number' },
                  label: { type: ['string', 'null'] },
                },
                required: ['cell_id', 'x_px', 'y_px'],
                additionalProperties: false,
              },
            },
            holdoutMode: { type: 'string', enum: ['spatial_block_gap', 'leave_slide_out'] },
            gapPx: { type: 'number', minimum: 0 },
            valFraction: { type: 'number', minimum: 0.05, maximum: 0.5 },
          },
          ['assetId', 'cells'],
        ),
        outputSchema: v2PathologyOutputSchema({
          validation: { type: 'object' },
          classCounts: { type: 'object' },
          predictionsPreview: { type: 'array' },
          totalPredictions: { type: 'integer' },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const asset = runtime.state.getAsset(String(args.assetId));
        assertWsiNotHeavilyDownsampled(
          asset,
          'pixelogy_phenotype_cells',
          args.allowDownsampledWsi === true,
        );
        const { planes, width, height } = extractAssetPlanesF64(asset);
        const cells = args.cells as Array<{
          cell_id: number;
          x_px: number;
          y_px: number;
          label?: string | null;
        }>;
        const samples = await extractCellFeaturesWasm(planes, width, height, cells, asset.assetId);
        const holdoutMode = args.holdoutMode === 'leave_slide_out' ? 'leave_slide_out' : 'spatial_block_gap';
        const report = await trainValidateCellPhenotyperWasm(samples, {
          holdout:
            holdoutMode === 'leave_slide_out'
              ? { mode: 'leave_slide_out' }
              : {
                  mode: 'spatial_block_gap',
                  val_fraction: typeof args.valFraction === 'number' ? args.valFraction : 0.2,
                  gap_px: typeof args.gapPx === 'number' ? args.gapPx : 32,
                },
        });
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            validation: report.validation,
            classCounts: report.class_counts,
            predictionsPreview: report.predictions.slice(0, 100),
            totalPredictions: report.predictions.length,
            ruoNotice: report.ruo_notice,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pixelogy_register_serial_slides',
        title: 'Multi-Stain Serial-Section Slide Registration',
        description:
          'Align a moving slide onto a fixed reference slide across brightfield H&E, IHC, and multiplex IF using stain-invariant Sobel FFT rigid registration + regularized local non-rigid warp, and optionally transfer polygon ROIs.',
        inputSchema: v2PathologyInputSchema(
          {
            fixedAssetId: { type: 'string', description: 'Reference slide asset ID.' },
            movingAssetId: { type: 'string', description: 'Moving serial slide asset ID.' },
            maxRotationDeg: { type: 'number', minimum: 0, maximum: 180 },
            enableNonrigid: { type: 'boolean' },
            polygonsToTransfer: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  name: { type: 'string' },
                  vertices: {
                    type: 'array',
                    items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
                    minItems: 3,
                  },
                },
                required: ['name', 'vertices'],
                additionalProperties: false,
              },
            },
          },
          ['fixedAssetId', 'movingAssetId'],
        ),
        outputSchema: v2PathologyOutputSchema({
          transform: { type: 'object' },
          transferredPolygons: { type: 'array' },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const allowDownsampledWsi = args.allowDownsampledWsi === true;
        const fixed = runtime.state.getAsset(String(args.fixedAssetId));
        const moving = runtime.state.getAsset(String(args.movingAssetId));
        assertWsiNotHeavilyDownsampled(
          fixed,
          'pixelogy_register_serial_slides (fixed slide)',
          allowDownsampledWsi,
        );
        assertWsiNotHeavilyDownsampled(
          moving,
          'pixelogy_register_serial_slides (moving slide)',
          allowDownsampledWsi,
        );
        const fp = extractAssetPlanesF64(fixed);
        const mp = extractAssetPlanesF64(moving);
        const transform = await registerSerialSlidesWasm(
          fp.planes,
          fp.width,
          fp.height,
          mp.planes,
          mp.width,
          mp.height,
          {
            ...(typeof args.maxRotationDeg === 'number' ? { max_rotation_deg: args.maxRotationDeg } : {}),
            ...(typeof args.enableNonrigid === 'boolean' ? { enable_nonrigid: args.enableNonrigid } : {}),
          },
        );
        const transferredPolygons = Array.isArray(args.polygonsToTransfer)
          ? await transferPolygonsWasm(
              transform,
              args.polygonsToTransfer as TransferredPolygon[],
              true,
            )
          : [];
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            transform: {
              rotationDeg: transform.rotation_deg,
              txPx: transform.tx_px,
              tyPx: transform.ty_px,
              nccBefore: transform.ncc_before,
              nccAfterRigid: transform.ncc_after_rigid,
              nccAfterNonrigid: transform.ncc_after_nonrigid,
              minJacobianDet: transform.min_jacobian_det,
              meanResidualShiftPx: transform.mean_residual_shift_px,
            },
            transferredPolygons,
            ruoNotice: PATHOLOGY_AI_RUO_NOTICE,
            metrologyQc: computeAssetMetrologyQc(fixed),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pixelogy_smart_tissue_wand',
        title: 'Edge-Aware Smart Tissue Wand',
        description:
          'Grow an edge-snapping, hole-filled tissue ROI polygon from 1+ seed coordinates across brightfield or fluorescence channels.',
        inputSchema: v2PathologyInputSchema(
          {
            assetId: { type: 'string', description: 'Loaded asset ID.' },
            seedsPx: {
              type: 'array',
              minItems: 1,
              items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
            },
            tolerance: { type: 'number', minimum: 0.4, maximum: 12 },
            edgeWeight: { type: 'number', minimum: 0, maximum: 5 },
            fillHoles: { type: 'boolean' },
          },
          ['assetId', 'seedsPx'],
        ),
        outputSchema: v2PathologyOutputSchema({
          areaPx: { type: 'integer' },
          bbox: { type: 'object' },
          polygon: { type: 'array' },
          ruoNotice: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const blocked = checkV2PixelEgressBlock(args, runtime);
        if (blocked) return blocked;
        const asset = runtime.state.getAsset(String(args.assetId));
        assertWsiNotHeavilyDownsampled(
          asset,
          'pixelogy_smart_tissue_wand',
          args.allowDownsampledWsi === true,
        );
        const { planes, width, height } = extractAssetPlanesF64(asset);
        const result = await runSmartTissueWandWasm(
          planes,
          width,
          height,
          args.seedsPx as Array<[number, number]>,
          {
            ...(typeof args.tolerance === 'number' ? { tolerance: args.tolerance } : {}),
            ...(typeof args.edgeWeight === 'number' ? { edge_weight: args.edgeWeight } : {}),
            ...(typeof args.fillHoles === 'boolean' ? { fill_holes: args.fillHoles } : {}),
          },
        );
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            areaPx: result.area_px,
            bbox: { x: result.bbox_x, y: result.bbox_y, w: result.bbox_w, h: result.bbox_h },
            polygon: result.polygon,
            ruoNotice: PATHOLOGY_AI_RUO_NOTICE,
          },
        };
      },
    },
  ];
}
