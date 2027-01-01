/**
 * Opt-in ONNX Model Zoo catalog, architecture templates, dataset-aware recommendations,
 * license-metadata lint, and constant-time SHA-256 byte integrity verification for Pixelogy.
 *
 * ZERO model weights are bundled in the Pixelogy repository or desktop installers
 * (keeping desktop bundles < 35 MB). First-party MIT models and verified permissive
 * upstream checkpoints are downloaded on demand with pinned SHA-256 verification, or
 * supplied locally by the user (BYO-ONNX). This firewall performs a strict
 * license-metadata lint and constant-time SHA-256 byte integrity check; verifying true
 * upstream training provenance remains the user's responsibility.
 *
 * Tier A templates execute natively via built-in pure-Rust `tract-onnx` on CPU (Desktop/HPC)
 * and via browser `onnxruntime-web` + WASM decoders. Tier B templates target browser
 * `onnxruntime-web` (WebGPU/WASM) and opt-in dynamic ONNX Runtime GPU backends.
 */

import { sha256Hex } from '../utils/hash.js';

export type ModelTask =
  | 'nuclei_segmentation_fluo'
  | 'nuclei_segmentation_he'
  | 'nuclei_segmentation_3d'
  | 'cells_segmentation_2d_dual'
  | 'multiplex_if_cell_segmentation'
  | 'spot_detection_2d'
  | 'spot_detection_3d'
  | 'image_denoising_restoration'
  | 'cell_boundary_watershed_2d'
  | 'cell_segmentation_3d'
  | 'cell_segmentation_interactive'
  | 'cell_tracking_transformer'
  | 'instance_embedding'
  | 'scratch_wound_2d'
  | 'virtual_stain_2d'
  | 'gel_bands_2d';

export type ModelTier = 'tier_a_tract' | 'tier_b_gpu_ort';

export type ModelRuntime = 'tract_onnx_cpu' | 'webgpu_ort' | 'ort_dynamic_gpu';

export type ModelDecoderTask =
  | 'stardist_2d'
  | 'instanseg_2d'
  | 'spotiflow_2d'
  | 'image_to_image_2d'
  | 'boundary_watershed_2d'
  | 'microsam_mask'
  | 'volume_3d_ort'
  | 'trackastra_ort'
  | 'nuclei_25d_ortho_stitch'
  | 'nuclei_3d_boundary_offset'
  | 'spotiflow_3d'
  | 'image_to_image_3d'
  | 'sam2_interactive_prompt'
  | 'gel_bands_2d'
  | 'scratch_wound_2d'
  | 'virtual_stain_2d'
  | 'trackastra_link';

export type ModelProvenanceTier =
  | 'pixelogy_mit_first_party'
  | 'permissive_verified_upstream'
  | 'community_bioimageio';

export type ModelRecommendedModality =
  | 'fluorescence_2d'
  | 'fluorescence_3d'
  | 'brightfield_he'
  | 'brightfield_ihc'
  | 'phase_contrast'
  | 'blot_gel'
  | 'smfish'
  | 'em'
  | 'general';

export const MODEL_ZOO_CATEGORIES = [
  'all',
  'nuclei',
  'cells',
  'interactive_sam',
  'denoise_virtual',
  'spots_tracking',
  'blots_assays',
] as const;

export type ModelZooCategory = (typeof MODEL_ZOO_CATEGORIES)[number];

export interface OnnxModelEntry {
  readonly id: string;
  readonly name: string;
  readonly version: string;
  readonly license: string;
  readonly spdxId: string;
  readonly commercialSafe: boolean;
  /** Pinned 64-char lowercase hex SHA-256 digest, or `null` on templates awaiting pinned/user weights. */
  readonly expectedSha256: string | null;
  /** True on architecture templates where local or downloaded `.onnx` weights + SHA-256 are required at install/run time. */
  readonly requiresUserWeights?: boolean;
  readonly sizeMb: number;
  readonly tier?: ModelTier;
  readonly runtime?: ModelRuntime;
  readonly decoderTask?: ModelDecoderTask;
  readonly exportRecipe?: string;
  readonly tasks: readonly ModelTask[];
  readonly trainingDatasets: readonly string[];
  readonly citation: string;
  readonly sourceUrl: string;
  readonly notes?: string;
  readonly downloadUrl?: string;
  readonly manifestUrl?: string;
  readonly decoderUrl?: string;
  readonly decoderSha256?: string;
  readonly fp16DownloadUrl?: string;
  readonly fp16Sha256?: string;
  readonly previewBeforeUrl?: string;
  readonly previewAfterUrl?: string;
  readonly provenanceTier?: ModelProvenanceTier;
  readonly estimatedRamMb?: number;
  readonly supports2d?: boolean;
  readonly supports3d?: boolean;
  readonly recommendedModalities?: readonly ModelRecommendedModality[];
  readonly zooCategory?: Exclude<ModelZooCategory, 'all'>;
}

export interface DatasetRecommendationMeta {
  readonly is3d: boolean;
  readonly isRgb: boolean;
  readonly isBrightfield: boolean;
  readonly mode?: string;
  readonly channelCount?: number;
}

export interface ValidateModelLicenseOptions {
  /**
   * When true (default for BYO-ONNX templates with `requiresUserWeights: true`), permits
   * `expectedSha256: null`. Set to `false` to enforce a concrete 64-char SHA-256 digest.
   */
  readonly allowTemplateDigest?: boolean;
}

export interface ModelLicenseValidation {
  readonly valid: boolean;
  readonly reasons: readonly string[];
}

export interface ModelSha256Verification {
  readonly valid: boolean;
  readonly actualSha256: string;
  readonly expectedSha256: string;
}

export const ALLOWED_MODEL_SPDX_IDS: ReadonlySet<string> = new Set([
  'MIT',
  'BSD-3-Clause',
  'BSD-2-Clause',
  'Apache-2.0',
  'ISC',
  'CC0-1.0',
  '0BSD',
]);

/**
 * Legacy synthetic placeholder digests that were previously used in draft templates.
 * Explicitly rejected everywhere so placeholder digests can never pass validation or execution.
 */
export const SYNTHETIC_PLACEHOLDER_MODEL_SHA256S: readonly string[] = [
  '4b9c3e2f7a1d8056c2e4198b0f7d3a5e6c9120ab4f8e7d6c5b4a3928171605f4',
  '8d1f6a3c9e2b4075f1a82d6c3e9b5047a2f1e8d7c6b5a4938271605f4e3d2c1b',
  'c7e2a94b6f1d3850e4c9b2a7d6f50183b4e9c8d7a6f5e4d3c2b1a0987654321f',
] as const;

export const MAX_MODEL_ID_LEN = 128;

const SAFE_MODEL_ID_RE = /^[A-Za-z0-9._-]+$/;

/** Immutable Hugging Face commit SHA hosting the 16 verified v1 model packs. */
export const PIXELOGY_HF_COMMIT_SHA = '9a3455f9e03124e1d53ecef528d6839fa35ae121';

const PIXELOGY_HF_V1_BASE = `https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/${PIXELOGY_HF_COMMIT_SHA}/v1`;

function buildHostedModelUrls(
  id: string,
  options?: {
    readonly modelFile?: string;
    readonly decoderFile?: string;
    readonly decoderSha256?: string;
    readonly fp16Sha256?: string;
    readonly includePreviews?: boolean;
  },
): {
  readonly downloadUrl: string;
  readonly manifestUrl: string;
  readonly decoderUrl?: string;
  readonly decoderSha256?: string;
  readonly fp16DownloadUrl?: string;
  readonly fp16Sha256?: string;
  readonly previewBeforeUrl?: string;
  readonly previewAfterUrl?: string;
} {
  const modelFile = options?.modelFile ?? 'model.onnx';
  const includePreviews = options?.includePreviews ?? true;
  return {
    downloadUrl: `${PIXELOGY_HF_V1_BASE}/${id}/${modelFile}`,
    manifestUrl: `${PIXELOGY_HF_V1_BASE}/${id}/manifest.json`,
    ...(options?.decoderFile
      ? {
          decoderUrl: `${PIXELOGY_HF_V1_BASE}/${id}/${options.decoderFile}`,
          ...(options.decoderSha256 ? { decoderSha256: options.decoderSha256 } : {}),
        }
      : {}),
    ...(options?.fp16Sha256
      ? {
          fp16DownloadUrl: `${PIXELOGY_HF_V1_BASE}/${id}/model_fp16.onnx`,
          fp16Sha256: options.fp16Sha256,
        }
      : {}),
    ...(includePreviews
      ? {
          previewBeforeUrl: `${PIXELOGY_HF_V1_BASE}/${id}/preview_before.png`,
          previewAfterUrl: `${PIXELOGY_HF_V1_BASE}/${id}/preview_after.png`,
        }
      : {}),
  };
}

/**
 * Validate a model ID matching Rust `pixelogy_engine::onnx::is_safe_model_id`:
 * 1..=128 ASCII `[A-Za-z0-9._-]`, blocking `..`, `/`, `\`, and leading `.`.
 */
export function isSafeModelId(id: string): boolean {
  if (!id || id.length > MAX_MODEL_ID_LEN) return false;
  if (id === '.' || id === '..' || id.startsWith('.') || id.includes('..')) return false;
  return SAFE_MODEL_ID_RE.test(id);
}

/**
 * Normalize audit text before regex matching so Unicode fullwidth characters,
 * zero-width/bidi characters, and non-ASCII dashes cannot bypass the metadata lint.
 */
export function normalizeAuditText(raw: string): string {
  return raw
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]/g, '')
    .replace(/[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]/g, '-');
}

/**
 * Tokens that immediately disqualify a model entry in the license-metadata lint due to
 * copyleft licensing or non-commercial / academic-only training dataset provenance.
 * Uses non-alphanumeric boundaries (`(?<![a-z0-9])`) so underscore/digit suffixes cannot
 * bypass the check.
 */
const FORBIDDEN_LICENSE_OR_DATASET_PATTERNS: readonly { label: string; regex: RegExp }[] = [
  {
    label: 'GPL/LGPL/AGPL copyleft license',
    regex: /(?<![a-z0-9])(?:a?gpl|lgpl)(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'GNU General Public License',
    regex: /(?<![a-z0-9])gnu[\s_-]+(?:(?:lesser|affero)[\s_-]+)?general[\s_-]+public(?![a-z0-9])/i,
  },
  {
    label: 'Non-Commercial NoDerivatives (CC-BY-NC-ND) license',
    regex: /(?<![a-z0-9])cc[\s_-]+by[\s_-]+nc[\s_-]+nd(?:$|[^a-z])/i,
  },
  {
    label: 'Non-Commercial (CC-BY-NC / BY-NC) license',
    regex: /(?<![a-z0-9])(?:cc[\s_-]+)?by[\s_-]+nc(?:$|[^a-z])/i,
  },
  {
    label: 'ShareAlike (CC-BY-SA / BY-SA) copyleft license',
    regex: /(?<![a-z0-9])(?:cc[\s_-]+)?by[\s_-]+sa(?:$|[^a-z])/i,
  },
  {
    label: 'ShareAlike copyleft restriction',
    regex: /(?<![a-z0-9])share[\s_-]*alike(?![a-z0-9])/i,
  },
  {
    label: 'Copyleft license restriction',
    regex: /(?<![a-z0-9])copyleft(?![a-z0-9])/i,
  },
  {
    label: 'All Rights Reserved proprietary restriction',
    regex: /(?<![a-z0-9])all[\s_-]+rights[\s_-]+reserved(?![a-z0-9])/i,
  },
  {
    label: 'Commons Clause non-permissive restriction',
    regex: /(?<![a-z0-9])commons[\s_-]*clause(?![a-z0-9])/i,
  },
  {
    label: 'Non-commercial restriction',
    regex: /(?<![a-z0-9])non[\s_-]*commercial(?![a-z0-9])/i,
  },
  {
    label: 'Academic-only restriction',
    regex: /(?<![a-z0-9])academic[\s_-]+only(?![a-z0-9])/i,
  },
  {
    label: 'Research-Use-Only restriction',
    regex: /(?<![a-z0-9])research[\s_-]+use[\s_-]+only(?![a-z0-9])/i,
  },
  {
    label: 'Restricted TissueNet dataset provenance',
    regex: /(?<![a-z0-9])tissuenet(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted MoNuSeg dataset provenance',
    regex: /(?<![a-z0-9])monuseg(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted PanNuke dataset provenance',
    regex: /(?<![a-z0-9])pannuke(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted LIVECell dataset provenance',
    regex: /(?<![a-z0-9])livecell(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted DeepCell provenance',
    regex: /(?<![a-z0-9])deepcell(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted Mesmer / DeepCell provenance',
    regex: /(?<![a-z0-9])mesmer(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted DynamicNuclearNet dataset provenance',
    regex: /(?<![a-z0-9])dynamicnuclearnet(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted Cellpose dataset/weight provenance',
    regex: /(?<![a-z0-9])cellpose(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted Cellpose cyto2 weight provenance',
    regex: /(?<![a-z0-9])cyto[\s_-]?2(?:$|[^a-z0-9])/i,
  },
  {
    label: 'Restricted Cellpose cyto3 weight provenance',
    regex: /(?<![a-z0-9])cyto[\s_-]?3(?:$|[^a-z0-9])/i,
  },
  {
    label: 'Restricted Cellpose-SAM (cpsam) weight provenance',
    regex: /(?<![a-z0-9])cp[\s_-]?sam(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted CoNSeP dataset provenance',
    regex: /(?<![a-z0-9])consep(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted CPM17 dataset provenance',
    regex: /(?<![a-z0-9])cpm[\s_-]?17(?:$|[^a-z0-9])/i,
  },
  {
    label: 'Restricted Lizard dataset provenance',
    regex: /(?<![a-z0-9])lizard(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted EmbedSeg dataset/weight provenance',
    regex: /(?<![a-z0-9])embedseg(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted NeurIPS CellSeg dataset provenance',
    regex: /(?<![a-z0-9])neurips[\s_-]+cellseg(?:$|[^a-z]|v[0-9])/i,
  },
  {
    label: 'Restricted Laminar-B dataset provenance',
    regex: /(?<![a-z0-9])laminar[\s_-]+b(?:$|[^a-z]|v[0-9])/i,
  },
];

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

/** Constant-time equality comparison for equal-length hex digest strings. */
export function constantTimeHexEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

/** Return true if a SHA-256 hex digest matches one of the rejected synthetic placeholder hashes. */
export function isSyntheticPlaceholderSha256(hash: string): boolean {
  const normalized = hash.trim().toLowerCase();
  return SYNTHETIC_PLACEHOLDER_MODEL_SHA256S.some((placeholder) =>
    constantTimeHexEqual(normalized, placeholder),
  );
}

/**
 * Curated Pixelogy Model Zoo catalog (22 commercial-safe entries):
 * - 8 Pixelogy First-Party MIT Native models (compact opset-17 ONNX)
 * - 8 Verified Permissive Upstream Track B models
 * - 6 Additional BYO-ONNX architecture templates
 *
 * 0 weights are bundled in the repository or installers.
 */
export const MODEL_CATALOG: readonly OnnxModelEntry[] = [
  // -------------------------------------------------------------------------
  // Pixelogy First-Party MIT Native Models (8 compact models)
  // -------------------------------------------------------------------------
  {
    id: 'pixelogy-nuclei-2d-fluo',
    name: 'Pixelogy Nuclei 2D Fluorescence (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '238eb70f1886c97074d97d907d0d2ba61bb674333f6b103ccfebef3a9c2e5db0',
    requiresUserWeights: false,
    sizeMb: 6.72,
    estimatedRamMb: 128,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'nuclei',
    recommendedModalities: ['fluorescence_2d'],
    ...buildHostedModelUrls('pixelogy-nuclei-2d-fluo', {
      fp16Sha256: '52ce53712cda50358ce904fce0c54d015d51e5e827f0668153f7e599eb9a85e0',
    }),
    exportRecipe:
      'python scripts/training/train_nuclei_2d.py --variant fluo --out ./pixelogy-nuclei-2d-fluo.onnx',
    tasks: ['nuclei_segmentation_fluo'],
    trainingDatasets: [
      'Broad BBBC038 fluorescence train split (CC0-1.0)',
      'Broad BBBC039 train wells (CC0-1.0)',
      'Broad BBBC020 train split (CC0-1.0)',
    ],
    citation: 'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 InstanSeg 2D fluorescence nuclei.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT MobileUNetV2 fluorescence nuclei model (0 bundled weights; 6.72 MB FP32 / 3.41 MB FP16): compact opset-17 ONNX matching pure-Rust decode_instanseg_2d via built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-nuclei-2d-brightfield',
    name: 'Pixelogy Nuclei 2D Brightfield H&E/IHC (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: 'a7c104399e42c896e1e428ac3fb0edcfde9246f469bce281739eab889f8e9dc5',
    requiresUserWeights: false,
    sizeMb: 6.73,
    estimatedRamMb: 140,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'nuclei',
    recommendedModalities: ['brightfield_he', 'brightfield_ihc'],
    ...buildHostedModelUrls('pixelogy-nuclei-2d-brightfield', {
      fp16Sha256: '2fb2c71717d53a39d700fb59e0dbdbbdf72310022d9c66b2020cb354c4fe1d03',
    }),
    exportRecipe:
      'python scripts/training/train_nuclei_2d.py --variant brightfield --out ./pixelogy-nuclei-2d-brightfield.onnx',
    tasks: ['nuclei_segmentation_he'],
    trainingDatasets: [
      'Broad BBBC038 brightfield H&E train split (CC0-1.0)',
      'DeepLIIF paired brightfield IHC train split (CC-BY-4.0)',
    ],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 InstanSeg 2D brightfield H&E and IHC nuclei.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT MobileUNetV2 RGB brightfield H&E and IHC nuclei model (0 bundled weights; 6.73 MB FP32 / 3.41 MB FP16): compact opset-17 ONNX running via built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-nuclei-3d',
    name: 'Pixelogy Nuclei 3D Anisotropic ResUNet (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '1044227ec945a357570d8ce6e83176fd4fdd29351a57cb6f19f598a21cc294a7',
    requiresUserWeights: false,
    sizeMb: 8.76,
    estimatedRamMb: 512,
    supports2d: false,
    supports3d: true,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'nuclei_3d_boundary_offset',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'nuclei',
    recommendedModalities: ['fluorescence_3d'],
    ...buildHostedModelUrls('pixelogy-nuclei-3d', {
      fp16Sha256: '9874abc7ba243765699a224fbe67e2d85a46b0923621d754dc5ebebf2dc8d228',
    }),
    exportRecipe:
      'python scripts/training/train_nuclei_3d.py --out ./pixelogy-nuclei-3d.onnx',
    tasks: ['nuclei_segmentation_3d', 'cell_segmentation_3d'],
    trainingDatasets: [
      'Broad BBBC024 3D synthetic nuclei train split (CC0-1.0)',
      'Broad BBBC035 3D train split (CC0-1.0)',
      'Physics-based anisotropic 3D nuclear cluster generator (MIT)',
    ],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), Anisotropic 3D ResUNet boundary and offset nuclear segmentation.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT anisotropic 3D ResUNet model (0 bundled weights; 8.76 MB FP32 / 4.39 MB FP16): predicts 5-channel [fg_prob, boundary_prob, dz, dy, dx] volumes for decode_nuclei_3d_boundary_offset targeting browser onnxruntime-web and opt-in native GPU runtimes. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-cells-2d-dual',
    name: 'Pixelogy Cells + Nuclei 2D Dual-Head (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '0e1852833d579b59917b3209db48dceb8e4954bb23e3948e08c842d6061d86af',
    requiresUserWeights: false,
    sizeMb: 6.73,
    estimatedRamMb: 160,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'cells',
    recommendedModalities: ['fluorescence_2d'],
    ...buildHostedModelUrls('pixelogy-cells-2d-dual', {
      fp16Sha256: '2e0654f592beb7f7241afacddb1de20e12b58104c7c1add5ac485f4e07433399',
    }),
    exportRecipe:
      'python scripts/training/train_specialists_2d.py --model cells_2d_dual --out ./pixelogy-cells-2d-dual.onnx',
    tasks: ['cells_segmentation_2d_dual', 'multiplex_if_cell_segmentation', 'nuclei_segmentation_fluo'],
    trainingDatasets: [
      'Broad BBBC020 paired cells and nuclei train split (CC0-1.0)',
      'Physics-based paired cytoplasm and nuclei generator (MIT)',
    ],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 dual-head joint nuclei and whole-cell segmentation.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT dual-head MobileUNetV2 model (0 bundled weights; 6.73 MB FP32 / 3.41 MB FP16): jointly predicts 8-channel [nuclei(4), cell(4)] InstanSeg embeddings from fluorescence cytoplasm plus DAPI channels via built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-scratch-2d',
    name: 'Pixelogy Scratch Wound 2D Phase Contrast (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '80c222e03b79f13652345b6255dfd2dff57c967ebc5c9416674958b08a8fce47',
    requiresUserWeights: false,
    sizeMb: 4.23,
    estimatedRamMb: 120,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'scratch_wound_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'blots_assays',
    recommendedModalities: ['phase_contrast'],
    ...buildHostedModelUrls('pixelogy-scratch-2d', {
      fp16Sha256: 'f4eacc61f488750d6d415e90d54485cc16c6c79ef06efe12950b3ace84b20099',
    }),
    exportRecipe:
      'python scripts/training/train_specialists_2d.py --model scratch_2d --out ./pixelogy-scratch-2d.onnx',
    tasks: ['scratch_wound_2d'],
    trainingDatasets: ['ScratchSeg phase-contrast wound assay train split (CC-BY-4.0)'],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 phase-contrast scratch wound closure segmentation.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT MobileUNetV2 scratch wound gap model (0 bundled weights; 4.23 MB FP32 / 2.15 MB FP16): predicts per-pixel wound-gap probability maps on phase-contrast time-lapse assays via built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-virtual-dapi-2d',
    name: 'Pixelogy Virtual DAPI 2D Brightfield-to-Fluorescence (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '9fe8a4b705b3f4b2b6bb10299c2b402617812f1a24f4a2c0dbedfba5ab3cb4c9',
    requiresUserWeights: false,
    sizeMb: 4.23,
    estimatedRamMb: 140,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'virtual_stain_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'denoise_virtual',
    recommendedModalities: ['brightfield_ihc', 'brightfield_he'],
    ...buildHostedModelUrls('pixelogy-virtual-dapi-2d', {
      fp16Sha256: '6c1b148d83ff81dae6c4a8647cb6933b82bc7fac969098f1a9f3a9d8386648a8',
    }),
    exportRecipe:
      'python scripts/training/train_specialists_2d.py --model virtual_dapi_2d --out ./pixelogy-virtual-dapi-2d.onnx',
    tasks: ['virtual_stain_2d', 'image_denoising_restoration'],
    trainingDatasets: ['DeepLIIF paired brightfield IHC to DAPI train split (CC-BY-4.0)'],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 virtual DAPI nuclear staining from brightfield IHC/H&E.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT MobileUNetV2 virtual staining model (0 bundled weights; 4.23 MB FP32 / 2.15 MB FP16): synthesizes nuclear DAPI maps from brightfield IHC/H&E images for display exploration and downstream nuclear localization via built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-gel-bands-2d',
    name: 'Pixelogy Western Blot & DNA Gel Bands 2D (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '73b9ad2ac8ad6dd60d449ffc558c53b84eb0dafe62fb151e9ca3b7f56c7ed4c7',
    requiresUserWeights: false,
    sizeMb: 4.23,
    estimatedRamMb: 110,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'gel_bands_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'blots_assays',
    recommendedModalities: ['blot_gel'],
    ...buildHostedModelUrls('pixelogy-gel-bands-2d', {
      fp16Sha256: '23fa6787e0f00bf5af5002111d40ebf211a30c4dfec4cacccfbe915366b84cb7',
    }),
    exportRecipe:
      'python scripts/training/train_specialists_2d.py --model gel_bands_2d --out ./pixelogy-gel-bands-2d.onnx',
    tasks: ['gel_bands_2d', 'cell_boundary_watershed_2d'],
    trainingDatasets: ['Physics-based synthetic Western blot and agarose gel generator (MIT)'],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), MobileUNetV2 Western blot and agarose gel band detector.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT MobileUNetV2 blot and gel band segmentation model (0 bundled weights; 4.23 MB FP32 / 2.15 MB FP16): separates curved, smiling, and doublet bands via [band_fg_prob, band_boundary_prob] watershed decoding on built-in tract-onnx or browser onnxruntime-web. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'pixelogy-denoise-2d',
    name: 'Pixelogy Denoise 2D Fluorescence & Microscopy (MIT Native)',
    version: '0.3.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '832a0ed46a49460340454e01e5a727d86248e7591069bc7925e3c04476ed7fc5',
    requiresUserWeights: false,
    sizeMb: 5.44,
    estimatedRamMb: 120,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'image_to_image_2d',
    provenanceTier: 'pixelogy_mit_first_party',
    zooCategory: 'denoise_virtual',
    recommendedModalities: ['fluorescence_2d', 'em', 'general'],
    ...buildHostedModelUrls('pixelogy-denoise-2d', {
      fp16Sha256: '51438b76f94ac019f8c58abe8c4059742873e1a5a6a5f84c43fa5c5215a6956d',
    }),
    exportRecipe:
      'python scripts/training/train_denoise_2d.py --out ./pixelogy-denoise-2d.onnx',
    tasks: ['image_denoising_restoration'],
    trainingDatasets: [
      'Self-supervised Poisson-Gaussian fluorescence microscopy corpus (CC0-1.0)',
      'Broad BBBC039 low-SNR fluorescence train split (CC0-1.0)',
    ],
    citation:
      'Pixelogy First-Party MIT Model Zoo (2026), Residual UNet 2D self-supervised fluorescence denoising and restoration.',
    sourceUrl: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
    notes:
      'First-party MIT 2D self-supervised denoising model (0 bundled weights; 5.44 MB FP32 / 2.76 MB FP16): compact opset-17 ONNX running via built-in tract-onnx or browser onnxruntime-web for non-destructive preview restoration. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },

  // -------------------------------------------------------------------------
  // Tier A: Built-in pure-Rust `tract-onnx` CPU runtime (verified upstream & BYO)
  // -------------------------------------------------------------------------
  {
    id: 'instanseg-2d-brightfield-nuclei-onnx',
    name: 'InstanSeg 2D Brightfield Nuclei (Apache-2.0 Upstream ONNX)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: '9bddb8e891d3ee83f127c2e3fc5b998fd75aee3cd3ee7aa1a6477c4e21c9ea97',
    requiresUserWeights: false,
    sizeMb: 14.58,
    estimatedRamMb: 256,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'nuclei',
    recommendedModalities: ['brightfield_he', 'brightfield_ihc'],
    ...buildHostedModelUrls('instanseg-2d-brightfield-nuclei-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model instanseg-2d-brightfield-nuclei-onnx --out ./instanseg-2d-brightfield-nuclei-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['nuclei_segmentation_he'],
    trainingDatasets: [
      'TNBC 2018 (CC-BY-4.0)',
      'LyNSeC (CC-BY-4.0)',
      'NuInsSeg (CC-BY-4.0)',
      'IHC TMA (CC-BY-4.0)',
    ],
    citation:
      'Goldsborough et al., InstanSeg: an embedding-based instance segmentation algorithm optimized for accurate, efficient and portable cell segmentation, arXiv:2408.15954 (2024).',
    sourceUrl: 'https://github.com/instanseg/instanseg',
    notes:
      'Verified permissive Apache-2.0 InstanSeg brightfield nuclei ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) for H&E and IHC nuclear instance segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'instanseg-2d-single-channel-nuclei-onnx',
    name: 'InstanSeg 2D Fluorescence Nuclei (Apache-2.0 Upstream ONNX)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: 'dd973876fee103dda0735e8958f76d585909e1d874eb2401acef8c4491e0ea73',
    requiresUserWeights: false,
    sizeMb: 14.58,
    estimatedRamMb: 256,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'nuclei',
    recommendedModalities: ['fluorescence_2d'],
    ...buildHostedModelUrls('instanseg-2d-single-channel-nuclei-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model instanseg-2d-single-channel-nuclei-onnx --out ./instanseg-2d-single-channel-nuclei-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['nuclei_segmentation_fluo'],
    trainingDatasets: ['CPDMI 2023 (CC-BY-4.0)', 'DSB 2018 (CC0)', 'BSST265 (CC0)'],
    citation:
      'Goldsborough et al., InstanSeg: an embedding-based instance segmentation algorithm optimized for accurate, efficient and portable cell segmentation, arXiv:2408.15954 (2024).',
    sourceUrl: 'https://github.com/instanseg/instanseg',
    notes:
      'Verified permissive Apache-2.0 InstanSeg single-channel DAPI/Hoechst fluorescence nuclei ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) for built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'instanseg-2d-multiplex-if-cells-onnx',
    name: 'InstanSeg 2D Multiplex IF Cells (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 20.9,
    estimatedRamMb: 320,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'cells',
    recommendedModalities: ['fluorescence_2d'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model instanseg-2d-multiplex-if-cells-onnx --out ./instanseg-2d-multiplex-if-cells-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['multiplex_if_cell_segmentation', 'nuclei_segmentation_fluo'],
    trainingDatasets: ['CPDMI 2023 (CC-BY-4.0)'],
    citation:
      'Goldsborough et al., A novel channel invariant architecture for the segmentation of cells and nuclei in multiplexed images using InstanSeg, bioRxiv (2024).',
    sourceUrl: 'https://github.com/instanseg/instanseg',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own Apache-2.0 channel-invariant InstanSeg multiplex IF nuclei and whole-cell .onnx file and pinned SHA-256 digest for built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },
  {
    id: 'spotiflow-2d-synth-complex-onnx',
    name: 'Spotiflow 2D Synthetic Complex Puncta (BSD-3-Clause ONNX)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: '0d30c0824d4a59e238377d2e167e66821b92aa2241b24205722418424e0c0ac0',
    requiresUserWeights: false,
    sizeMb: 36.15,
    estimatedRamMb: 384,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'spotiflow_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'spots_tracking',
    recommendedModalities: ['smfish', 'fluorescence_2d'],
    ...buildHostedModelUrls('spotiflow-2d-synth-complex-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model spotiflow-2d-synth-complex-onnx --out ./spotiflow-2d-synth-complex-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['spot_detection_2d'],
    trainingDatasets: ['Synthetic multi-SNR PSF spots (BSD-3-Clause)'],
    citation:
      'Dominguez Mantes et al., Spotiflow: accurate and efficient spot detection for fluorescence microscopy with deep stereographic flow regression, Nature Methods (2025).',
    sourceUrl: 'https://github.com/weigertlab/spotiflow',
    notes:
      'Verified permissive BSD-3-Clause Spotiflow synth_complex ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) for subpixel 2D smFISH and puncta detection via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'spotiflow-2d-hybiss-onnx',
    name: 'Spotiflow 2D HybISS Fluorescence Spots (BSD-3-Clause ONNX)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: '6a7f5dfe2e8a9027ed5ea9c4925d3d46e5e2bdb91f6b115791173caf989414ac',
    requiresUserWeights: false,
    sizeMb: 36.15,
    estimatedRamMb: 384,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'spotiflow_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'spots_tracking',
    recommendedModalities: ['smfish', 'fluorescence_2d'],
    ...buildHostedModelUrls('spotiflow-2d-hybiss-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model spotiflow-2d-hybiss-onnx --out ./spotiflow-2d-hybiss-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['spot_detection_2d'],
    trainingDatasets: ['Spotiflow Zenodo 14914082 HybISS (BSD-3-Clause)'],
    citation:
      'Dominguez Mantes et al., Spotiflow: accurate and efficient spot detection for fluorescence microscopy with deep stereographic flow regression, Nature Methods (2025).',
    sourceUrl: 'https://github.com/weigertlab/spotiflow',
    notes:
      'Verified permissive BSD-3-Clause Spotiflow HybISS ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) for subpixel fluorescence puncta detection via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'stardist-2d-versatile-fluo-onnx',
    name: 'StarDist 2D Versatile Fluorescence (BSD-3-Clause ONNX)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: '14e5a15548a283c8f297a9ad00f626549ab16ffc3ca66e913a7fd9f32802f1f7',
    requiresUserWeights: false,
    sizeMb: 5.45,
    estimatedRamMb: 128,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'stardist_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'nuclei',
    recommendedModalities: ['fluorescence_2d'],
    ...buildHostedModelUrls('stardist-2d-versatile-fluo-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model stardist-2d-versatile-fluo-onnx --out ./stardist-2d-versatile-fluo-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['nuclei_segmentation_fluo'],
    trainingDatasets: ['DSB 2018 fluorescence subset (CC0)'],
    citation: 'Schmidt et al., Cell Detection with Star-convex Polygons, MICCAI 2018.',
    sourceUrl: 'https://github.com/stardist/stardist',
    notes:
      'Verified permissive BSD-3-Clause StarDist 2D fluorescence ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) for DAPI/Hoechst nuclear instance segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'careamics-n2v2-2d-denoise-onnx',
    name: 'CAREamics N2V2 2D Denoising (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 8.5,
    estimatedRamMb: 160,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'image_to_image_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'denoise_virtual',
    recommendedModalities: ['fluorescence_2d', 'em', 'general'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model careamics-n2v2-2d-denoise-onnx --out ./careamics-n2v2-2d-denoise-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['image_denoising_restoration'],
    trainingDatasets: ['Self-supervised on user images (no external GT)'],
    citation:
      'Hock et al., N2V2: Fixing Noise2Void Checkerboard Artifacts with Modified Sampling Strategies and a Tweaked Network Architecture, ECCV Workshops 2022.',
    sourceUrl: 'https://github.com/CAREamics/careamics',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause CAREamics N2V2 2D .onnx file and pinned SHA-256 digest for self-supervised fluorescence denoising and restoration via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },
  {
    id: 'panseg-2d-confocal-boundary-onnx',
    name: 'PlantSeg 2D Confocal Boundary (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 18.0,
    estimatedRamMb: 256,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'boundary_watershed_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'cells',
    recommendedModalities: ['fluorescence_2d', 'em'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model panseg-2d-confocal-boundary-onnx --out ./panseg-2d-confocal-boundary-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_boundary_watershed_2d'],
    trainingDatasets: ['EMBL Arabidopsis Ovules & Root (CC-BY-4.0 / CC0)'],
    citation:
      'Wolny et al., Accurate and versatile 3D segmentation of plant tissues at cellular resolution, eLife 2020.',
    sourceUrl: 'https://github.com/kreshuklab/plant-seg',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own MIT confocal boundary prediction .onnx file and pinned SHA-256 digest for 2D cell boundary and watershed segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },
  {
    id: 'nnunet-v2-2d-byo-onnx',
    name: 'nnU-Net v2 2D PlainConvUNet (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 24.0,
    estimatedRamMb: 320,
    supports2d: true,
    supports3d: false,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'boundary_watershed_2d',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'cells',
    recommendedModalities: ['em', 'general', 'fluorescence_2d'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model nnunet-v2-2d-byo-onnx --out ./nnunet-v2-2d-byo-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_boundary_watershed_2d'],
    trainingDatasets: ['User-supplied commercial-safe training data (BYO)'],
    citation:
      'Isensee et al., nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation, Nature Methods 2021.',
    sourceUrl: 'https://github.com/MIC-DKFZ/nnUNet',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own Apache-2.0 user-trained nnU-Net v2 2D PlainConvUNet .onnx file and pinned SHA-256 digest for boundary watershed segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },

  // -------------------------------------------------------------------------
  // Tier B: Opt-in browser `onnxruntime-web` & dynamic GPU runtimes
  // -------------------------------------------------------------------------
  {
    id: 'meta-sam2-hvit-tiny-onnx',
    name: 'Meta SAM 2.1 Hiera-Tiny Interactive (Apache-2.0 Encoder + Decoder ONNX)',
    version: '2.1.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: '9f5072564f5c3568d429b940595f2bf49d7b5aa6ddf00bc0208f29c43da77309',
    requiresUserWeights: false,
    sizeMb: 120.09,
    estimatedRamMb: 768,
    supports2d: true,
    supports3d: false,
    tier: 'tier_b_gpu_ort',
    runtime: 'webgpu_ort',
    decoderTask: 'microsam_mask',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'interactive_sam',
    recommendedModalities: [
      'general',
      'fluorescence_2d',
      'brightfield_he',
      'brightfield_ihc',
      'phase_contrast',
      'em',
    ],
    ...buildHostedModelUrls('meta-sam2-hvit-tiny-onnx', {
      modelFile: 'sam2.1_hiera_tiny_encoder.onnx',
      decoderFile: 'sam2.1_hiera_tiny_decoder.onnx',
      decoderSha256: 'e7fad40f7db6fa3173c70ae551ddee65a61015fbb50bc7ba0f697337a771b1dd',
      includePreviews: false,
    }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model meta-sam2-hvit-tiny-onnx --out ./meta-sam2-hvit-tiny-onnx.onnx --fp16 --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_segmentation_interactive', 'instance_embedding'],
    trainingDatasets: ['Meta SA-1B (Apache-2.0 weights)', 'Meta SA-V (Apache-2.0 weights)'],
    citation: 'Ravi et al., SAM 2: Segment Anything in Images and Videos, ICLR 2025.',
    sourceUrl: 'https://github.com/facebookresearch/sam2',
    notes:
      'Verified permissive Apache-2.0 Meta SAM 2.1 Hiera-Tiny encoder (104.32 MB) + decoder (15.78 MB) ONNX pack (0 bundled weights; downloaded on demand with pinned commit SHA and SHA-256 verification) targeting browser onnxruntime-web (WebGPU/WASM) and opt-in dynamic ONNX Runtime GPU backends. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'cellseg3d-wnet3d-onnx',
    name: 'CellSeg3D WNet3D Lightsheet/Confocal (MIT ONNX)',
    version: '1.0.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: '5e1d0a108b68f4ee3cfe670598d95b8b91965c37347ef9b45d6b7185e32acdd5',
    requiresUserWeights: false,
    sizeMb: 391.71,
    estimatedRamMb: 1024,
    supports2d: false,
    supports3d: true,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'cells',
    recommendedModalities: ['fluorescence_3d'],
    ...buildHostedModelUrls('cellseg3d-wnet3d-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model cellseg3d-wnet3d-onnx --out ./cellseg3d-wnet3d-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_segmentation_3d'],
    trainingDatasets: ['mesoSPIM Whole-Brain Zenodo 11095111 (CC-BY-4.0)'],
    citation:
      'Achard et al., CellSeg3D: self-supervised 3D cell segmentation for microscopy, eLife 2025.',
    sourceUrl: 'https://github.com/AdaptiveMotorControlLab/CellSeg3D',
    notes:
      'Verified permissive MIT CellSeg3D WNet3D ONNX pack (0 bundled weights; 391.71 MB downloaded on demand with pinned commit SHA and SHA-256 verification) targeting browser onnxruntime-web and opt-in dynamic ONNX Runtime GPU backends. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'spotiflow-3d-synth-onnx',
    name: 'Spotiflow 3D Volumetric Puncta (BSD-3-Clause ONNX)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: '040b09c0fe852229d5576d2457adfa1d03041a98c5e526ef8db9222c77c6e91e',
    requiresUserWeights: false,
    sizeMb: 108.49,
    estimatedRamMb: 1024,
    supports2d: false,
    supports3d: true,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'spots_tracking',
    recommendedModalities: ['smfish', 'fluorescence_3d'],
    ...buildHostedModelUrls('spotiflow-3d-synth-onnx', { includePreviews: false }),
    exportRecipe:
      'python scripts/export_byo_onnx.py --model spotiflow-3d-synth-onnx --out ./spotiflow-3d-synth-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['spot_detection_3d'],
    trainingDatasets: [
      'Synthetic 3D PSF spots (BSD-3-Clause)',
      'Spotiflow Zenodo 14914082 (BSD-3-Clause)',
    ],
    citation:
      'Dominguez Mantes et al., Spotiflow: accurate and efficient spot detection for fluorescence microscopy with deep stereographic flow regression, Nature Methods (2025).',
    sourceUrl: 'https://github.com/weigertlab/spotiflow',
    notes:
      'Verified permissive BSD-3-Clause Spotiflow 3D volumetric puncta ONNX pack (0 bundled weights; 108.49 MB downloaded on demand with pinned commit SHA and SHA-256 verification) targeting browser onnxruntime-web and opt-in dynamic ONNX Runtime GPU backends. Firewall performs license-metadata lint and SHA-256 byte integrity checks.',
  },
  {
    id: 'panseg-3d-confocal-onnx',
    name: 'PlantSeg 3D Confocal/Lightsheet (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 36.0,
    estimatedRamMb: 896,
    supports2d: false,
    supports3d: true,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'cells',
    recommendedModalities: ['fluorescence_3d', 'em'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model panseg-3d-confocal-onnx --out ./panseg-3d-confocal-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_segmentation_3d'],
    trainingDatasets: ['EMBL Arabidopsis 3D Ovules & Root (CC-BY-4.0 / CC0)'],
    citation:
      'Wolny et al., Accurate and versatile 3D segmentation of plant tissues at cellular resolution, eLife 2020.',
    sourceUrl: 'https://github.com/kreshuklab/plant-seg',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own MIT 3D confocal and lightsheet boundary .onnx file and pinned SHA-256 digest. Tier B targets browser onnxruntime-web today; native Desktop/HPC GPU execution is planned (Desktop only stages and SHA-256-verifies optional libonnxruntime dylibs). Firewall is a license-metadata lint and SHA-256 byte integrity check; provenance verification remains your responsibility.',
  },
  {
    id: 'trackastra-byo-clean-onnx',
    name: 'Trackastra Cell Tracking Transformer (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 40.0,
    estimatedRamMb: 512,
    supports2d: true,
    supports3d: true,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'trackastra_ort',
    provenanceTier: 'permissive_verified_upstream',
    zooCategory: 'spots_tracking',
    recommendedModalities: ['fluorescence_2d', 'fluorescence_3d', 'phase_contrast', 'general'],
    exportRecipe:
      'python scripts/export_byo_onnx.py --model trackastra-byo-clean-onnx --out ./trackastra-byo-clean-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_tracking_transformer'],
    trainingDatasets: ['User-supplied synthetic or CC-BY-4.0 tracks (BYO only)'],
    citation:
      'Gallusser and Weigert, Trackastra: Transformer-based cell tracking for live-cell microscopy, ECCV 2024.',
    sourceUrl: 'https://github.com/weigertlab/trackastra',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause Trackastra cell tracking transformer .onnx weights trained strictly on synthetic or CC-BY-4.0 tracks. Tier B targets browser onnxruntime-web today; native Desktop/HPC GPU execution is planned (Desktop only stages and SHA-256-verifies optional libonnxruntime dylibs). Firewall is a license-metadata lint and SHA-256 byte integrity check; provenance verification remains your responsibility.',
  },
] as const;

/**
 * Backward-compatible legacy catalog ID aliases resolving cleanly to verified templates
 * without polluting `MODEL_CATALOG` with deprecated entries.
 */
export const LEGACY_MODEL_CATALOG_ALIASES: Readonly<Record<string, string>> = {
  'microsam-vit-b-encoder-onnx': 'meta-sam2-hvit-tiny-onnx',
  'stardist-2d-versatile-he-onnx': 'instanseg-2d-brightfield-nuclei-onnx',
};

/**
 * Strictly validate an ONNX model catalog entry for safe model ID, permissive commercial-safe
 * licensing, training dataset compliance, and non-placeholder SHA-256 digest policy.
 */
export function validateModelLicense(
  entry: OnnxModelEntry,
  options?: ValidateModelLicenseOptions,
): ModelLicenseValidation {
  const reasons: string[] = [];

  if (!isSafeModelId(entry.id)) {
    reasons.push(
      `Model ID '${entry.id}' is invalid (must be 1..=${MAX_MODEL_ID_LEN} ASCII [A-Za-z0-9._-], no '..', '/', '\\', or leading '.')`,
    );
  }

  if (!entry.commercialSafe) {
    reasons.push('Model is not marked commercialSafe=true');
  }

  if (!ALLOWED_MODEL_SPDX_IDS.has(entry.spdxId)) {
    reasons.push(
      `SPDX license '${entry.spdxId}' is not in the permissive allowlist (${Array.from(ALLOWED_MODEL_SPDX_IDS).join(', ')})`,
    );
  }

  const auditFields = normalizeAuditText(
    [
      entry.id,
      entry.name,
      entry.license,
      entry.spdxId,
      entry.citation,
      entry.sourceUrl,
      entry.downloadUrl ?? '',
      entry.manifestUrl ?? '',
      entry.notes ?? '',
      entry.exportRecipe ?? '',
      ...entry.tasks,
      ...entry.trainingDatasets,
    ].join(' | '),
  );

  for (const rule of FORBIDDEN_LICENSE_OR_DATASET_PATTERNS) {
    if (rule.regex.test(auditFields)) {
      reasons.push(`Blocked provenance/license match: ${rule.label}`);
    }
  }

  if (entry.expectedSha256 === null) {
    const allowNullDigest =
      options?.allowTemplateDigest === false
        ? false
        : options?.allowTemplateDigest === true
          ? entry.requiresUserWeights !== false
          : Boolean(entry.requiresUserWeights);
    if (!allowNullDigest) {
      reasons.push(
        'expectedSha256 must be a valid 64-character lowercase hex SHA-256 digest (null is only permitted on BYO-ONNX templates with requiresUserWeights=true)',
      );
    }
  } else {
    const normalizedHash = entry.expectedSha256.trim().toLowerCase();
    if (!SHA256_HEX_RE.test(normalizedHash)) {
      reasons.push('expectedSha256 must be a valid 64-character lowercase hex SHA-256 digest');
    } else if (isSyntheticPlaceholderSha256(normalizedHash)) {
      reasons.push(
        'expectedSha256 matches a rejected synthetic placeholder digest; supply the actual SHA-256 of your local BYO-ONNX file',
      );
    }
  }

  if (!entry.sourceUrl.startsWith('https://')) {
    reasons.push('sourceUrl must use HTTPS');
  }

  for (const [label, url] of [
    ['downloadUrl', entry.downloadUrl],
    ['manifestUrl', entry.manifestUrl],
    ['decoderUrl', entry.decoderUrl],
    ['fp16DownloadUrl', entry.fp16DownloadUrl],
    ['previewBeforeUrl', entry.previewBeforeUrl],
    ['previewAfterUrl', entry.previewAfterUrl],
  ] as const) {
    if (url !== undefined && !url.startsWith('https://')) {
      reasons.push(`${label} must use HTTPS`);
    }
  }

  for (const [label, digest] of [
    ['decoderSha256', entry.decoderSha256],
    ['fp16Sha256', entry.fp16Sha256],
  ] as const) {
    if (digest !== undefined) {
      const norm = digest.trim().toLowerCase();
      if (!SHA256_HEX_RE.test(norm) || isSyntheticPlaceholderSha256(norm)) {
        reasons.push(`${label} must be a valid non-placeholder 64-character lowercase hex SHA-256 digest`);
      }
    }
  }

  if (!(Number.isFinite(entry.sizeMb) && entry.sizeMb > 0)) {
    reasons.push('sizeMb must be a positive finite number');
  }

  return {
    valid: reasons.length === 0,
    reasons,
  };
}

/**
 * Compute and verify SHA-256 of user-supplied ONNX model bytes using Web Crypto
 * (`crypto.subtle.digest`) when available, with deterministic pure-TS SHA-256 fallback.
 */
export async function verifyModelBytesSha256(
  bytes: Uint8Array,
  expectedSha256: string | null,
): Promise<ModelSha256Verification> {
  const expected = expectedSha256 === null ? '' : expectedSha256.trim().toLowerCase();
  let actualSha256: string;

  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === 'function') {
    // Copy into a standalone ArrayBuffer view so SharedArrayBuffer/offset slices never fail SubtleCrypto
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const digestBuf = await subtle.digest('SHA-256', copy.buffer);
    const digestBytes = new Uint8Array(digestBuf);
    let hex = '';
    for (let i = 0; i < digestBytes.length; i += 1) {
      hex += digestBytes[i]!.toString(16).padStart(2, '0');
    }
    actualSha256 = hex;
  } else {
    actualSha256 = sha256Hex(bytes);
  }

  const valid =
    SHA256_HEX_RE.test(expected) &&
    !isSyntheticPlaceholderSha256(expected) &&
    constantTimeHexEqual(actualSha256, expected);
  return {
    valid,
    actualSha256,
    expectedSha256: expected,
  };
}

/**
 * Look up a catalog entry by its unique model ID (resolving backward-compatible legacy
 * aliases such as `microsam-vit-b-encoder-onnx` -> `meta-sam2-hvit-tiny-onnx`).
 */
export function findCatalogModel(id: string): OnnxModelEntry | undefined {
  const direct = MODEL_CATALOG.find((entry) => entry.id === id);
  if (direct) return direct;
  const aliasTarget = LEGACY_MODEL_CATALOG_ALIASES[id];
  if (aliasTarget) {
    return MODEL_CATALOG.find((entry) => entry.id === aliasTarget);
  }
  return undefined;
}

/** Look up a catalog entry by its unique model ID (alias of `findCatalogModel`). */
export function getModelCatalogEntry(id: string): OnnxModelEntry | undefined {
  return findCatalogModel(id);
}

/** Return all catalog entries that pass strict permissive license & provenance validation. */
export function listClearedModels(tier?: ModelTier): readonly OnnxModelEntry[] {
  return MODEL_CATALOG.filter(
    (entry) =>
      (tier === undefined || entry.tier === tier) &&
      validateModelLicense(entry, { allowTemplateDigest: true }).valid,
  );
}

function inferTargetModalities(meta: DatasetRecommendationMeta): readonly ModelRecommendedModality[] {
  const mode = (meta.mode ?? '').trim().toLowerCase();

  if (
    mode.includes('blot') ||
    mode.includes('gel') ||
    mode.includes('western') ||
    mode === 'blot_gel'
  ) {
    return ['blot_gel'];
  }
  if (
    mode.includes('phase') ||
    mode.includes('scratch') ||
    mode.includes('wound') ||
    mode.includes('dic')
  ) {
    return ['phase_contrast'];
  }
  if (
    mode.includes('smfish') ||
    mode.includes('fish') ||
    mode.includes('spot') ||
    mode.includes('puncta')
  ) {
    return meta.is3d ? ['smfish', 'fluorescence_3d'] : ['smfish', 'fluorescence_2d'];
  }
  if (mode === 'em' || mode.includes('electron') || mode.includes('mito') || mode.includes('tem') || mode.includes('sem')) {
    return meta.is3d ? ['em', 'fluorescence_3d'] : ['em', 'general'];
  }
  if (mode.includes('ihc') || mode.includes('dab') || mode.includes('ki67')) {
    return ['brightfield_ihc', 'brightfield_he'];
  }
  if (
    meta.isBrightfield ||
    mode.includes('brightfield') ||
    mode.includes('h&e') ||
    mode.includes('he') ||
    mode.includes('histology') ||
    mode.includes('pathology')
  ) {
    return ['brightfield_he', 'brightfield_ihc'];
  }
  if (meta.is3d) {
    return ['fluorescence_3d'];
  }
  return ['fluorescence_2d'];
}

/**
 * Deterministically recommend and rank cleared catalog models for the active dataset
 * based on dimensionality (`is3d`), brightfield/RGB staining, channel count, and modality mode.
 */
export function recommendModelsForDataset(
  meta: DatasetRecommendationMeta,
): readonly OnnxModelEntry[] {
  const cleared = listClearedModels();
  const targetModalities = inferTargetModalities(meta);
  const primaryModality = targetModalities[0]!;
  const mode = (meta.mode ?? '').trim().toLowerCase();
  const channels = meta.channelCount ?? (meta.isRgb ? 3 : 1);
  const isTrackingMode = mode.includes('track') || mode.includes('timelapse') || mode.includes('time_lapse');
  const isDenoiseMode = mode.includes('denoise') || mode.includes('restore') || mode.includes('virtual');

  const scored: Array<{ entry: OnnxModelEntry; score: number; index: number }> = [];

  for (let index = 0; index < cleared.length; index += 1) {
    const entry = cleared[index]!;
    const supportsDim = meta.is3d ? entry.supports3d === true : entry.supports2d !== false;
    if (!supportsDim) continue;

    const mods = entry.recommendedModalities ?? [];
    let score = 0;

    if (mods.includes(primaryModality)) {
      score += 120;
    }
    for (let i = 1; i < targetModalities.length; i += 1) {
      if (mods.includes(targetModalities[i]!)) {
        score += 60;
      }
    }
    if (score === 0 && mods.includes('general')) {
      score += 20;
    }

    if (score === 0) continue;

    // Provenance tier preference: first-party MIT native models lead for their target modality
    if (entry.provenanceTier === 'pixelogy_mit_first_party') {
      score += 30;
    } else if (entry.provenanceTier === 'permissive_verified_upstream') {
      score += 10;
    }

    // Multi-channel fluorescence boost for dual/multiplex cell segmentation
    if (
      !meta.is3d &&
      !meta.isBrightfield &&
      primaryModality === 'fluorescence_2d' &&
      (channels >= 2 || meta.isRgb)
    ) {
      if (
        entry.tasks.includes('cells_segmentation_2d_dual') ||
        entry.tasks.includes('multiplex_if_cell_segmentation')
      ) {
        score += 25;
      }
    }

    // Explicit mode boosts
    if (isTrackingMode && entry.tasks.includes('cell_tracking_transformer')) {
      score += 90;
    }
    if (
      isDenoiseMode &&
      (entry.tasks.includes('image_denoising_restoration') || entry.tasks.includes('virtual_stain_2d'))
    ) {
      score += 70;
    }
    if (primaryModality === 'smfish' && (entry.tasks.includes('spot_detection_2d') || entry.tasks.includes('spot_detection_3d'))) {
      score += 50;
    }
    if (primaryModality === 'blot_gel' && entry.tasks.includes('gel_bands_2d')) {
      score += 50;
    }
    if (primaryModality === 'phase_contrast' && entry.tasks.includes('scratch_wound_2d')) {
      score += 50;
    }
    if (
      (primaryModality === 'brightfield_he' || primaryModality === 'brightfield_ihc') &&
      entry.tasks.includes('nuclei_segmentation_he')
    ) {
      score += 20;
    }

    scored.push({ entry, score, index });
  }

  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.map((item) => item.entry);
}
