/**
 * Opt-in, Bring-Your-Own-ONNX (BYO-ONNX) architecture templates and license-metadata lint
 * + SHA-256 byte integrity check for Pixelogy V2.
 *
 * ZERO model weights are bundled in the Pixelogy repository or desktop installers
 * (keeping desktop bundles < 35 MB). Users supply their own local permissive `.onnx` file
 * along with a pinned 64-character SHA-256 digest. This firewall performs a strict
 * license-metadata lint and constant-time SHA-256 byte integrity check; verifying true
 * upstream training provenance remains the user's responsibility.
 *
 * Tier A templates execute natively via built-in pure-Rust `tract-onnx` on CPU (Desktop/HPC)
 * and via browser `onnxruntime-web` + WASM decoders. Tier B templates target browser
 * `onnxruntime-web` (WebGPU/WASM) today; native Desktop/HPC GPU execution is planned
 * (Desktop currently stages and SHA-256-verifies optional `libonnxruntime` shared libraries).
 */

import { sha256Hex } from '../utils/hash.js';

export type ModelTask =
  | 'nuclei_segmentation_fluo'
  | 'nuclei_segmentation_he'
  | 'multiplex_if_cell_segmentation'
  | 'spot_detection_2d'
  | 'spot_detection_3d'
  | 'image_denoising_restoration'
  | 'cell_boundary_watershed_2d'
  | 'cell_segmentation_3d'
  | 'cell_segmentation_interactive'
  | 'cell_tracking_transformer'
  | 'instance_embedding';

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
  | 'trackastra_ort';

export interface OnnxModelEntry {
  readonly id: string;
  readonly name: string;
  readonly version: string;
  readonly license: string;
  readonly spdxId: string;
  readonly commercialSafe: boolean;
  /** Pinned 64-char lowercase hex SHA-256 digest, or `null` on BYO-ONNX catalog templates awaiting user weights. */
  readonly expectedSha256: string | null;
  /** True on BYO-ONNX architecture templates where the user must supply their own local `.onnx` file + SHA-256. */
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
function normalizeAuditText(raw: string): string {
  return raw
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]/g, '')
    .replace(/[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]/g, '-');
}

/**
 * Tokens that immediately disqualify a model entry in the license-metadata lint due to
 * copyleft licensing or non-commercial / academic-only training dataset provenance.
 * Uses non-alphanumeric boundaries (`(?<![a-z0-9])`) so underscore/digit suffixes like
 * `tissuenet_v1`, `monuseg_2018`, `livecell_train`, `pannuke2020`, `deepcell_v1`,
 * `cellpose3`, `embedseg_2d`, `neurips_cellseg`, `gpl_v3`, `gplv3`, `lgplv2.1`,
 * `agplv3`, `mesmer`, `cyto2`, `cyto3`, `cpsam`, `consep`, `cpm17`, and `lizard`
 * cannot bypass the check.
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
 * Curated BYO-ONNX architecture templates (14 verified commercial-safe entries across
 * Tier A built-in pure-Rust `tract-onnx` and Tier B opt-in GPU/3D/ViT runtimes).
 * 0 weights are bundled or hosted by Pixelogy; users supply their own local permissive
 * `.onnx` file and pinned SHA-256 digest before installation or inference.
 */
export const MODEL_CATALOG: readonly OnnxModelEntry[] = [
  // -------------------------------------------------------------------------
  // Tier A: Built-in pure-Rust `tract-onnx` CPU runtime (zero installer bloat)
  // -------------------------------------------------------------------------
  {
    id: 'instanseg-2d-brightfield-nuclei-onnx',
    name: 'InstanSeg 2D Brightfield Nuclei (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 15.8,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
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
      'BYO-ONNX architecture template (0 bundled weights): supply your own Apache-2.0 InstanSeg brightfield nuclei .onnx file and pinned SHA-256 digest for H&E and IHC nuclear instance segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream checkpoint provenance remains your responsibility.',
  },
  {
    id: 'instanseg-2d-single-channel-nuclei-onnx',
    name: 'InstanSeg 2D Fluorescence Nuclei (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 15.8,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model instanseg-2d-single-channel-nuclei-onnx --out ./instanseg-2d-single-channel-nuclei-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['nuclei_segmentation_fluo'],
    trainingDatasets: ['CPDMI 2023 (CC-BY-4.0)', 'DSB 2018 (CC0)', 'BSST265 (CC0)'],
    citation:
      'Goldsborough et al., InstanSeg: an embedding-based instance segmentation algorithm optimized for accurate, efficient and portable cell segmentation, arXiv:2408.15954 (2024).',
    sourceUrl: 'https://github.com/instanseg/instanseg',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own Apache-2.0 InstanSeg single-channel DAPI/Hoechst fluorescence nuclei .onnx file and pinned SHA-256 digest for built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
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
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'instanseg_2d',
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
    name: 'Spotiflow 2D Synthetic Complex Puncta (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 47.4,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'spotiflow_2d',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model spotiflow-2d-synth-complex-onnx --out ./spotiflow-2d-synth-complex-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['spot_detection_2d'],
    trainingDatasets: ['Synthetic multi-SNR PSF spots (BSD-3-Clause)'],
    citation:
      'Dominguez Mantes et al., Spotiflow: accurate and efficient spot detection for fluorescence microscopy with deep stereographic flow regression, Nature Methods (2025).',
    sourceUrl: 'https://github.com/weigertlab/spotiflow',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause Spotiflow synth_complex .onnx file and pinned SHA-256 digest for subpixel 2D smFISH and puncta detection via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },
  {
    id: 'spotiflow-2d-hybiss-onnx',
    name: 'Spotiflow 2D HybISS Fluorescence Spots (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 47.4,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'spotiflow_2d',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model spotiflow-2d-hybiss-onnx --out ./spotiflow-2d-hybiss-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['spot_detection_2d'],
    trainingDatasets: ['Spotiflow Zenodo 14914082 HybISS (BSD-3-Clause)'],
    citation:
      'Dominguez Mantes et al., Spotiflow: accurate and efficient spot detection for fluorescence microscopy with deep stereographic flow regression, Nature Methods (2025).',
    sourceUrl: 'https://github.com/weigertlab/spotiflow',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause Spotiflow HybISS .onnx file and pinned SHA-256 digest for subpixel fluorescence puncta detection via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
  },
  {
    id: 'stardist-2d-versatile-fluo-onnx',
    name: 'StarDist 2D Versatile Fluorescence (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 5.4,
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'stardist_2d',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model stardist-2d-versatile-fluo-onnx --out ./stardist-2d-versatile-fluo-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['nuclei_segmentation_fluo'],
    trainingDatasets: ['DSB 2018 fluorescence subset (CC0)'],
    citation: 'Schmidt et al., Cell Detection with Star-convex Polygons, MICCAI 2018.',
    sourceUrl: 'https://github.com/stardist/stardist',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause StarDist 2D fluorescence .onnx file and pinned SHA-256 digest for DAPI/Hoechst nuclear instance segmentation via built-in tract-onnx. Firewall performs license-metadata lint and SHA-256 byte integrity checks; verifying upstream provenance remains your responsibility.',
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
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'image_to_image_2d',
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
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'boundary_watershed_2d',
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
    tier: 'tier_a_tract',
    runtime: 'tract_onnx_cpu',
    decoderTask: 'boundary_watershed_2d',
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
  // Tier B: Opt-in browser `onnxruntime-web` (native Desktop/HPC GPU planned)
  // -------------------------------------------------------------------------
  {
    id: 'meta-sam2-hvit-tiny-onnx',
    name: 'Meta SAM 2 Hiera-Tiny Interactive (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdxId: 'Apache-2.0',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 78.0,
    tier: 'tier_b_gpu_ort',
    runtime: 'webgpu_ort',
    decoderTask: 'microsam_mask',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model meta-sam2-hvit-tiny-onnx --out ./meta-sam2-hvit-tiny-onnx.onnx --fp16 --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_segmentation_interactive', 'instance_embedding'],
    trainingDatasets: ['Meta SA-1B (Apache-2.0 weights)', 'Meta SA-V (Apache-2.0 weights)'],
    citation: 'Ravi et al., SAM 2: Segment Anything in Images and Videos, ICLR 2025.',
    sourceUrl: 'https://github.com/facebookresearch/sam2',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): FP16 78 MB vanilla Meta SAM 2 Hiera-Tiny targeting browser onnxruntime-web (WebGPU/WASM) today; native Desktop/HPC GPU execution is planned (Desktop only stages and SHA-256-verifies optional libonnxruntime dylibs). Supply vanilla Meta SAM 2 or CC0/CC-BY-4.0 fine-tunes only; firewall is a license-metadata lint and SHA-256 byte integrity check, so provenance verification remains your responsibility.',
  },
  {
    id: 'cellseg3d-wnet3d-onnx',
    name: 'CellSeg3D WNet3D Lightsheet/Confocal (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'MIT License',
    spdxId: 'MIT',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 22.0,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
    exportRecipe:
      'python scripts/export_byo_onnx.py --model cellseg3d-wnet3d-onnx --out ./cellseg3d-wnet3d-onnx.onnx --opset 17 (see docs/BYO_ONNX_EXPORT_GUIDE.md)',
    tasks: ['cell_segmentation_3d'],
    trainingDatasets: ['mesoSPIM Whole-Brain Zenodo 11095111 (CC-BY-4.0)'],
    citation:
      'Achard et al., CellSeg3D: self-supervised 3D cell segmentation for microscopy, eLife 2025.',
    sourceUrl: 'https://github.com/AdaptiveMotorControlLab/CellSeg3D',
    notes:
      'BYO-ONNX architecture template (0 bundled weights): supply your own MIT CellSeg3D WNet3D .onnx file and pinned SHA-256 digest. Tier B targets browser onnxruntime-web today; native Desktop/HPC GPU execution is planned (Desktop only stages and SHA-256-verifies optional libonnxruntime dylibs). Firewall is a license-metadata lint and SHA-256 byte integrity check; provenance verification remains your responsibility.',
  },
  {
    id: 'spotiflow-3d-synth-onnx',
    name: 'Spotiflow 3D Volumetric Puncta (BYO-ONNX Template)',
    version: '1.0.0',
    license: 'BSD 3-Clause License',
    spdxId: 'BSD-3-Clause',
    commercialSafe: true,
    expectedSha256: null,
    requiresUserWeights: true,
    sizeMb: 142.0,
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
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
      'BYO-ONNX architecture template (0 bundled weights): supply your own BSD-3-Clause Spotiflow 3D .onnx file and pinned SHA-256 digest. Tier B targets browser onnxruntime-web today; native Desktop/HPC GPU execution is planned (Desktop only stages and SHA-256-verifies optional libonnxruntime dylibs). Firewall is a license-metadata lint and SHA-256 byte integrity check; provenance verification remains your responsibility.',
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
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'volume_3d_ort',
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
    tier: 'tier_b_gpu_ort',
    runtime: 'ort_dynamic_gpu',
    decoderTask: 'trackastra_ort',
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
