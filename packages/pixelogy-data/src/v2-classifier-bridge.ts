/**
 * Dedicated TypeScript WASM bridge for the deterministic Random Forest Pixel Classifier
 * (`crates/pixelogy-wasm/src/v2_classifier.rs`).
 *
 * All multi-channel image planes, class maps, and per-class probability maps cross the
 * WASM boundary as zero-base64 native TypedArrays (`Float64Array`, `Uint8Array`, `Float32Array`).
 */

import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

export type PixelClassifierChannelInput = Float64Array | TypedPixelArray | number[];

export type PixelClassifierFeatureKind =
  | 'raw_intensity'
  | 'sobel_gradient_magnitude'
  | 'gaussian_blur'
  | 'gaussian_gradient_magnitude'
  | 'laplacian_of_gaussian'
  | 'hessian_lambda1'
  | 'hessian_lambda2'
  | 'hessian_trace'
  | 'hessian_determinant'
  | 'local_std_dev';

export interface PixelClassifierFeatureDescriptor {
  channel: number;
  sigma: number | null;
  kind: PixelClassifierFeatureKind;
  name: string;
}

export interface PixelClassifierFeatureConfig {
  sigmas?: number[];
  include_raw?: boolean;
  include_sobel?: boolean;
  include_gaussian?: boolean;
  include_gradient?: boolean;
  include_log?: boolean;
  include_hessian?: boolean;
  include_local_std?: boolean;
}

export type PixelClassifierClassWeightMode = 'uniform' | 'balanced';

export interface PixelClassifierParams {
  features?: PixelClassifierFeatureConfig;
  num_trees?: number;
  max_depth?: number;
  min_samples_leaf?: number;
  max_features?: number | null;
  class_weight?: PixelClassifierClassWeightMode;
  seed?: number;
}

export interface BrushSample {
  x: number;
  y: number;
  class_id: number;
}

export interface ClassDiagnostics {
  class_id: number;
  train_sample_count: number;
  oob_sample_count: number;
  oob_precision: number;
  oob_recall: number;
  oob_f1: number;
}

export interface ClassifierDiagnostics {
  total_train_samples: number;
  oob_evaluated_samples: number;
  oob_accuracy: number;
  class_ids: number[];
  confusion_matrix: number[][];
  per_class: ClassDiagnostics[];
  feature_importances: number[];
  feature_descriptors: PixelClassifierFeatureDescriptor[];
}

export interface PixelClassifierPredictionSummary {
  width: number;
  height: number;
  class_ids: number[];
  class_pixel_counts: number[];
  class_map_sha256: string;
}

export interface PixelClassifierPrediction {
  width: number;
  height: number;
  classIds: Uint8Array;
  classMap: Uint8Array;
  /** Flat planar probability buffer `[classIndex * width * height + y * width + x]`. */
  probabilities: Float32Array;
  /** Convenience per-class `width * height` probability planes in `classIds` order. */
  classProbabilityMaps: Float32Array[];
  summary: PixelClassifierPredictionSummary;
}

export interface PixelClassifierTrainedResult {
  modelJson: string;
  diagnostics: ClassifierDiagnostics;
}

export interface PixelClassifierTrainingRun {
  modelJson: string;
  diagnostics: ClassifierDiagnostics;
  prediction: PixelClassifierPrediction;
}

interface WasmPixelClassifierPredictionHandle {
  width(): number;
  height(): number;
  num_classes(): number;
  class_ids_u8(): Uint8Array;
  class_map_u8(): Uint8Array;
  probabilities_f32(): Float32Array;
  class_probability_map_f32(class_index: number): Float32Array;
  summary_json(): string;
  free(): void;
}

interface WasmTrainedPixelClassifierHandle {
  diagnostics_json(): string;
  model_json(): string;
  predict(
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
  ): WasmPixelClassifierPredictionHandle;
  free(): void;
}

interface WasmPixelClassifierRunHandle {
  diagnostics_json(): string;
  model_json(): string;
  width(): number;
  height(): number;
  num_classes(): number;
  class_ids_u8(): Uint8Array;
  class_map_u8(): Uint8Array;
  probabilities_f32(): Float32Array;
  class_probability_map_f32(class_index: number): Float32Array;
  summary_json(): string;
  free(): void;
}

interface PixelogyClassifierWasmExports {
  train_pixel_classifier_mask_wasm(
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
    brush_mask: Uint8Array,
    params_json?: string,
  ): WasmTrainedPixelClassifierHandle;
  train_pixel_classifier_samples_wasm(
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
    samples_json: string,
    params_json?: string,
  ): WasmTrainedPixelClassifierHandle;
  train_and_predict_pixel_classifier_mask_wasm(
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
    brush_mask: Uint8Array,
    params_json?: string,
  ): WasmPixelClassifierRunHandle;
  train_and_predict_pixel_classifier_samples_wasm(
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
    samples_json: string,
    params_json?: string,
  ): WasmPixelClassifierRunHandle;
  predict_pixel_classifier_json_wasm(
    model_json: string,
    flat_channels: Float64Array,
    num_channels: number,
    width: number,
    height: number,
  ): WasmPixelClassifierPredictionHandle;
  describe_pixel_classifier_features_json(
    num_channels: number,
    feature_config_json?: string,
  ): string;
}

let classifierWasmPromise: Promise<PixelogyClassifierWasmExports> | null = null;

async function ensureClassifierWasm(): Promise<PixelogyClassifierWasmExports> {
  if (!classifierWasmPromise) {
    classifierWasmPromise = (async () => {
      await initPixelogyWasm();
      const wasmJsPath = '../wasm/pixelogy_wasm.js';
      return (await import(/* @vite-ignore */ wasmJsPath)) as PixelogyClassifierWasmExports;
    })().catch((err) => {
      classifierWasmPromise = null;
      throw err;
    });
  }
  return classifierWasmPromise;
}

function flattenChannelsToFloat64(
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
): Float64Array {
  if (channels.length === 0) {
    throw new Error('At least one image channel is required');
  }
  const planeLen = width * height;
  const flat = new Float64Array(channels.length * planeLen);
  for (let c = 0; c < channels.length; c += 1) {
    const ch = channels[c]!;
    if (ch.length !== planeLen) {
      throw new Error(
        `Channel ${c} length ${ch.length} does not match ${width}x${height} (${planeLen})`,
      );
    }
    const offset = c * planeLen;
    if (ch instanceof Float64Array) {
      flat.set(ch, offset);
    } else {
      for (let i = 0; i < planeLen; i += 1) {
        flat[offset + i] = ch[i]!;
      }
    }
  }
  return flat;
}

function toUint8Array(input: Uint8Array | number[]): Uint8Array {
  return input instanceof Uint8Array ? input : Uint8Array.from(input);
}

function extractPrediction(
  handle: WasmPixelClassifierPredictionHandle | WasmPixelClassifierRunHandle,
): PixelClassifierPrediction {
  const width = handle.width();
  const height = handle.height();
  const numClasses = handle.num_classes();
  const classIds = handle.class_ids_u8();
  const classMap = handle.class_map_u8();
  const probabilities = handle.probabilities_f32();
  const classProbabilityMaps: Float32Array[] = [];
  for (let c = 0; c < numClasses; c += 1) {
    classProbabilityMaps.push(handle.class_probability_map_f32(c));
  }
  const summary = JSON.parse(handle.summary_json()) as PixelClassifierPredictionSummary;
  return {
    width,
    height,
    classIds,
    classMap,
    probabilities,
    classProbabilityMaps,
    summary,
  };
}

/**
 * Enumerate the multi-scale feature descriptors generated for `numChannels` and `featureConfig`.
 */
export async function describePixelClassifierFeaturesWasm(
  numChannels: number,
  featureConfig?: PixelClassifierFeatureConfig,
): Promise<PixelClassifierFeatureDescriptor[]> {
  const mod = await ensureClassifierWasm();
  const raw = mod.describe_pixel_classifier_features_json(
    numChannels,
    featureConfig ? JSON.stringify(featureConfig) : undefined,
  );
  return JSON.parse(raw) as PixelClassifierFeatureDescriptor[];
}

/**
 * Train a deterministic Random Forest pixel classifier from a 2D brush stroke mask
 * (`0` = unlabeled, `1..=255` = class label).
 */
export async function trainPixelClassifierFromMaskWasm(
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
  brushMask: Uint8Array | number[],
  params?: PixelClassifierParams,
): Promise<PixelClassifierTrainedResult> {
  const mod = await ensureClassifierWasm();
  const flat = flattenChannelsToFloat64(channels, width, height);
  const mask = toUint8Array(brushMask);
  const handle = mod.train_pixel_classifier_mask_wasm(
    flat,
    channels.length,
    width,
    height,
    mask,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      modelJson: handle.model_json(),
      diagnostics: JSON.parse(handle.diagnostics_json()) as ClassifierDiagnostics,
    };
  } finally {
    handle.free();
  }
}

/**
 * Train a deterministic Random Forest pixel classifier from explicit `(x, y, class_id)` brush samples.
 */
export async function trainPixelClassifierFromSamplesWasm(
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
  samples: BrushSample[],
  params?: PixelClassifierParams,
): Promise<PixelClassifierTrainedResult> {
  const mod = await ensureClassifierWasm();
  const flat = flattenChannelsToFloat64(channels, width, height);
  const handle = mod.train_pixel_classifier_samples_wasm(
    flat,
    channels.length,
    width,
    height,
    JSON.stringify(samples),
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      modelJson: handle.model_json(),
      diagnostics: JSON.parse(handle.diagnostics_json()) as ClassifierDiagnostics,
    };
  } finally {
    handle.free();
  }
}

/**
 * Single-pass interactive brush-mask feature extraction + training + full-image prediction.
 */
export async function trainAndPredictPixelClassifierWasm(
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
  brushMask: Uint8Array | number[],
  params?: PixelClassifierParams,
): Promise<PixelClassifierTrainingRun> {
  const mod = await ensureClassifierWasm();
  const flat = flattenChannelsToFloat64(channels, width, height);
  const mask = toUint8Array(brushMask);
  const handle = mod.train_and_predict_pixel_classifier_mask_wasm(
    flat,
    channels.length,
    width,
    height,
    mask,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      modelJson: handle.model_json(),
      diagnostics: JSON.parse(handle.diagnostics_json()) as ClassifierDiagnostics,
      prediction: extractPrediction(handle),
    };
  } finally {
    handle.free();
  }
}

/**
 * Single-pass explicit-sample feature extraction + training + full-image prediction.
 */
export async function trainAndPredictPixelClassifierSamplesWasm(
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
  samples: BrushSample[],
  params?: PixelClassifierParams,
): Promise<PixelClassifierTrainingRun> {
  const mod = await ensureClassifierWasm();
  const flat = flattenChannelsToFloat64(channels, width, height);
  const handle = mod.train_and_predict_pixel_classifier_samples_wasm(
    flat,
    channels.length,
    width,
    height,
    JSON.stringify(samples),
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      modelJson: handle.model_json(),
      diagnostics: JSON.parse(handle.diagnostics_json()) as ClassifierDiagnostics,
      prediction: extractPrediction(handle),
    };
  } finally {
    handle.free();
  }
}

/**
 * Run deterministic full-image prediction from a persisted `.pixelogy.json` classifier recipe.
 */
export async function predictPixelClassifierWasm(
  modelJson: string,
  channels: PixelClassifierChannelInput[],
  width: number,
  height: number,
): Promise<PixelClassifierPrediction> {
  const mod = await ensureClassifierWasm();
  const flat = flattenChannelsToFloat64(channels, width, height);
  const handle = mod.predict_pixel_classifier_json_wasm(
    modelJson,
    flat,
    channels.length,
    width,
    height,
  );
  try {
    return extractPrediction(handle);
  } finally {
    handle.free();
  }
}
