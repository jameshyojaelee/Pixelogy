export type CatalogModelTier = 'tier_a_tract' | 'tier_b_gpu_ort';

export type CatalogModelRuntime = 'tract_onnx_cpu' | 'webgpu_ort' | 'ort_dynamic_gpu';

export interface CatalogModelEntry {
  readonly id: string;
  readonly name: string;
  readonly version: string;
  readonly license: string;
  readonly spdxId: string;
  readonly commercialSafe: boolean;
  readonly expectedSha256: string | null;
  readonly requiresUserWeights?: boolean;
  readonly sizeMb: number;
  readonly tier?: CatalogModelTier;
  readonly runtime?: CatalogModelRuntime;
  readonly decoderTask?: string;
  readonly exportRecipe?: string;
  readonly tasks: readonly string[];
  readonly trainingDatasets: readonly string[];
  readonly citation: string;
  readonly sourceUrl: string;
  readonly downloadUrl?: string;
  readonly manifestUrl?: string;
  readonly decoderUrl?: string;
  readonly decoderSha256?: string;
  readonly notes?: string;
}

export interface ModelCatalogModule {
  MODEL_CATALOG: readonly CatalogModelEntry[];
  validateModelLicense: (
    entry: CatalogModelEntry,
    options?: { readonly allowTemplateDigest?: boolean },
  ) => { readonly valid: boolean; readonly reasons: readonly string[] };
  getModelCatalogEntry: (id: string) => CatalogModelEntry | undefined;
  findCatalogModel?: (id: string) => CatalogModelEntry | undefined;
  probeWebGpuOrtSupport?: () => Promise<{
    readonly webgpuAvailable: boolean;
    readonly ortWebLoaded: boolean;
    readonly optInRequired: true;
    readonly recommendedExecutionProviders: readonly ('webgpu' | 'wasm')[];
    readonly reason: string;
  }>;
}

let cachedCore: ModelCatalogModule | undefined;

/**
 * Loads `@pixelogy/core` model catalog cleanly across npm workspaces, compiled `dist/`,
 * and monorepo Vitest/tsx dev execution.
 */
export async function loadModelCatalogModule(): Promise<ModelCatalogModule> {
  if (cachedCore) {
    return cachedCore;
  }
  const candidates = [
    '@pixelogy/core',
    ['..', '..', 'pixelogy-core', 'dist', 'index.js'].join('/'),
    ['..', '..', 'pixelogy-core', 'src', 'index.js'].join('/'),
  ];
  let lastErr: unknown;
  for (const specifier of candidates) {
    try {
      cachedCore = (await import(specifier)) as ModelCatalogModule;
      return cachedCore;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error
    ? lastErr
    : new Error('Unable to load @pixelogy/core model catalog module.');
}
