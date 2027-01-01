export type McpModelTier = 'tier_a_tract' | 'tier_b_gpu_ort';

export type McpModelRuntime = 'tract_onnx_cpu' | 'webgpu_ort' | 'ort_dynamic_gpu';

export interface McpOnnxModelEntry {
  readonly id: string;
  readonly name: string;
  readonly version: string;
  readonly license: string;
  readonly spdxId: string;
  readonly commercialSafe: boolean;
  readonly expectedSha256: string | null;
  readonly requiresUserWeights?: boolean;
  readonly sizeMb: number;
  readonly tier?: McpModelTier;
  readonly runtime?: McpModelRuntime;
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

export interface McpWebGpuOrtProbe {
  readonly webgpuAvailable: boolean;
  readonly ortWebLoaded: boolean;
  readonly optInRequired: true;
  readonly recommendedExecutionProviders: readonly ('webgpu' | 'wasm')[];
  readonly reason: string;
}

export interface McpModelCatalogModule {
  readonly MODEL_CATALOG: readonly McpOnnxModelEntry[];
  readonly ALLOWED_MODEL_SPDX_IDS: ReadonlySet<string>;
  validateModelLicense: (
    entry: McpOnnxModelEntry,
    options?: { readonly allowTemplateDigest?: boolean },
  ) => { readonly valid: boolean; readonly reasons: readonly string[] };
  findCatalogModel?: (id: string) => McpOnnxModelEntry | undefined;
  getModelCatalogEntry: (id: string) => McpOnnxModelEntry | undefined;
  probeWebGpuOrtSupport?: () => Promise<McpWebGpuOrtProbe>;
}

let cachedCore: McpModelCatalogModule | undefined;

/**
 * Loads `@pixelogy/core` ONNX catalog and license firewall cleanly across npm workspaces,
 * compiled `dist/`, and Vitest/tsx monorepo execution without coupling build paths.
 */
export async function loadMcpModelCatalogModule(): Promise<McpModelCatalogModule> {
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
      cachedCore = (await import(specifier)) as McpModelCatalogModule;
      return cachedCore;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error
    ? lastErr
    : new Error('Unable to load @pixelogy/core model catalog module.');
}
