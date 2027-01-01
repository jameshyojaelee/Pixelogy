import { describe, expect, it, vi } from 'vitest';
import {
  OnnxIntegrityError,
  OnnxLicenseViolationError,
  OnnxModelRunner,
  SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
  assertModelLicenseCleared,
  createOnnxRuntimeWebAdapter,
  findCatalogModel,
  probeWebGpuOrtSupport,
  runOnnxSegmentation,
  sha256Hex,
  type BrowserOnnxSession,
  type BrowserOnnxTensor,
  type DesktopOnnxInvoker,
  type MicroSamMaskResult,
  type OnnxModelEntry,
  type OnnxRuntimeWebModuleLike,
  type StarDist2DResult,
  type WasmOnnxPostProcessor,
} from '../src/index.js';

const STARDIST_TEMPLATE = findCatalogModel('stardist-2d-versatile-fluo-onnx')!;

function makeManifestForBytes(bytes: Uint8Array, overrides: Partial<OnnxModelEntry> = {}): OnnxModelEntry {
  return {
    ...STARDIST_TEMPLATE,
    id: 'stardist-2d-test-model',
    expectedSha256: sha256Hex(bytes),
    requiresUserWeights: false,
    ...overrides,
  };
}

describe('V2 OnnxModelRunner: License Firewall, SHA-256 Gate, Tier A/B Desktop IPC, Runtimes & Browser Adapter', () => {
  it('hard-blocks copyleft licenses and restricted datasets (including DeepCell/Cellpose/EmbedSeg/Laminar-B) before dispatch', async () => {
    const modelBytes = new Uint8Array([0x08, 0x07, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74]);
    const invoker = vi.fn<DesktopOnnxInvoker>();
    const runner = new OnnxModelRunner({ backend: 'desktop', desktopInvoker: invoker });

    const forbiddenCases: Array<[string, Partial<OnnxModelEntry>]> = [
      ['GPL-3.0', { spdxId: 'GPL-3.0-only', license: 'GNU General Public License v3.0' }],
      ['LGPL-2.1', { spdxId: 'LGPL-2.1-only', license: 'LGPL 2.1' }],
      ['AGPL-3.0', { spdxId: 'AGPL-3.0-only', license: 'AGPL 3.0' }],
      ['CC-BY-NC-4.0', { spdxId: 'CC-BY-NC-4.0', license: 'CC-BY-NC 4.0' }],
      ['CC-BY-NC-ND', { notes: 'Restricted under CC-BY-NC-ND 4.0' }],
      ['Research-Use-Only', { notes: 'Model is research-use-only' }],
      ['Commons Clause', { license: 'Apache-2.0 with Commons Clause' }],
      ['TissueNet', { trainingDatasets: ['TissueNet v1.1'] }],
      ['MoNuSeg', { trainingDatasets: ['MoNuSeg 2018'] }],
      ['PanNuke', { notes: 'Fine-tuned on PanNuke' }],
      ['LIVECell', { trainingDatasets: ['LIVECell phase contrast'] }],
      ['DeepCell', { trainingDatasets: ['DeepCell Mesmer'] }],
      ['DynamicNuclearNet', { trainingDatasets: ['DynamicNuclearNet'] }],
      ['Cellpose', { notes: 'Fine-tuned from Cellpose cyto3' }],
      ['EmbedSeg', { trainingDatasets: ['EmbedSeg'] }],
      ['NeurIPS-CellSeg', { trainingDatasets: ['neurips-cellseg'] }],
      ['Laminar-B', { trainingDatasets: ['laminar-b'] }],
      ['commercialSafe=false', { commercialSafe: false }],
    ];

    for (const [label, patch] of forbiddenCases) {
      const badManifest = makeManifestForBytes(modelBytes, patch);
      expect(() => assertModelLicenseCleared(badManifest), label).toThrow(OnnxLicenseViolationError);

      await expect(
        runner.runSegmentation({
          manifest: badManifest,
          task: 'stardist_2d',
          inputNchw: new Float32Array(16),
          shape: [1, 1, 4, 4],
        }),
        label,
      ).rejects.toThrow(OnnxLicenseViolationError);

      await expect(
        runner.installModelFromFile('/tmp/model.onnx', badManifest),
        label,
      ).rejects.toThrow(OnnxLicenseViolationError);
    }

    expect(invoker).not.toHaveBeenCalled();
  });

  it('rejects tampered ONNX model bytes on SHA-256 mismatch before creating browser session', async () => {
    const cleanBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const tamperedBytes = new Uint8Array(cleanBytes);
    tamperedBytes[3] = (tamperedBytes[3] ?? 0) ^ 0x01;
    const manifest = makeManifestForBytes(cleanBytes);

    const createSession = vi.fn();
    const wasmPostProcessor: WasmOnnxPostProcessor = {
      decode_stardist_2d_json: vi.fn(),
      decode_microsam_mask_json: vi.fn(),
    };

    await expect(
      runOnnxSegmentation(
        {
          manifest,
          modelBytes: tamperedBytes,
          task: 'stardist_2d',
          inputNchw: new Float32Array(16),
          shape: [1, 1, 4, 4],
        },
        {
          backend: 'browser',
          browserRuntime: { createSession },
          wasmPostProcessor,
        },
      ),
    ).rejects.toThrow(OnnxIntegrityError);

    expect(createSession).not.toHaveBeenCalled();
    expect(wasmPostProcessor.decode_stardist_2d_json).not.toHaveBeenCalled();
  });

  it('dispatches Desktop Tauri IPC across all 5 Tier A tasks + microsam_mask with SHA-256 pinning, spots & restoredPlane outputs', async () => {
    const pinnedSha = sha256Hex('real-user-tier-a-onnx-weights');
    const manifest: OnnxModelEntry = {
      ...STARDIST_TEMPLATE,
      expectedSha256: pinnedSha,
      requiresUserWeights: false,
    };
    const snakeCaseManifest = {
      id: manifest.id,
      name: manifest.name,
      version: manifest.version,
      license: manifest.license,
      spdx_id: manifest.spdxId,
      commercial_safe: manifest.commercialSafe,
      expected_sha256: pinnedSha,
      size_mb: manifest.sizeMb,
      tier: manifest.tier,
      runtime: manifest.runtime,
      decoder_task: manifest.decoderTask,
      export_recipe: manifest.exportRecipe,
      tasks: [...manifest.tasks],
      training_datasets: [...manifest.trainingDatasets],
      citation: manifest.citation,
      source_url: manifest.sourceUrl,
      notes: manifest.notes,
    };
    const stardistResult: StarDist2DResult = {
      width: 4,
      height: 4,
      n_rays: 8,
      labels: [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
      object_count: 1,
      instances: [
        {
          id: 1,
          prob: 0.94,
          center_x: 1.5,
          center_y: 1.5,
          centroid_x: 1.5,
          centroid_y: 1.5,
          area_px: 4,
          polygon: [
            [2.5, 1.5],
            [1.5, 2.5],
            [0.5, 1.5],
            [1.5, 0.5],
          ],
        },
      ],
    };

    const seenRunRequests: Array<Record<string, unknown>> = [];
    let returnedVerifiedSha = pinnedSha;
    const invoker = vi.fn<DesktopOnnxInvoker>(async (cmd, args) => {
      if (cmd === 'list_installed_onnx_models') {
        return [
          {
            id: manifest.id,
            manifest: snakeCaseManifest,
            onnx_path: `/home/user/.pixelogy/models/${manifest.id}.onnx`,
            manifest_path: `/home/user/.pixelogy/models/${manifest.id}.manifest.json`,
            byte_len: 5400000,
            license_valid: true,
            provenance_kind: 'byo_user_supplied',
            user_attested_manifest: true,
          },
        ];
      }
      if (cmd === 'install_onnx_model_from_file') {
        return {
          id: manifest.id,
          manifest: snakeCaseManifest,
          onnx_path: `/home/user/.pixelogy/models/${manifest.id}.onnx`,
          manifest_path: `/home/user/.pixelogy/models/${manifest.id}.manifest.json`,
          byte_len: 5400000,
          license_valid: true,
        };
      }
      if (cmd === 'remove_onnx_model') {
        return true;
      }
      if (cmd === 'list_onnx_runtimes') {
        return {
          default_tier_a_runtime: 'tract_onnx_cpu',
          runtimes: [
            {
              id: 'tract_onnx_cpu',
              name: 'Pure-Rust tract-onnx CPU',
              tier: 'tier_a_tract',
              available: true,
              active: true,
              opt_in: false,
              accelerator: 'cpu',
            },
            {
              id: 'ort_dynamic_gpu',
              name: 'Dynamic ORT GPU',
              tier: 'tier_b_gpu_ort',
              available: false,
              active: false,
              opt_in: true,
              accelerator: 'coreml',
            },
          ],
        };
      }
      if (cmd === 'run_onnx_segmentation') {
        const req = (args?.request ?? {}) as Record<string, unknown>;
        seenRunRequests.push(req);
        const task = String(req['task']);
        const baseVerified = {
          model_id: String(req['model_id']),
          spdx_id: manifest.spdxId,
          sha256: returnedVerifiedSha,
          byte_len: 5400000,
        };
        if (task === 'spotiflow_2d') {
          return {
            runtime: 'tract-onnx',
            task: 'spotiflow_2d',
            verified: baseVerified,
            width: 4,
            height: 4,
            object_count: 2,
            labels: new Array(16).fill(0),
            spots: [
              { y: 1.25, x: 2.75, probability: 0.97 },
              { y: 3.1, x: 0.8, probability: 0.88 },
            ],
          };
        }
        if (task === 'image_to_image_2d') {
          return {
            runtime: 'tract-onnx',
            task: 'image_to_image_2d',
            verified: baseVerified,
            width: 4,
            height: 4,
            object_count: 0,
            labels: new Array(16).fill(0),
            restored_plane: new Array(16).fill(0.5),
            restored_snr_delta_db: 7.4,
          };
        }
        if (task === 'instanseg_2d' || task === 'boundary_watershed_2d' || task === 'microsam_mask') {
          return {
            runtime: 'tract-onnx',
            task,
            verified: baseVerified,
            width: 4,
            height: 4,
            object_count: 2,
            labels: [0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2, 0],
          };
        }
        return {
          runtime: 'tract-onnx',
          task: 'stardist_2d',
          verified: baseVerified,
          width: 4,
          height: 4,
          object_count: 1,
          labels: stardistResult.labels,
          stardist: stardistResult,
        };
      }
      throw new Error(`Unexpected IPC command: ${cmd}`);
    });

    const fixedDate = new Date('2026-12-20T00:00:00.000Z');
    const runner = new OnnxModelRunner({
      backend: 'desktop',
      desktopInvoker: invoker,
      now: () => fixedDate,
    });

    // Rejects installing unpinned BYO template (expectedSha256: null) or synthetic placeholder hash
    const unpinnedByoTemplate = findCatalogModel('careamics-n2v2-2d-denoise-onnx')!;
    expect(unpinnedByoTemplate.expectedSha256).toBeNull();
    await expect(runner.installModelFromFile('/downloads/n2v2.onnx', unpinnedByoTemplate)).rejects.toThrow(
      OnnxIntegrityError,
    );
    await expect(
      runner.installModelFromFile('/downloads/stardist.onnx', {
        ...manifest,
        expectedSha256: SYNTHETIC_PLACEHOLDER_MODEL_SHA256S[0]!,
      }),
    ).rejects.toThrow(OnnxLicenseViolationError);

    const installed = await runner.installModelFromFile('/downloads/stardist.onnx', manifest);
    expect(installed.id).toBe(manifest.id);
    expect(installed.manifest.spdxId).toBe('BSD-3-Clause');
    expect(installed.manifest.tier).toBe('tier_a_tract');
    expect(installed.manifest.decoderTask).toBe('stardist_2d');
    expect(installed.manifest.expectedSha256).toBe(pinnedSha);

    const listed = await runner.listInstalledModels();
    expect(listed).toHaveLength(1);
    expect(listed[0]!.manifest.spdxId).toBe('BSD-3-Clause');

    // listRuntimes() desktop IPC
    const rtReport = await runner.listRuntimes();
    expect(rtReport.source).toBe('desktop');
    expect(rtReport.defaultTierARuntime).toBe('tract_onnx_cpu');
    expect(rtReport.runtimes.some((r) => r.id === 'tract_onnx_cpu' && r.available)).toBe(true);
    expect(rtReport.runtimes.some((r) => r.id === 'ort_dynamic_gpu' && r.optIn)).toBe(true);

    // 1. StarDist 2D
    const input = new Float32Array(16).fill(0.25);
    const res = await runner.runSegmentation({
      manifest,
      task: 'stardist_2d',
      inputNchw: input,
      shape: [1, 1, 4, 4],
      stardistParams: { prob_thresh: 0.6, nms_thresh: 0.35 },
    });
    expect(seenRunRequests[0]!['expected_sha256']).toBe(pinnedSha);
    expect(res.task).toBe('stardist_2d');
    expect(res.objectCount).toBe(1);
    expect(res.provenance.modelSha256).toBe(pinnedSha);

    // 2. Spotiflow 2D -> returns spots array
    const spotOut = await runner.runSegmentation({
      manifest: { ...findCatalogModel('spotiflow-2d-synth-complex-onnx')!, expectedSha256: pinnedSha, requiresUserWeights: false },
      task: 'spotiflow_2d',
      inputNchw: input,
      shape: [1, 1, 4, 4],
      spotiflowParams: { prob_thresh: 0.5, min_distance_px: 2, flow_sigma: 1.0, max_spots: 100 },
    });
    expect(spotOut.task).toBe('spotiflow_2d');
    expect(spotOut.spots).toHaveLength(2);
    expect(spotOut.spots?.[0]).toEqual({ y: 1.25, x: 2.75, probability: 0.97 });

    // 3. CAREamics image_to_image_2d -> returns restoredPlane Float32Array + restoredSnrDeltaDb
    const denoiseOut = await runner.runSegmentation({
      manifest: { ...findCatalogModel('careamics-n2v2-2d-denoise-onnx')!, expectedSha256: pinnedSha, requiresUserWeights: false },
      task: 'image_to_image_2d',
      inputNchw: input,
      shape: [1, 1, 4, 4],
      imageToImageParams: { normalize_output: true },
    });
    expect(denoiseOut.task).toBe('image_to_image_2d');
    expect(denoiseOut.restoredPlane).toBeInstanceOf(Float32Array);
    expect(denoiseOut.restoredPlane?.length).toBe(16);
    expect(denoiseOut.restoredSnrDeltaDb).toBeCloseTo(7.4, 4);

    // 4. InstanSeg 2D, Boundary Watershed 2D, and microsam_mask (with matching decoderTask manifests)
    const taskManifests: Array<{
      task: 'instanseg_2d' | 'boundary_watershed_2d' | 'microsam_mask';
      entry: OnnxModelEntry;
    }> = [
      {
        task: 'instanseg_2d',
        entry: {
          ...findCatalogModel('instanseg-2d-brightfield-nuclei-onnx')!,
          expectedSha256: pinnedSha,
          requiresUserWeights: false,
        },
      },
      {
        task: 'boundary_watershed_2d',
        entry: {
          ...findCatalogModel('panseg-2d-confocal-boundary-onnx')!,
          expectedSha256: pinnedSha,
          requiresUserWeights: false,
        },
      },
      {
        task: 'microsam_mask',
        entry: {
          ...manifest,
          id: 'custom-tier-a-microsam-mask',
          decoderTask: 'microsam_mask',
        },
      },
    ];
    for (const { task, entry } of taskManifests) {
      const out = await runner.runSegmentation({
        manifest: entry,
        task,
        inputNchw: input,
        shape: [1, 1, 4, 4],
      });
      expect(out.task).toBe(task);
      expect(out.objectCount).toBe(2);
      expect(out.labels).toBeInstanceOf(Uint32Array);
    }

    // 5. Rejects task/decoderTask mismatch (e.g. legacy stardist H&E alias -> instanseg_2d called as stardist_2d)
    await expect(
      runner.runSegmentation({
        modelId: 'stardist-2d-versatile-he-onnx',
        task: 'stardist_2d',
        inputNchw: input,
        shape: [1, 1, 4, 4],
      }),
    ).rejects.toThrow(/Incompatible ONNX task/i);

    // 6. Rejects Tier B / 3D / Trackastra templates on desktop-tract-onnx with clear actionable error
    for (const tierBId of [
      'meta-sam2-hvit-tiny-onnx',
      'cellseg3d-wnet3d-onnx',
      'trackastra-byo-clean-onnx',
    ]) {
      await expect(
        runner.runSegmentation({
          modelId: tierBId,
          task: 'microsam_mask',
          inputNchw: input,
          shape: [1, 1, 4, 4],
        }),
      ).rejects.toThrow(/desktop-tract-onnx/i);
    }

    // Mismatch between pinned expectedSha256 and raw.verified.sha256 throws OnnxIntegrityError
    returnedVerifiedSha = sha256Hex('different-tampered-desktop-model');
    await expect(
      runner.runSegmentation({
        manifest,
        task: 'stardist_2d',
        inputNchw: input,
        shape: [1, 1, 4, 4],
      }),
    ).rejects.toThrow(OnnxIntegrityError);

    // Unpinned BYO catalog template lookup by modelId (expectedSha256: null) omits expected_sha256 on Desktop IPC
    returnedVerifiedSha = pinnedSha;
    const unpinnedRes = await runner.runSegmentation({
      modelId: unpinnedByoTemplate.id,
      task: 'image_to_image_2d',
      inputNchw: input,
      shape: [1, 1, 4, 4],
    });
    expect(seenRunRequests.at(-1)!['expected_sha256']).toBeUndefined();
    expect(unpinnedRes.provenance.modelSha256).toBe(pinnedSha);

    // Hosted pinned catalog lookup by modelId forwards its pinned expected_sha256 on Desktop IPC
    returnedVerifiedSha = STARDIST_TEMPLATE.expectedSha256!;
    const pinnedRes = await runner.runSegmentation({
      modelId: STARDIST_TEMPLATE.id,
      task: 'stardist_2d',
      inputNchw: input,
      shape: [1, 1, 4, 4],
    });
    expect(seenRunRequests.at(-1)!['expected_sha256']).toBe(STARDIST_TEMPLATE.expectedSha256);
    expect(pinnedRes.provenance.modelSha256).toBe(STARDIST_TEMPLATE.expectedSha256);

    expect(await runner.removeModel(manifest.id)).toBe(true);
  });

  it('probes WebGPU ORT support without statically importing onnxruntime-web and reports browser fallback runtimes', async () => {
    const noGpu = await probeWebGpuOrtSupport({ navigatorOverride: {} });
    expect(noGpu.webgpuAvailable).toBe(false);
    expect(noGpu.optInRequired).toBe(true);
    expect(noGpu.recommendedExecutionProviders).toEqual(['wasm']);

    const withGpu = await probeWebGpuOrtSupport({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({
            info: { vendor: 'apple', architecture: 'metal-3', device: 'M3' },
          }),
        },
      },
    });
    expect(withGpu.webgpuAvailable).toBe(true);
    expect(withGpu.adapterInfo?.vendor).toBe('apple');
    expect(withGpu.optInRequired).toBe(true);
    expect(withGpu.recommendedExecutionProviders).toEqual(['webgpu', 'wasm']);

    const browserRunner = new OnnxModelRunner({ backend: 'browser' });
    const browserRuntimes = await browserRunner.listRuntimes({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({ info: { vendor: 'nvidia' } }),
        },
      },
    });
    expect(browserRuntimes.source).toBe('browser');
    expect(browserRuntimes.webgpuProbe?.webgpuAvailable).toBe(true);
    const webgpuRt = browserRuntimes.runtimes.find((r) => r.id === 'webgpu_ort');
    expect(webgpuRt?.optIn).toBe(true);
    expect(webgpuRt?.available).toBe(true);
    expect(webgpuRt?.accelerator).toBe('webgpu');
  });

  it('runs browser onnxruntime-web adapter with WebGPU->WASM fallback and WASM StarDist/micro-SAM decoders', async () => {
    const modelBytes = new Uint8Array([0x08, 0x07, 0x3a, 0x02, 0x01, 0x02]);
    const sdManifest = makeManifestForBytes(modelBytes, {
      id: 'stardist-2d-browser-test',
      spdxId: 'BSD-3-Clause',
    });
    const samManifest = makeManifestForBytes(modelBytes, {
      id: 'microsam-browser-test',
      spdxId: 'MIT',
      decoderTask: 'microsam_mask',
    });

    const releaseSpy = vi.fn();
    let mode: 'stardist' | 'microsam' = 'stardist';

    class MockTensor implements BrowserOnnxTensor {
      readonly data: Float32Array;
      readonly dims: readonly number[];
      constructor(_type: 'float32', data: Float32Array, dims: readonly number[]) {
        this.data = data;
        this.dims = dims;
      }
    }

    const mockOrt: OnnxRuntimeWebModuleLike = {
      Tensor: MockTensor,
      InferenceSession: {
        create: vi.fn(async (_bytes, options) => {
          if (options?.executionProviders?.includes('webgpu')) {
            throw new Error('WebGPU adapter not available');
          }
          const session: BrowserOnnxSession = {
            inputNames: ['input'],
            outputNames: mode === 'stardist' ? ['prob', 'dist'] : ['mask_logits', 'iou_predictions'],
            run: async (): Promise<Record<string, BrowserOnnxTensor>> => {
              if (mode === 'stardist') {
                return {
                  prob: new MockTensor('float32', new Float32Array(16).fill(0.9), [1, 1, 4, 4]),
                  dist: new MockTensor('float32', new Float32Array(64).fill(2.0), [1, 4, 4, 4]),
                };
              }
              const maskData = new Float32Array(32);
              maskData.fill(-2.0, 0, 16);
              maskData.fill(3.5, 16, 32);
              return {
                mask_logits: new MockTensor('float32', maskData, [1, 2, 4, 4]),
                iou_predictions: new MockTensor('float32', new Float32Array([0.45, 0.96]), [1, 2]),
              };
            },
            release: releaseSpy,
          };
          return session;
        }),
      },
    };

    const sdDecoded: StarDist2DResult = {
      width: 4,
      height: 4,
      n_rays: 4,
      labels: new Array(16).fill(1),
      instances: [
        {
          id: 1,
          prob: 0.9,
          center_x: 2,
          center_y: 2,
          centroid_x: 2,
          centroid_y: 2,
          area_px: 16,
          polygon: [
            [4, 2],
            [2, 4],
            [0, 2],
            [2, 0],
          ],
        },
      ],
      object_count: 1,
    };

    const samDecoded: MicroSamMaskResult = {
      width: 8,
      height: 8,
      mask: new Array(64).fill(1),
      labels: new Array(64).fill(1),
      object_count: 1,
      area_px: 64,
      centroid_x: 3.5,
      centroid_y: 3.5,
      bbox: [0, 0, 8, 8],
      iou_confidence: 0.96,
    };

    const wasmPostProcessor: WasmOnnxPostProcessor = {
      decode_stardist_2d_json: vi.fn((_prob, _dist, h, w, nRays) => {
        expect(h).toBe(4);
        expect(w).toBe(4);
        expect(nRays).toBe(4);
        return JSON.stringify(sdDecoded);
      }),
      decode_microsam_mask_json: vi.fn((logits, lh, lw, th, tw, predictedIou) => {
        expect(lh).toBe(4);
        expect(lw).toBe(4);
        expect(th).toBe(8);
        expect(tw).toBe(8);
        expect(predictedIou).toBeCloseTo(0.96, 4);
        expect(logits[0]).toBeCloseTo(3.5, 4);
        return JSON.stringify(samDecoded);
      }),
    };

    const runner = new OnnxModelRunner({
      backend: 'browser',
      browserRuntime: createOnnxRuntimeWebAdapter(mockOrt),
      wasmPostProcessor,
    });

    mode = 'stardist';
    const sdOut = await runner.runSegmentation({
      manifest: sdManifest,
      modelBytes,
      task: 'stardist_2d',
      inputNchw: new Float32Array(16).fill(1.0),
      shape: [1, 1, 4, 4],
      stardistParams: { prob_thresh: 0.5 },
    });
    expect(sdOut.objectCount).toBe(1);
    expect(sdOut.provenance.backend).toBe('browser-onnxruntime-web');
    expect(sdOut.provenance.executionProvider).toBe('wasm');

    mode = 'microsam';
    const samOut = await runner.runSegmentation({
      manifest: samManifest,
      modelBytes,
      task: 'microsam_mask',
      inputNchw: new Float32Array(16).fill(1.0),
      shape: [1, 1, 4, 4],
      targetHeight: 8,
      targetWidth: 8,
      microsamParams: {
        points: [{ x: 4, y: 4, positive: true }],
      },
    });
    expect(samOut.task).toBe('microsam_mask');
    expect(samOut.objectCount).toBe(1);
    expect(samOut.microsam?.iou_confidence).toBeCloseTo(0.96, 4);
    expect(releaseSpy).toHaveBeenCalledTimes(2);
  });

  it('normalizes Rust Desktop OnnxRuntimeDescriptor fields and dispatches all 4 additional Tier A tasks in browser', async () => {
    // 1. Desktop Rust OnnxRuntimeDescriptor normalization
    const desktopInvoker = vi.fn<DesktopOnnxInvoker>(async () => [
      {
        id: 'tract_onnx_cpu',
        name: 'tract-onnx (Built-in Pure-Rust CPU)',
        tier: 'tier_a_builtin',
        license: 'Apache-2.0 / MIT',
        available: true,
        execution_providers: ['CPU'],
        supported_tasks: ['stardist_2d', 'instanseg_2d'],
        library_path: null,
        library_sha256: null,
        sha256_verified: null,
        notes: 'Always-available pure-Rust runtime.',
      },
      {
        id: 'ort_dynamic_gpu',
        name: 'ONNX Runtime (Opt-in External GPU/CPU)',
        tier: 'tier_b_opt_in',
        license: 'MIT',
        available: true,
        execution_providers: ['CoreML', 'CPU'],
        supported_tasks: ['sam2_hvit_t'],
        library_path: '/Users/test/.pixelogy/runtimes/libonnxruntime.dylib',
        library_sha256: 'b'.repeat(64),
        sha256_verified: true,
        notes: 'Verified dylib.',
      },
    ]);
    const desktopRunner = new OnnxModelRunner({ backend: 'desktop', desktopInvoker });
    const rt = await desktopRunner.listRuntimes();
    expect(rt.runtimes[0]!.active).toBe(true);
    expect(rt.runtimes[0]!.accelerator).toBe('CPU');
    expect(rt.runtimes[0]!.details).toBe('Always-available pure-Rust runtime.');
    expect(rt.runtimes[0]!.supported_tasks).toEqual(['stardist_2d', 'instanseg_2d']);
    expect(rt.runtimes[1]!.tier).toBe('tier_b_gpu_ort');
    expect(rt.runtimes[1]!.accelerator).toBe('CoreML, CPU');
    expect(rt.runtimes[1]!.details).toBe('Verified dylib.');
    expect(rt.runtimes[1]!.sha256_verified).toBe(true);
    expect(rt.runtimes[1]!.library_path).toContain('libonnxruntime.dylib');
    expect(rt.runtimes[1]!.library_sha256).toBe('b'.repeat(64));

    // 2. Browser dispatch for instanseg_2d, spotiflow_2d, image_to_image_2d, boundary_watershed_2d
    const modelBytes = new Uint8Array([0x08, 0x07, 0x12, 0x04, 0x01, 0x02, 0x03, 0x04]);
    let activeTask: 'instanseg_2d' | 'spotiflow_2d' | 'image_to_image_2d' | 'boundary_watershed_2d' = 'instanseg_2d';

    const mockAdapter = {
      createSession: async () => ({
        executionProvider: 'wasm',
        session: {
          inputNames: ['input'],
          outputNames: activeTask === 'spotiflow_2d' ? ['prob', 'flow'] : ['output'],
          run: async (): Promise<Record<string, BrowserOnnxTensor>> => {
            if (activeTask === 'instanseg_2d') {
              return { output: { data: new Float32Array(8 * 16).fill(0.5), dims: [1, 8, 4, 4] } };
            }
            if (activeTask === 'spotiflow_2d') {
              return {
                prob: { data: new Float32Array(16).fill(0.8), dims: [1, 1, 4, 4] },
                flow: { data: new Float32Array(48).fill(0.1), dims: [1, 3, 4, 4] },
              };
            }
            if (activeTask === 'image_to_image_2d') {
              return { output: { data: new Float32Array(16).fill(0.75), dims: [1, 1, 4, 4] } };
            }
            return { output: { data: new Float32Array(32).fill(0.9), dims: [1, 2, 4, 4] } };
          },
        },
      }),
    };

    const wasmPostProcessor: WasmOnnxPostProcessor = {
      decode_stardist_2d_json: vi.fn(),
      decode_microsam_mask_json: vi.fn(),
      decode_instanseg_2d_wasm: vi.fn(() =>
        JSON.stringify({
          width: 4,
          height: 4,
          labels: new Array(16).fill(1),
          instances: [{ id: 1, seed_y: 2, seed_x: 2, seed_score: 0.9, sigma: 2, centroid_x: 2, centroid_y: 2, area_px: 16 }],
          object_count: 1,
        }),
      ),
      decode_spotiflow_2d_wasm: vi.fn(() =>
        JSON.stringify({
          width: 4,
          height: 4,
          labels: new Array(16).fill(0),
          spots: [{ y: 1.5, x: 2.5, probability: 0.91 }],
          spot_count: 1,
        }),
      ),
      blend_image_to_image_tiles_wasm: vi.fn(() => new Float32Array(16).fill(0.75)),
      decode_boundary_watershed_2d_wasm: vi.fn(() =>
        JSON.stringify({
          width: 4,
          height: 4,
          labels: new Array(16).fill(1),
          instances: [{ id: 1, area_px: 16, centroid_x: 1.5, centroid_y: 1.5, bbox: [0, 0, 4, 4] }],
          object_count: 1,
        }),
      ),
    };

    const browserRunner = new OnnxModelRunner({
      backend: 'browser',
      browserRuntime: mockAdapter,
      wasmPostProcessor,
    });

    activeTask = 'instanseg_2d';
    const isRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, { decoderTask: 'instanseg_2d' }),
      modelBytes,
      task: 'instanseg_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
      instansegParams: { seed_threshold: 0.6, cluster_threshold: 0.5, sigma_is_log: false },
    });
    expect(isRes.objectCount).toBe(1);
    expect(isRes.instanseg?.instances).toHaveLength(1);
    expect(isRes.instanseg?.cell_object_count).toBe(1);

    activeTask = 'spotiflow_2d';
    const sfRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, { decoderTask: 'spotiflow_2d' }),
      modelBytes,
      task: 'spotiflow_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
      spotiflowParams: { prob_thresh: 0.5, min_distance_px: 2 },
    });
    expect(sfRes.spots).toHaveLength(1);

    activeTask = 'image_to_image_2d';
    const i2iRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, { decoderTask: 'image_to_image_2d' }),
      modelBytes,
      task: 'image_to_image_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
      imageToImageParams: { clip_min: 0, clip_max: 0.5 },
    });
    expect(i2iRes.restoredPlane?.[0]).toBeCloseTo(0.5, 4);

    activeTask = 'boundary_watershed_2d';
    const bwRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, { decoderTask: 'boundary_watershed_2d' }),
      modelBytes,
      task: 'boundary_watershed_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
      boundaryWatershedParams: { fg_thresh: 0.5, min_area_px: 4 },
    });
    expect(bwRes.boundaryWatershed?.instances).toHaveLength(1);

    // 3. New 2D specialist tasks: gel_bands_2d, scratch_wound_2d, virtual_stain_2d
    const gelRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, {
        id: 'pixelogy-gel-bands-2d',
        decoderTask: 'gel_bands_2d',
      }),
      modelBytes,
      task: 'gel_bands_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
    });
    expect(gelRes.task).toBe('gel_bands_2d');
    expect(gelRes.objectCount).toBe(1);

    activeTask = 'image_to_image_2d';
    const scratchRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, {
        id: 'pixelogy-scratch-2d',
        decoderTask: 'scratch_wound_2d',
      }),
      modelBytes,
      task: 'scratch_wound_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
    });
    expect(scratchRes.task).toBe('scratch_wound_2d');
    expect(scratchRes.restoredPlane).toBeInstanceOf(Float32Array);

    const vdapiRes = await browserRunner.runSegmentation({
      manifest: makeManifestForBytes(modelBytes, {
        id: 'pixelogy-virtual-dapi-2d',
        decoderTask: 'virtual_stain_2d',
      }),
      modelBytes,
      task: 'virtual_stain_2d',
      inputNchw: new Float32Array(16),
      shape: [1, 1, 4, 4],
    });
    expect(vdapiRes.task).toBe('virtual_stain_2d');
    expect(vdapiRes.restoredPlane).toBeInstanceOf(Float32Array);
  });

  it('dispatches runVolume3d, encodeSam2Plane, and predictSam2Prompt across both browser ORT and Desktop IPC', async () => {
    const modelBytes = new Uint8Array([0x08, 0x07, 0x12, 0x08, 0x33, 0x64, 0x73, 0x61, 0x6d, 0x32, 0x01, 0x02]);
    const modelSha = sha256Hex(modelBytes);
    const vol3dManifest = makeManifestForBytes(modelBytes, {
      id: 'pixelogy-nuclei-3d',
      tier: 'tier_b_gpu_ort',
      runtime: 'ort_dynamic_gpu',
      decoderTask: 'nuclei_3d_boundary_offset',
      spdxId: 'MIT',
    });
    const sam2Manifest = makeManifestForBytes(modelBytes, {
      id: 'meta-sam2-hvit-tiny-onnx',
      tier: 'tier_b_gpu_ort',
      runtime: 'webgpu_ort',
      decoderTask: 'microsam_mask',
      spdxId: 'Apache-2.0',
    });

    // Browser runtime test
    let sessionKind: 'vol3d' | 'sam2_enc' | 'sam2_dec' = 'vol3d';
    const browserAdapter = {
      createSession: async () => ({
        executionProvider: 'webgpu',
        session: {
          inputNames:
            sessionKind === 'sam2_dec' ? ['image_embed', 'point_coords', 'point_labels'] : ['input'],
          outputNames:
            sessionKind === 'sam2_dec' ? ['masks', 'iou_predictions'] : ['output'],
          run: async (): Promise<Record<string, BrowserOnnxTensor>> => {
            if (sessionKind === 'vol3d') {
              return {
                output: { data: new Float32Array(5 * 2 * 4 * 4).fill(0.8), dims: [1, 5, 2, 4, 4] },
              };
            }
            if (sessionKind === 'sam2_enc') {
              return {
                output: { data: new Float32Array(8 * 4 * 4).fill(0.25), dims: [1, 8, 4, 4] },
              };
            }
            return {
              masks: { data: new Float32Array(2 * 4 * 4).fill(2.5), dims: [1, 2, 4, 4] },
              iou_predictions: { data: new Float32Array([0.65, 0.94]), dims: [1, 2] },
            };
          },
        },
      }),
    };

    const wasmPostProcessor: WasmOnnxPostProcessor = {
      decode_stardist_2d_json: vi.fn(),
      decode_microsam_mask_json: vi.fn(),
      decode_nuclei_3d_boundary_offset_json: vi.fn(() =>
        JSON.stringify({
          depth: 2,
          height: 4,
          width: 4,
          voxel_size_um: [0.5, 0.5, 1.0],
          labels: new Array(32).fill(1),
          instances: [
            {
              id: 1,
              voxel_count: 32,
              volume_um3: 8.0,
              centroid_zyx_vox: [0.5, 1.5, 1.5],
              centroid_zyx_um: [0.5, 0.75, 0.75],
              bbox_zyx: [0, 0, 0, 2, 4, 4],
              mean_fg_prob: 0.9,
            },
          ],
          object_count: 1,
        }),
      ),
      decode_sam2_prompt_json: vi.fn(() =>
        JSON.stringify({
          width: 8,
          height: 8,
          selected_mask_index: 1,
          selected_iou: 0.94,
          mask: new Array(64).fill(1),
          area_px: 64,
          centroid_x: 3.5,
          centroid_y: 3.5,
          bbox: [0, 0, 8, 8],
          contours: [
            [
              [0, 0],
              [8, 0],
              [8, 8],
              [0, 8],
            ],
          ],
        }),
      ),
    };

    const browserRunner = new OnnxModelRunner({
      backend: 'browser',
      browserRuntime: browserAdapter,
      wasmPostProcessor,
    });

    sessionKind = 'vol3d';
    const v3d = await browserRunner.runVolume3d({
      manifest: vol3dManifest,
      modelBytes,
      task: 'nuclei_3d_boundary_offset',
      inputNcdhw: new Float32Array(2 * 4 * 4).fill(0.5),
      shape: [1, 1, 2, 4, 4],
      voxelSizeUm: [0.5, 0.5, 1.0],
    });
    expect(v3d.objectCount).toBe(1);
    expect(v3d.labels).toBeInstanceOf(Uint32Array);
    expect(v3d.nuclei3d?.instances[0]?.volume_um3).toBe(8.0);
    expect(v3d.provenance.executionProvider).toBe('webgpu');

    sessionKind = 'sam2_enc';
    const encoded = await browserRunner.encodeSam2Plane({
      manifest: sam2Manifest,
      encoderModelBytes: modelBytes,
      inputNchw: new Float32Array(3 * 8 * 8).fill(0.5),
      shape: [1, 3, 8, 8],
    });
    expect(encoded.embeddingDims).toEqual([1, 8, 4, 4]);
    expect(encoded.imageHeight).toBe(8);
    expect(encoded.imageWidth).toBe(8);

    sessionKind = 'sam2_dec';
    const pred = await browserRunner.predictSam2Prompt({
      manifest: sam2Manifest,
      decoderModelBytes: modelBytes,
      encodedPlane: encoded,
      points: [{ x: 4, y: 4, positive: true }],
    });
    expect(pred.selectedMaskIndex).toBe(1);
    expect(pred.selectedIou).toBeCloseTo(0.94, 4);
    expect(pred.mask).toBeInstanceOf(Uint8Array);
    expect(pred.labels).toBeInstanceOf(Uint32Array);
    expect(pred.contours).toHaveLength(1);

    // Desktop IPC test for runVolume3d + encodeSam2Plane + predictSam2Prompt
    const desktopInvoker = vi.fn<DesktopOnnxInvoker>(async (cmd) => {
      if (cmd === 'run_onnx_volume_3d') {
        return {
          runtime: 'ort-dynamic-gpu',
          verified: { model_id: vol3dManifest.id, spdx_id: 'MIT', sha256: modelSha, byte_len: modelBytes.length },
          depth: 2,
          height: 4,
          width: 4,
          object_count: 1,
          labels: new Array(32).fill(1),
        };
      }
      if (cmd === 'encode_sam2_plane') {
        return {
          runtime: 'ort-dynamic-gpu',
          verified: { model_id: sam2Manifest.id, spdx_id: 'Apache-2.0', sha256: modelSha, byte_len: modelBytes.length },
          embedding_id: 'emb_desktop_01',
          image_height: 8,
          image_width: 8,
          image_embedding: new Array(16).fill(0.1),
          embedding_dims: [1, 4, 2, 2],
        };
      }
      if (cmd === 'predict_sam2_prompt') {
        return {
          runtime: 'ort-dynamic-gpu',
          verified: { model_id: sam2Manifest.id, spdx_id: 'Apache-2.0', sha256: modelSha, byte_len: modelBytes.length },
          width: 8,
          height: 8,
          selected_mask_index: 0,
          selected_iou: 0.91,
          mask: new Array(64).fill(1),
          area_px: 64,
          centroid_x: 3.5,
          centroid_y: 3.5,
          bbox: [0, 0, 8, 8],
          contours: [],
        };
      }
      throw new Error(`Unexpected IPC command: ${cmd}`);
    });

    const desktopRunner = new OnnxModelRunner({ backend: 'desktop', desktopInvoker });
    const dVol = await desktopRunner.runVolume3d({
      manifest: vol3dManifest,
      task: 'nuclei_3d_boundary_offset',
      inputNcdhw: new Float32Array(2 * 4 * 4).fill(0.5),
      shape: [1, 1, 2, 4, 4],
    });
    expect(dVol.objectCount).toBe(1);
    expect(dVol.provenance.modelSha256).toBe(modelSha);

    const dEnc = await desktopRunner.encodeSam2Plane({
      manifest: sam2Manifest,
      inputNchw: new Float32Array(3 * 8 * 8),
      shape: [1, 3, 8, 8],
    });
    expect(dEnc.embeddingId).toBe('emb_desktop_01');

    const dPred = await desktopRunner.predictSam2Prompt({
      manifest: sam2Manifest,
      encodedPlane: dEnc,
      points: [{ x: 3, y: 3, positive: true }],
    });
    expect(dPred.areaPx).toBe(64);
    expect(dPred.selectedIou).toBeCloseTo(0.91, 4);
  });
});
