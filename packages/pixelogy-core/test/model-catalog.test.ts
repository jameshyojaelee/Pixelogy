import { describe, expect, it } from 'vitest';
import {
  ALLOWED_MODEL_SPDX_IDS,
  MODEL_CATALOG,
  MODEL_ZOO_CATEGORIES,
  PIXELOGY_HF_COMMIT_SHA,
  SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
  findCatalogModel,
  getModelCatalogEntry,
  isSafeModelId,
  isSyntheticPlaceholderSha256,
  listClearedModels,
  recommendModelsForDataset,
  sha256Hex,
  validateModelLicense,
  verifyModelBytesSha256,
  type OnnxModelEntry,
} from '../src/index.js';

describe('V3 Opt-In ONNX Model Zoo Catalog & Hardened License Firewall', () => {
  it('ships 22 verified commercial-safe models (8 first-party MIT + 8 Track B + 6 BYO templates) with zero bundled weights and zero em-dashes', () => {
    expect(MODEL_CATALOG.length).toBe(22);
    expect(MODEL_ZOO_CATEGORIES).toEqual([
      'all',
      'nuclei',
      'cells',
      'interactive_sam',
      'denoise_virtual',
      'spots_tracking',
      'blots_assays',
    ]);

    const firstParty = MODEL_CATALOG.filter((m) => m.provenanceTier === 'pixelogy_mit_first_party');
    const upstream = MODEL_CATALOG.filter((m) => m.provenanceTier === 'permissive_verified_upstream');
    expect(firstParty.length).toBe(8);
    expect(upstream.length).toBe(14);

    const tierA = MODEL_CATALOG.filter((m) => m.tier === 'tier_a_tract');
    const tierB = MODEL_CATALOG.filter((m) => m.tier === 'tier_b_gpu_ort');
    expect(tierA.length).toBe(16);
    expect(tierB.length).toBe(6);

    const pinnedBase = `https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/${PIXELOGY_HF_COMMIT_SHA}/v1`;
    expect(PIXELOGY_HF_COMMIT_SHA).toBe('9a3455f9e03124e1d53ecef528d6839fa35ae121');

    const firstPartyIds = [
      'pixelogy-nuclei-2d-fluo',
      'pixelogy-nuclei-2d-brightfield',
      'pixelogy-nuclei-3d',
      'pixelogy-cells-2d-dual',
      'pixelogy-scratch-2d',
      'pixelogy-virtual-dapi-2d',
      'pixelogy-gel-bands-2d',
      'pixelogy-denoise-2d',
    ];
    for (const id of firstPartyIds) {
      const m = findCatalogModel(id);
      expect(m, `Missing first-party MIT model ${id}`).toBeDefined();
      expect(m?.spdxId).toBe('MIT');
      expect(m?.provenanceTier).toBe('pixelogy_mit_first_party');
      expect(m?.requiresUserWeights).toBe(false);
      expect(m?.expectedSha256).toMatch(/^[0-9a-f]{64}$/);
      expect(isSyntheticPlaceholderSha256(m!.expectedSha256!)).toBe(false);
      expect(m?.downloadUrl).toBe(`${pinnedBase}/${id}/model.onnx`);
      expect(m?.manifestUrl).toBe(`${pinnedBase}/${id}/manifest.json`);
      expect(m?.previewBeforeUrl).toBe(`${pinnedBase}/${id}/preview_before.png`);
      expect(m?.previewAfterUrl).toBe(`${pinnedBase}/${id}/preview_after.png`);
      expect(m?.downloadUrl).not.toContain('/resolve/main/');
      expect(m?.manifestUrl).not.toContain('/resolve/main/');
      expect(m?.fp16DownloadUrl).toBe(`${pinnedBase}/${id}/model_fp16.onnx`);
      expect(m?.fp16Sha256).toMatch(/^[0-9a-f]{64}$/);
      expect((m?.estimatedRamMb ?? 0) > 0).toBe(true);
      expect((m?.recommendedModalities?.length ?? 0) > 0).toBe(true);
    }

    const trackBIds = [
      'meta-sam2-hvit-tiny-onnx',
      'spotiflow-2d-synth-complex-onnx',
      'spotiflow-2d-hybiss-onnx',
      'spotiflow-3d-synth-onnx',
      'stardist-2d-versatile-fluo-onnx',
      'instanseg-2d-brightfield-nuclei-onnx',
      'instanseg-2d-single-channel-nuclei-onnx',
      'cellseg3d-wnet3d-onnx',
    ];
    for (const id of trackBIds) {
      const m = findCatalogModel(id);
      expect(m, `Missing Track B model ${id}`).toBeDefined();
      expect(m?.provenanceTier).toBe('permissive_verified_upstream');
      expect(m?.requiresUserWeights).toBe(false);
      expect(m?.expectedSha256).toMatch(/^[0-9a-f]{64}$/);
      expect(isSyntheticPlaceholderSha256(m!.expectedSha256!)).toBe(false);
      expect(m?.manifestUrl).toBe(`${pinnedBase}/${id}/manifest.json`);
      expect(m?.downloadUrl).not.toContain('/resolve/main/');
      if (id === 'meta-sam2-hvit-tiny-onnx') {
        expect(m?.downloadUrl).toBe(`${pinnedBase}/${id}/sam2.1_hiera_tiny_encoder.onnx`);
        expect(m?.decoderUrl).toBe(`${pinnedBase}/${id}/sam2.1_hiera_tiny_decoder.onnx`);
        expect(m?.decoderSha256).toMatch(/^[0-9a-f]{64}$/);
        expect(isSyntheticPlaceholderSha256(m!.decoderSha256!)).toBe(false);
      } else {
        expect(m?.downloadUrl).toBe(`${pinnedBase}/${id}/model.onnx`);
      }
    }

    const hostedIds = new Set([...firstPartyIds, ...trackBIds]);
    expect(hostedIds.size).toBe(16);

    const byoTemplateIds = [
      'instanseg-2d-multiplex-if-cells-onnx',
      'careamics-n2v2-2d-denoise-onnx',
      'panseg-2d-confocal-boundary-onnx',
      'nnunet-v2-2d-byo-onnx',
      'panseg-3d-confocal-onnx',
      'trackastra-byo-clean-onnx',
    ];
    for (const id of byoTemplateIds) {
      const m = findCatalogModel(id);
      expect(m, `Missing BYO template ${id}`).toBeDefined();
      expect(getModelCatalogEntry(id)?.id).toBe(id);
      expect(m?.requiresUserWeights).toBe(true);
      expect(m?.expectedSha256).toBeNull();
      expect(m?.downloadUrl).toBeUndefined();
    }

    // Legacy alias compatibility without polluting MODEL_CATALOG
    expect(findCatalogModel('microsam-vit-b-encoder-onnx')?.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(getModelCatalogEntry('microsam-vit-b-encoder-onnx')?.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(MODEL_CATALOG.some((m) => m.id === 'microsam-vit-b-encoder-onnx')).toBe(false);

    for (const entry of MODEL_CATALOG) {
      const check = validateModelLicense(entry, { allowTemplateDigest: true });
      expect(check.valid, `${entry.id} failed validation: ${check.reasons.join('; ')}`).toBe(true);
      expect(validateModelLicense(entry).valid).toBe(true);

      const isHosted = hostedIds.has(entry.id);
      if (isHosted) {
        // Hosted packs have concrete pinned SHA-256 digests and pass strict validation
        expect(validateModelLicense(entry, { allowTemplateDigest: false }).valid).toBe(true);
        expect(entry.expectedSha256).toMatch(/^[0-9a-f]{64}$/);
        expect(entry.requiresUserWeights).toBe(false);
        expect(entry.downloadUrl).toContain(`/resolve/${PIXELOGY_HF_COMMIT_SHA}/v1/`);
        expect(entry.downloadUrl).not.toContain('/resolve/main/');
      } else {
        // Enforcing concrete SHA-256 rejects unpinned BYO templates
        expect(validateModelLicense(entry, { allowTemplateDigest: false }).valid).toBe(false);
        expect(entry.expectedSha256).toBeNull();
        expect(entry.requiresUserWeights).toBe(true);
      }

      expect(ALLOWED_MODEL_SPDX_IDS.has(entry.spdxId)).toBe(true);
      expect(entry.commercialSafe).toBe(true);
      expect(entry.tier).toMatch(/^tier_(a_tract|b_gpu_ort)$/);
      expect(entry.runtime).toMatch(/^(tract_onnx_cpu|webgpu_ort|ort_dynamic_gpu)$/);
      expect(entry.decoderTask).toBeTruthy();
      expect(entry.sourceUrl).not.toContain('/releases');
      expect(entry.notes).toMatch(/0 bundled weights/i);
      expect(entry.notes).toMatch(/license-metadata lint/i);
      expect(typeof entry.supports2d).toBe('boolean');
      expect(typeof entry.supports3d).toBe('boolean');
      expect((entry.estimatedRamMb ?? 0) > 0).toBe(true);

      // Zero em-dashes in user-facing descriptions/notes
      const textFields = [
        entry.name,
        entry.license,
        entry.citation,
        entry.notes ?? '',
        entry.exportRecipe ?? '',
        ...entry.trainingDatasets,
      ].join(' ');
      expect(textFields, `${entry.id} contains em-dash`).not.toContain('\u2014');
    }

    const denoise2d = findCatalogModel('pixelogy-denoise-2d');
    expect(denoise2d?.sizeMb).toBe(5.44);
    expect(denoise2d?.decoderTask).toBe('image_to_image_2d');

    expect(listClearedModels().length).toBe(22);
    expect(listClearedModels('tier_a_tract').length).toBe(16);
    expect(listClearedModels('tier_b_gpu_ort').length).toBe(6);
  });

  it('recommends modality-matched models across 2D/3D fluorescence, brightfield, phase, blots, smFISH, and EM', () => {
    const fluo2d = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      channelCount: 1,
    });
    expect(fluo2d.length).toBeGreaterThan(0);
    expect(fluo2d[0]?.id).toBe('pixelogy-nuclei-2d-fluo');
    expect(fluo2d.every((m) => m.supports2d !== false)).toBe(true);

    const dualFluo = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      channelCount: 2,
    });
    expect(dualFluo[0]?.id).toBe('pixelogy-cells-2d-dual');

    const he = recommendModelsForDataset({
      is3d: false,
      isRgb: true,
      isBrightfield: true,
      mode: 'brightfield_he',
      channelCount: 3,
    });
    expect(he[0]?.id).toBe('pixelogy-nuclei-2d-brightfield');
    expect(he.some((m) => m.id === 'pixelogy-virtual-dapi-2d')).toBe(true);
    expect(he.some((m) => m.id === 'instanseg-2d-brightfield-nuclei-onnx')).toBe(true);

    const fluo3d = recommendModelsForDataset({
      is3d: true,
      isRgb: false,
      isBrightfield: false,
      channelCount: 1,
    });
    expect(fluo3d.length).toBeGreaterThan(0);
    expect(fluo3d[0]?.id).toBe('pixelogy-nuclei-3d');
    expect(fluo3d.every((m) => m.supports3d === true)).toBe(true);

    const phase = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      mode: 'phase_contrast',
    });
    expect(phase[0]?.id).toBe('pixelogy-scratch-2d');

    const blot = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      mode: 'blot_gel',
    });
    expect(blot[0]?.id).toBe('pixelogy-gel-bands-2d');

    const smfish2d = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      mode: 'smfish',
    });
    expect(smfish2d[0]?.id).toBe('spotiflow-2d-synth-complex-onnx');
    expect(smfish2d.some((m) => m.id === 'spotiflow-2d-hybiss-onnx')).toBe(true);

    const smfish3d = recommendModelsForDataset({
      is3d: true,
      isRgb: false,
      isBrightfield: false,
      mode: 'smfish',
    });
    expect(smfish3d[0]?.id).toBe('spotiflow-3d-synth-onnx');

    const em = recommendModelsForDataset({
      is3d: false,
      isRgb: false,
      isBrightfield: false,
      mode: 'em',
    });
    expect(em.some((m) => m.id === 'nnunet-v2-2d-byo-onnx')).toBe(true);
    expect(em.some((m) => m.id === 'careamics-n2v2-2d-denoise-onnx')).toBe(true);
  });

  it('hard-rejects copyleft licenses, NC/RUO restrictions, all restricted datasets, synthetic hashes, and unsafe IDs', () => {
    const validSha = sha256Hex('valid-user-supplied-onnx-model-bytes');
    const base: OnnxModelEntry = {
      ...MODEL_CATALOG[0]!,
      expectedSha256: validSha,
      requiresUserWeights: false,
    };
    expect(validateModelLicense(base).valid).toBe(true);

    const blockedCases: Array<[string, Partial<OnnxModelEntry>]> = [
      ['GPL-3.0', { spdxId: 'GPL-3.0-only', license: 'GNU General Public License v3.0' }],
      ['gpl_v3 underscore bypass', { notes: 'Exported under gpl_v3 terms' }],
      ['gplv3 compact bypass', { notes: 'Converted from gplv3 weights' }],
      ['lgplv2.1 compact bypass', { license: 'lgplv2.1' }],
      ['agplv3 compact bypass', { notes: 'Derived from agplv3 pipeline' }],
      ['GNU General Public License prose', { notes: 'Released under GNU General Public License' }],
      ['LGPL-2.1', { spdxId: 'LGPL-2.1-only', license: 'LGPL 2.1' }],
      ['CC-BY-NC-4.0', { spdxId: 'CC-BY-NC-4.0', license: 'Creative Commons Non-Commercial' }],
      ['CC BY-NC 4.0 spaced', { notes: 'Weights licensed CC BY-NC 4.0' }],
      ['CC-BY-NC-ND hyphenated', { notes: 'Dataset licensed under CC-BY-NC-ND 4.0' }],
      ['CC BY-NC-ND spaced', { license: 'CC BY-NC-ND 4.0' }],
      ['CC-BY-SA', { notes: 'Fine-tuned under CC-BY-SA 4.0' }],
      ['Commons Clause', { license: 'Apache-2.0 with Commons Clause' }],
      ['noncommercial single word', { notes: 'Restricted to noncommercial research' }],
      ['academic-only', { notes: 'academic-only usage permitted' }],
      ['research-use-only hyphenated', { notes: 'Weights restricted to research-use-only' }],
      ['research use only spaced', { license: 'MIT (research use only)' }],
      ['commercialSafe=false', { commercialSafe: false }],
      ['TissueNet dataset', { trainingDatasets: ['TissueNet v1.1'] }],
      ['tissuenet_v1 underscore bypass', { trainingDatasets: ['tissuenet_v1'] }],
      ['MoNuSeg dataset', { trainingDatasets: ['MoNuSeg 2018'] }],
      ['monuseg_2018 underscore bypass', { trainingDatasets: ['monuseg_2018'] }],
      ['PanNuke dataset', { notes: 'Fine-tuned on PanNuke pathology tiles' }],
      ['pannuke2020 digit bypass', { trainingDatasets: ['pannuke2020'] }],
      ['LIVECell dataset', { trainingDatasets: ['LIVECell phase contrast'] }],
      ['livecell_train underscore bypass', { trainingDatasets: ['livecell_train'] }],
      ['DeepCell dataset/weights', { trainingDatasets: ['DeepCell Mesmer'] }],
      ['deepcell_v1 underscore bypass', { notes: 'Exported from deepcell_v1' }],
      ['DynamicNuclearNet dataset', { trainingDatasets: ['DynamicNuclearNet v1.0'] }],
      ['dynamicnuclearnet_2022 bypass', { notes: 'Pretrained on dynamicnuclearnet_2022' }],
      ['Cellpose weights', { notes: 'Exported from Cellpose cyto3' }],
      ['cellpose3 digit bypass', { trainingDatasets: ['cellpose3 benchmark'] }],
      ['EmbedSeg weights', { trainingDatasets: ['EmbedSeg 2D'] }],
      ['embedseg_v2 underscore bypass', { notes: 'Derived from embedseg_v2' }],
      ['neurips-cellseg hyphenated', { trainingDatasets: ['neurips-cellseg 2022'] }],
      ['neurips_cellseg underscored', { trainingDatasets: ['neurips_cellseg'] }],
      ['neurips cellseg spaced', { notes: 'Trained on NeurIPS CellSeg challenge data' }],
      ['laminar-b hyphenated', { trainingDatasets: ['Laminar-B benchmark'] }],
      ['laminar_b underscored', { notes: 'Evaluated and trained on laminar_b' }],
      ['mesmer alias', { trainingDatasets: ['Mesmer multiplex'] }],
      ['cyto2 alias', { notes: 'Exported from cyto2 checkpoint' }],
      ['cyto3 alias', { notes: 'Exported from cyto3 checkpoint' }],
      ['cpsam alias', { trainingDatasets: ['cpsam fine-tune'] }],
      ['consep alias', { trainingDatasets: ['CoNSeP pathology'] }],
      ['cpm17 alias', { trainingDatasets: ['CPM17 nuclei'] }],
      ['lizard alias', { trainingDatasets: ['Lizard colon histology'] }],
      ['by-nc shorthand', { license: 'Licensed BY-NC 4.0' }],
      ['by-sa shorthand', { license: 'Licensed BY-SA 4.0' }],
      ['sharealike token', { notes: 'Requires ShareAlike redistribution' }],
      ['copyleft token', { notes: 'Strong copyleft weights' }],
      ['all rights reserved', { notes: 'All Rights Reserved by author' }],
      ['tasks audit field', { tasks: ['cellpose_segmentation' as unknown as OnnxModelEntry['tasks'][number]] }],
      ['Unicode zero-width bypass', { notes: 'Trained on Cell\u200Bpose weights' }],
      ['Unicode fullwidth bypass', { notes: 'Released under \uFF27\uFF30\uFF2C-3.0' }],
      ['Unicode dash bypass', { notes: 'Licensed CC\u2013BY\u2014NC 4.0' }],
      ['citation audit field', { citation: 'Trained on TissueNet_v1 benchmark' }],
      ['sourceUrl audit field', { sourceUrl: 'https://example.org/models/monuseg_2018' }],
      ['non-HTTPS downloadUrl', { downloadUrl: 'http://insecure.example/model.onnx' }],
      ['invalid SHA-256', { expectedSha256: 'not-a-valid-sha256' }],
      ['null SHA-256 without requiresUserWeights', { expectedSha256: null, requiresUserWeights: false }],
      ['non-HTTPS URL', { sourceUrl: 'http://insecure.example/model.onnx' }],
      ['path traversal ID ..', { id: '../escape' }],
      ['slash ID', { id: 'dir/model' }],
      ['backslash ID', { id: 'dir\\model' }],
      ['leading dot ID', { id: '.hidden-model' }],
      ...SYNTHETIC_PLACEHOLDER_MODEL_SHA256S.map(
        (placeholder, i): [string, Partial<OnnxModelEntry>] => [
          `synthetic placeholder hash #${i + 1}`,
          { expectedSha256: placeholder },
        ],
      ),
    ];

    for (const [label, patch] of blockedCases) {
      const res = validateModelLicense({ ...base, ...patch });
      expect(res.valid, `Expected ${label} to be rejected`).toBe(false);
      expect(res.reasons.length).toBeGreaterThan(0);
    }

    expect(isSafeModelId('stardist-2d_v1.0')).toBe(true);
    expect(isSafeModelId('../bad')).toBe(false);
    expect(isSafeModelId('.leading')).toBe(false);
    expect(isSafeModelId('a/b')).toBe(false);
    expect(isSafeModelId('a\\b')).toBe(false);
  });

  it('verifies downloaded ONNX model bytes against expected SHA-256 digest and rejects null/placeholder digests', async () => {
    const payload = new Uint8Array([0x08, 0x07, 0x12, 0x08, 0x50, 0x69, 0x78, 0x65, 0x6c, 0x6f, 0x67, 0x79]);
    const expected = sha256Hex(payload);

    const ok = await verifyModelBytesSha256(payload, expected.toUpperCase());
    expect(ok.valid).toBe(true);
    expect(ok.actualSha256).toBe(expected);

    const tampered = new Uint8Array(payload);
    tampered[0] = (tampered[0] ?? 0) ^ 0xff;
    const bad = await verifyModelBytesSha256(tampered, expected);
    expect(bad.valid).toBe(false);
    expect(bad.actualSha256).not.toBe(expected);

    const unpinned = await verifyModelBytesSha256(payload, null);
    expect(unpinned.valid).toBe(false);

    for (const placeholder of SYNTHETIC_PLACEHOLDER_MODEL_SHA256S) {
      const ph = await verifyModelBytesSha256(payload, placeholder);
      expect(ph.valid).toBe(false);
    }
  });
});
