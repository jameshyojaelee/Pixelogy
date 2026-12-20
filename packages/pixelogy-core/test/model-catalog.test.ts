import { describe, expect, it } from 'vitest';
import {
  ALLOWED_MODEL_SPDX_IDS,
  MODEL_CATALOG,
  SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
  findCatalogModel,
  getModelCatalogEntry,
  isSafeModelId,
  listClearedModels,
  sha256Hex,
  validateModelLicense,
  verifyModelBytesSha256,
  type OnnxModelEntry,
} from '../src/index.js';

describe('V2 Opt-In ONNX Model Catalog & Hardened License Firewall', () => {
  it('ships 14 verified commercial-safe BYO-ONNX templates across Tier A (9) and Tier B (5) with zero bundled weights and zero em-dashes', () => {
    expect(MODEL_CATALOG.length).toBe(14);

    const tierA = MODEL_CATALOG.filter((m) => m.tier === 'tier_a_tract');
    const tierB = MODEL_CATALOG.filter((m) => m.tier === 'tier_b_gpu_ort');
    expect(tierA.length).toBe(9);
    expect(tierB.length).toBe(5);

    const expectedIds = [
      // Tier A (built-in pure-Rust tract-onnx)
      'instanseg-2d-brightfield-nuclei-onnx',
      'instanseg-2d-single-channel-nuclei-onnx',
      'instanseg-2d-multiplex-if-cells-onnx',
      'spotiflow-2d-synth-complex-onnx',
      'spotiflow-2d-hybiss-onnx',
      'stardist-2d-versatile-fluo-onnx',
      'careamics-n2v2-2d-denoise-onnx',
      'panseg-2d-confocal-boundary-onnx',
      'nnunet-v2-2d-byo-onnx',
      // Tier B (opt-in GPU / 3D / ViT ORT)
      'meta-sam2-hvit-tiny-onnx',
      'cellseg3d-wnet3d-onnx',
      'spotiflow-3d-synth-onnx',
      'panseg-3d-confocal-onnx',
      'trackastra-byo-clean-onnx',
    ];
    for (const id of expectedIds) {
      expect(findCatalogModel(id), `Missing catalog model ${id}`).toBeDefined();
      expect(getModelCatalogEntry(id)?.id).toBe(id);
    }

    // Legacy alias compatibility without polluting MODEL_CATALOG
    expect(findCatalogModel('microsam-vit-b-encoder-onnx')?.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(getModelCatalogEntry('microsam-vit-b-encoder-onnx')?.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(MODEL_CATALOG.some((m) => m.id === 'microsam-vit-b-encoder-onnx')).toBe(false);

    for (const entry of MODEL_CATALOG) {
      const check = validateModelLicense(entry, { allowTemplateDigest: true });
      expect(check.valid, `${entry.id} failed validation: ${check.reasons.join('; ')}`).toBe(true);
      expect(validateModelLicense(entry).valid).toBe(true);
      // Enforcing concrete SHA-256 rejects unpinned templates
      expect(validateModelLicense(entry, { allowTemplateDigest: false }).valid).toBe(false);

      expect(ALLOWED_MODEL_SPDX_IDS.has(entry.spdxId)).toBe(true);
      expect(entry.commercialSafe).toBe(true);
      expect(entry.expectedSha256).toBeNull();
      expect(entry.requiresUserWeights).toBe(true);
      expect(entry.tier).toMatch(/^tier_(a_tract|b_gpu_ort)$/);
      expect(entry.runtime).toMatch(/^(tract_onnx_cpu|webgpu_ort|ort_dynamic_gpu)$/);
      expect(entry.decoderTask).toBeTruthy();
      expect(entry.exportRecipe).toContain(`python scripts/export_byo_onnx.py --model ${entry.id} --out `);
      expect(entry.exportRecipe).toContain('docs/BYO_ONNX_EXPORT_GUIDE.md');
      expect(entry.sourceUrl).not.toContain('/releases');
      expect(entry.notes).toMatch(/0 bundled weights/i);
      expect(entry.notes).toMatch(/license-metadata lint/i);
      if (entry.tier === 'tier_b_gpu_ort') {
        expect(entry.notes).toMatch(/browser onnxruntime-web/i);
        expect(entry.notes).toMatch(/planned/i);
      }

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

    expect(listClearedModels().length).toBe(14);
    expect(listClearedModels('tier_a_tract').length).toBe(9);
    expect(listClearedModels('tier_b_gpu_ort').length).toBe(5);
  });

  it('hard-rejects copyleft licenses, NC/RUO restrictions, all restricted datasets (including DeepCell/Cellpose/EmbedSeg/NeurIPS-CellSeg/Laminar-B), synthetic hashes, and unsafe IDs', () => {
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
