import { describe, expect, it } from 'vitest';
import { EXIT_CODES, runCli } from '../src/index.js';

describe('pixelogy models CLI subcommand', () => {
  it('lists all 22 license-cleared models (8 first-party MIT + 14 Track B/BYO) with Tier A/B badges, datasets, exportRecipe, and --tier filtering', async () => {
    const jsonRes = await runCli(['models', 'list', '--json']);
    expect(jsonRes.exitCode).toBe(EXIT_CODES.OK);
    expect(jsonRes.envelope.ok).toBe(true);
    const parsed = JSON.parse(jsonRes.stdoutText) as {
      ok: boolean;
      data: {
        count: number;
        allLicenseCleared: boolean;
        models: Array<{
          id: string;
          spdxId: string;
          tier: string;
          runtime: string;
          decoderTask: string;
          exportRecipe: string;
          downloadUrl?: string;
          expectedSha256: string | null;
          requiresUserWeights?: boolean;
          trainingDatasets: string[];
          licenseValidation: { valid: boolean };
        }>;
      };
    };
    expect(parsed.ok).toBe(true);
    expect(parsed.data.allLicenseCleared).toBe(true);
    expect(parsed.data.count).toBe(22);
    expect(parsed.data.models.length).toBe(22);
    expect(parsed.data.models.some((m) => m.id === 'pixelogy-denoise-2d')).toBe(true);
    expect(parsed.data.models.some((m) => m.id === 'stardist-2d-versatile-fluo-onnx')).toBe(true);
    expect(parsed.data.models.some((m) => m.id === 'instanseg-2d-brightfield-nuclei-onnx')).toBe(true);
    expect(parsed.data.models.some((m) => m.id === 'meta-sam2-hvit-tiny-onnx')).toBe(true);
    expect(parsed.data.models.every((m) => m.licenseValidation.valid)).toBe(true);
    const hosted = parsed.data.models.filter((m) => m.requiresUserWeights === false);
    expect(hosted.length).toBe(16);
    for (const m of hosted) {
      expect(m.downloadUrl).toContain(
        '/resolve/9a3455f9e03124e1d53ecef528d6839fa35ae121/v1/',
      );
      expect(m.downloadUrl).not.toContain('/resolve/main/');
      expect(m.expectedSha256).toMatch(/^[0-9a-f]{64}$/);
    }
    expect(
      parsed.data.models.every(
        (m) =>
          m.exportRecipe.includes('scripts/training/') ||
          m.exportRecipe.includes('docs/BYO_ONNX_EXPORT_GUIDE.md'),
      ),
    ).toBe(true);

    // Human mode output: Tier A/B badges, datasets, export recipes, zero em-dashes
    const humanRes = await runCli(['models', 'list']);
    expect(humanRes.exitCode).toBe(EXIT_CODES.OK);
    expect(humanRes.stdoutText).toContain('TIER A: tract-onnx');
    expect(humanRes.stdoutText).toContain('TIER B: GPU/ORT');
    expect(humanRes.stdoutText).toContain('Datasets:');
    expect(humanRes.stdoutText).toContain('Export:');
    expect(humanRes.stdoutText).not.toContain('\u2014');

    // --tier tier_a and --tier tier_b filters
    const tierARes = await runCli(['models', 'list', '--tier', 'tier_a', '--json']);
    expect(tierARes.exitCode).toBe(EXIT_CODES.OK);
    const tierAData = JSON.parse(tierARes.stdoutText).data as {
      count: number;
      tierFilter: string;
      models: Array<{ tier: string }>;
    };
    expect(tierAData.count).toBe(16);
    expect(tierAData.tierFilter).toBe('tier_a_tract');
    expect(tierAData.models.every((m) => m.tier === 'tier_a_tract')).toBe(true);

    const tierBRes = await runCli(['models', 'list', '--tier', 'tier_b', '--json']);
    expect(tierBRes.exitCode).toBe(EXIT_CODES.OK);
    const tierBData = JSON.parse(tierBRes.stdoutText).data as {
      count: number;
      tierFilter: string;
      models: Array<{ tier: string }>;
    };
    expect(tierBData.count).toBe(6);
    expect(tierBData.tierFilter).toBe('tier_b_gpu_ort');
    expect(tierBData.models.every((m) => m.tier === 'tier_b_gpu_ort')).toBe(true);

    const badTier = await runCli(['models', 'list', '--tier', 'tier_z', '--json']);
    expect(badTier.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
  });

  it('inspects verified templates and resolves legacy aliases while rejecting unknown IDs', async () => {
    const inspectDirect = await runCli(['models', 'inspect', 'instanseg-2d-brightfield-nuclei-onnx']);
    expect(inspectDirect.exitCode).toBe(EXIT_CODES.OK);
    expect(inspectDirect.stdoutText).toContain('TIER A: tract-onnx');
    expect(inspectDirect.stdoutText).toContain('Runtime: tract_onnx_cpu');
    expect(inspectDirect.stdoutText).toContain('Decoder Task: instanseg_2d');
    expect(inspectDirect.stdoutText).toContain('Export Recipe:');
    expect(inspectDirect.stdoutText).not.toContain('\u2014');

    const inspectAlias = await runCli(['models', 'inspect', 'microsam-vit-b-encoder-onnx', '--json']);
    expect(inspectAlias.exitCode).toBe(EXIT_CODES.OK);
    const aliasData = JSON.parse(inspectAlias.stdoutText).data as {
      model: { id: string; tier: string; runtime: string; decoderTask: string };
      resolvedFromAlias: string;
      licenseValidation: { valid: boolean };
    };
    expect(aliasData.model.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(aliasData.model.tier).toBe('tier_b_gpu_ort');
    expect(aliasData.model.runtime).toBe('webgpu_ort');
    expect(aliasData.model.decoderTask).toBe('microsam_mask');
    expect(aliasData.resolvedFromAlias).toBe('microsam-vit-b-encoder-onnx');
    expect(aliasData.licenseValidation.valid).toBe(true);

    const badRes = await runCli(['models', 'inspect', 'nonexistent-model', '--json']);
    expect(badRes.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
  });
});
