import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { PixelogyMcpServer } from '../src/index.js';

const tempDirs: string[] = [];

function makeTempHome(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-mcp-models-test-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('@pixelogy/mcp-server BYO-ONNX model catalog, inspection & hardened provenance firewall', () => {
  it('lists all 22 cleared models with tier, runtime, decoderTask, exportRecipe, and runtimeReadiness', async () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempHome() });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as {
        isError?: boolean;
        structuredContent: Record<string, unknown>;
      };
    };

    const allRes = await callTool('pixelogy_models_list', {});
    expect(allRes.isError).toBeUndefined();
    expect(allRes.structuredContent.count).toBe(22);
    expect(allRes.structuredContent.allLicenseCleared).toBe(true);
    expect(allRes.structuredContent.zeroBundledWeights).toBe(true);
    expect(allRes.structuredContent.pixelDataEmitted).toBe(false);

    const models = allRes.structuredContent.models as Array<{
      id: string;
      tier: string;
      runtime: string;
      decoderTask: string;
      exportRecipe: string;
      downloadUrl?: string;
      expectedSha256: string | null;
      requiresUserWeights?: boolean;
      licenseValidation: { valid: boolean };
    }>;
    expect(models).toHaveLength(22);
    expect(models.every((m) => m.licenseValidation.valid)).toBe(true);
    expect(models.every((m) => Boolean(m.tier && m.runtime && m.decoderTask && m.exportRecipe))).toBe(true);
    const hosted = models.filter((m) => m.requiresUserWeights === false);
    expect(hosted).toHaveLength(16);
    for (const m of hosted) {
      expect(m.downloadUrl).toContain('/resolve/9a3455f9e03124e1d53ecef528d6839fa35ae121/v1/');
      expect(m.downloadUrl).not.toContain('/resolve/main/');
      expect(m.expectedSha256).toMatch(/^[0-9a-f]{64}$/);
    }

    const readiness = allRes.structuredContent.runtimeReadiness as {
      defaultTierARuntime: string;
      runtimes: Array<{ id: string; tier: string; optIn: boolean }>;
    };
    expect(readiness.defaultTierARuntime).toBe('tract_onnx_cpu');
    expect(readiness.runtimes.some((r) => r.id === 'tract_onnx_cpu' && !r.optIn)).toBe(true);
    expect(readiness.runtimes.some((r) => r.id === 'webgpu_ort' && r.optIn)).toBe(true);
    expect(readiness.runtimes.some((r) => r.id === 'ort_dynamic_gpu' && r.optIn)).toBe(true);

    // Filter Tier A (16) and Tier B (6)
    const tierA = await callTool('pixelogy_models_list', { tier: 'tier_a' });
    expect(tierA.structuredContent.count).toBe(16);
    const tierB = await callTool('pixelogy_models_list', { tier: 'tier_b' });
    expect(tierB.structuredContent.count).toBe(6);

    // Filter by decoderTask
    const spotiflow = await callTool('pixelogy_models_list', { task: 'spotiflow_2d' });
    expect(spotiflow.structuredContent.count).toBe(2);
  });

  it('inspects catalog templates, resolves legacy aliases, and hard-blocks forbidden provenance/licenses in user manifests', async () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempHome() });

    const callTool = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as {
        isError?: boolean;
        structuredContent: Record<string, unknown>;
      };
    };

    const aliasRes = await callTool('pixelogy_models_inspect', {
      modelId: 'microsam-vit-b-encoder-onnx',
    });
    expect(aliasRes.isError).toBeUndefined();
    expect(aliasRes.structuredContent.resolvedFromAlias).toBe('microsam-vit-b-encoder-onnx');
    const aliasModel = aliasRes.structuredContent.model as {
      id: string;
      tier: string;
      runtime: string;
      decoderTask: string;
      exportRecipe: string;
    };
    expect(aliasModel.id).toBe('meta-sam2-hvit-tiny-onnx');
    expect(aliasModel.tier).toBe('tier_b_gpu_ort');
    expect(aliasModel.runtime).toBe('webgpu_ort');
    expect(aliasModel.decoderTask).toBe('microsam_mask');
    expect(aliasModel.exportRecipe).toContain('docs/BYO_ONNX_EXPORT_GUIDE.md');

    const validSha = crypto.createHash('sha256').update('mcp-clean-onnx').digest('hex');
    const cleanManifest = {
      id: 'custom-clean-model-onnx',
      name: 'Clean Custom Model',
      version: '1.0.0',
      license: 'Apache License 2.0',
      spdxId: 'Apache-2.0',
      commercialSafe: true,
      expectedSha256: validSha,
      requiresUserWeights: false,
      sizeMb: 12.0,
      tier: 'tier_a_tract',
      runtime: 'tract_onnx_cpu',
      decoderTask: 'instanseg_2d',
      tasks: ['nuclei_segmentation_fluo'],
      trainingDatasets: ['DSB 2018 (CC0)'],
      citation: 'Internal clean benchmark',
      sourceUrl: 'https://example.org/clean-model',
    };

    const okManifestRes = await callTool('pixelogy_models_inspect', { manifest: cleanManifest });
    expect(okManifestRes.isError).toBeUndefined();
    expect((okManifestRes.structuredContent.licenseValidation as { valid: boolean }).valid).toBe(true);

    const blockedTokens: Array<[string, Record<string, unknown>]> = [
      ['deepcell', { trainingDatasets: ['DeepCell v1'] }],
      ['dynamicnuclearnet', { trainingDatasets: ['DynamicNuclearNet'] }],
      ['cellpose', { notes: 'Fine-tuned from Cellpose cyto3' }],
      ['embedseg', { trainingDatasets: ['EmbedSeg'] }],
      ['neurips-cellseg', { trainingDatasets: ['neurips-cellseg'] }],
      ['cc-by-nc-nd', { license: 'CC-BY-NC-ND 4.0' }],
      ['research-use-only', { notes: 'Licensed for research-use-only' }],
      ['laminar-b', { trainingDatasets: ['Laminar-B'] }],
      [
        'synthetic placeholder hash',
        { expectedSha256: '4b9c3e2f7a1d8056c2e4198b0f7d3a5e6c9120ab4f8e7d6c5b4a3928171605f4' },
      ],
    ];

    for (const [label, patch] of blockedTokens) {
      const blocked = await callTool('pixelogy_models_inspect', {
        manifest: { ...cleanManifest, ...patch },
      });
      expect(blocked.isError, `Expected MCP firewall to block ${label}`).toBe(true);
      expect(blocked.structuredContent.code).toBe('MODEL_LICENSE_BLOCKED');
      const validation = blocked.structuredContent.licenseValidation as {
        valid: boolean;
        reasons: string[];
      };
      expect(validation.valid).toBe(false);
      expect(validation.reasons.length).toBeGreaterThan(0);
    }
  });
});
