import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { PixelogyMcpServer } from '../src/index.js';

const tempDirs: string[] = [];

function makeTempHome(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-patho-ai-mcp-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Pathology AI, Spatial Margin Bands, Embeddings/MIL, Registration & Smart Wand MCP Tools', () => {
  it('executes all 6 new MCP tools end-to-end via WASM with zero pixel egress and closed schemas', async () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempHome() });
    const call = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as {
        isError?: boolean;
        content: Array<{ type: string; text?: string }>;
        structuredContent: Record<string, unknown>;
      };
    };

    // Load a deterministic fixture asset
    const loaded = await call('load_fixture', { fixtureId: 'multiplex_12plex_roi_v1' });
    expect(loaded.isError).toBeFalsy();
    const assetId = String(
      (loaded.structuredContent as { asset?: { assetId?: string }; assetId?: string })?.asset
        ?.assetId ?? (loaded.structuredContent as { assetId?: string })?.assetId,
    );
    expect(assetId).toBeTruthy();

    // 1. Tumor-Margin Distance Bands
    const bands = await call('pixelogy_tumor_margin_bands', {
      assetId,
      polygonPx: [
        [20, 20],
        [80, 20],
        [80, 80],
        [20, 80],
      ],
      bandEdges: [-20, 0, 20, 50],
      cells: [
        { x_px: 50, y_px: 50, phenotype: 'Tumor' },
        { x_px: 88, y_px: 50, phenotype: 'CD8_T' },
      ],
    });
    expect(bands.isError).toBeFalsy();
    const bandsContent = bands.structuredContent as {
      pixelDataEmitted: boolean;
      report: { bands: Array<{ total_cells: number }>; ruo_notice: string };
    };
    expect(bandsContent.pixelDataEmitted).toBe(false);
    expect(bandsContent.report.bands.length).toBe(3);
    expect(bandsContent.report.ruo_notice).toContain('Research Use Only');

    // 2. Find Similar Tissue & Embeddings
    const sim = await call('pixelogy_find_similar_tissue', {
      assetId,
      positivePointsPx: [[32, 32]],
      patchSize: 16,
      topK: 8,
      clusters: 3,
    });
    expect(sim.isError).toBeFalsy();
    const simContent = sim.structuredContent as {
      similarity: { topMatches: unknown[] };
      pcaExplainedVarianceRatio: number[];
    };
    expect(simContent.similarity.topMatches.length).toBeGreaterThan(0);
    expect(simContent.pcaExplainedVarianceRatio).toHaveLength(3);

    // 3. Slide-Level Attention-MIL
    const bags = Array.from({ length: 6 }, (_, i) => ({
      slide_id: `s_${i}`,
      label: i % 2,
      patch_embeddings:
        i % 2 === 1
          ? [
              [0.95, 0.05, 0.0, 0.0],
              [0.1, 0.9, 0.0, 0.0],
            ]
          : [
              [0.05, 0.95, 0.0, 0.0],
              [0.1, 0.9, 0.0, 0.0],
            ],
    }));
    const mil = await call('pixelogy_slide_embeddings_mil', {
      bags,
      epochs: 40,
      predictBag: bags[1],
    });
    expect(mil.isError).toBeFalsy();
    const milContent = mil.structuredContent as {
      training: { trainAccuracy: number };
      prediction: { predicted_class: number };
    };
    expect(milContent.training.trainAccuracy).toBeGreaterThanOrEqual(0.8);
    expect(milContent.prediction.predicted_class).toBe(1);

    // 4. Cell Phenotyper with Spatial-Gap Holdout
    const pheno = await call('pixelogy_phenotype_cells', {
      assetId,
      cells: Array.from({ length: 20 }, (_, i) => ({
        cell_id: i + 1,
        x_px: 10 + i * 5,
        y_px: i % 2 === 0 ? 25 : 75,
        label: i < 16 ? (i % 2 === 0 ? 'Tumor' : 'Immune') : null,
      })),
      holdoutMode: 'spatial_block_gap',
      gapPx: 8,
    });
    expect(pheno.isError).toBeFalsy();
    const phenoContent = pheno.structuredContent as {
      validation: { validated: boolean };
      totalPredictions: number;
    };
    expect(phenoContent.validation.validated).toBe(true);
    expect(phenoContent.totalPredictions).toBe(20);

    // 5. Serial-Section Registration (self-alignment sanity check)
    const reg = await call('pixelogy_register_serial_slides', {
      fixedAssetId: assetId,
      movingAssetId: assetId,
      maxRotationDeg: 6,
      enableNonrigid: false,
      polygonsToTransfer: [
        {
          name: 'Tumor_ROI',
          vertices: [
            [20, 20],
            [60, 20],
            [60, 60],
          ],
        },
      ],
    });
    expect(reg.isError).toBeFalsy();
    const regContent = reg.structuredContent as {
      transform: { nccAfterRigid: number };
      transferredPolygons: Array<{ name: string }>;
    };
    expect(regContent.transform.nccAfterRigid).toBeGreaterThan(0.95);
    expect(regContent.transferredPolygons).toHaveLength(1);

    // 6. Edge-Aware Smart Tissue Wand
    const wand = await call('pixelogy_smart_tissue_wand', {
      assetId,
      seedsPx: [[32, 32]],
      tolerance: 2.5,
      edgeWeight: 0.65,
    });
    expect(wand.isError).toBeFalsy();
    const wandContent = wand.structuredContent as { areaPx: number; polygon: unknown[] };
    expect(wandContent.areaPx).toBeGreaterThan(0);
    expect(wandContent.polygon.length).toBeGreaterThanOrEqual(3);

    // Closed-schema enforcement: unknown argument MUST be rejected
    const bad = await call('pixelogy_smart_tissue_wand', {
      assetId,
      seedsPx: [[32, 32]],
      bogusArg: 123,
    });
    expect(bad.isError).toBe(true);

    // Privacy Shield enforcement: includeRawPixels MUST be hard-blocked under metrics_only_redaction
    const metricsServer = new PixelogyMcpServer({
      pixelogyHomeDir: makeTempHome(),
      privacyTier: 'metrics_only_redaction',
    });
    const mLoaded = await metricsServer.handleMessage({
      jsonrpc: '2.0',
      id: 'privacy-load',
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'multiplex_12plex_roi_v1' } },
    });
    const mAssetId = String(
      ((mLoaded!.result as { structuredContent: { assetId?: string } }).structuredContent).assetId,
    );
    const blockedResp = await metricsServer.handleMessage({
      jsonrpc: '2.0',
      id: 'privacy-check',
      method: 'tools/call',
      params: {
        name: 'pixelogy_smart_tissue_wand',
        arguments: { assetId: mAssetId, seedsPx: [[32, 32]], includeRawPixels: true },
      },
    });
    const blocked = blockedResp!.result as {
      isError?: boolean;
      structuredContent: Record<string, unknown>;
    };
    expect(blocked.isError).toBe(true);
    expect(blocked.structuredContent.code).toBe('PRIVACY_PIXEL_REDACTED');
  });
});
