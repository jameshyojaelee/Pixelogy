import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  MCP_SERVER_VERSION,
  PixelogyMcpServer,
  validateStructuredOutputAgainstSchema,
} from '../src/index.js';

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

    // RUO notice parity on registration, smart tissue wand, and top-level tumor margin bands
    expect(bands.structuredContent.ruoNotice).toBe(
      'Research Use Only — Not for Clinical Diagnosis (RUO)',
    );
    expect(reg.structuredContent.ruoNotice).toBe(
      'Research Use Only — Not for Clinical Diagnosis (RUO)',
    );
    expect(wand.structuredContent.ruoNotice).toBe(
      'Research Use Only — Not for Clinical Diagnosis (RUO)',
    );
  });

  it('preserves all Z slices in registerImageFromFile without fabricating dz=dx, enforces .ndpi/.mrxs WSI guards across all 5 Pathology AI tools, and validates outputSchema parity', async () => {
    const home = makeTempHome();
    const server = new PixelogyMcpServer({ pixelogyHomeDir: home, workspaceRoot: home });
    const tools = server.listTools();
    expect(tools).toHaveLength(88);
    const schemaByName = new Map(tools.map((t) => [t.name, t.outputSchema]));

    const call = async (name: string, args: Record<string, unknown>) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: `path-ai-${name}`,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      const res = resp!.result as {
        isError?: boolean;
        content: Array<{ type: string; text?: string }>;
        structuredContent: Record<string, unknown>;
      };
      const schema = schemaByName.get(name)!;
      expect(schema).toBeDefined();
      if (!res.isError) {
        const errs = validateStructuredOutputAgainstSchema(
          res.structuredContent,
          schema as unknown as Record<string, unknown>,
        );
        expect(errs, `outputSchema mismatch on ${name}: ${errs.join('; ')}`).toEqual([]);
      }
      return res;
    };

    // Helper: write a multi-page 16-bit grayscale Classic LE TIFF with optional OME-XML description
    const buildMultipageU16Tiff = (
      width: number,
      height: number,
      slices: Uint16Array[],
      omeXml?: string,
    ): Buffer => {
      const descBytes = omeXml ? Buffer.from(`${omeXml}\0`, 'utf8') : null;
      const parts: Buffer[] = [];
      const header = Buffer.alloc(8);
      header.write('II', 0, 'ascii');
      header.writeUInt16LE(42, 2);
      header.writeUInt32LE(8, 4);
      parts.push(header);
      let cursor = 8;

      for (let z = 0; z < slices.length; z += 1) {
        const hasDesc = z === 0 && descBytes !== null;
        const entryCount = hasDesc ? 10 : 9;
        const ifdBytes = 2 + entryCount * 12 + 4;
        const extraDescBytes = hasDesc && descBytes!.length > 4 ? descBytes!.length : 0;
        const pixelBytesLen = width * height * 2;
        const descOffset = cursor + ifdBytes;
        const pixelOffset = descOffset + extraDescBytes;
        const nextIfdOffset = z + 1 < slices.length ? pixelOffset + pixelBytesLen : 0;

        const ifd = Buffer.alloc(ifdBytes);
        ifd.writeUInt16LE(entryCount, 0);
        let pos = 2;
        const writeShort = (tag: number, val: number) => {
          ifd.writeUInt16LE(tag, pos);
          ifd.writeUInt16LE(3, pos + 2);
          ifd.writeUInt32LE(1, pos + 4);
          ifd.writeUInt16LE(val, pos + 8);
          pos += 12;
        };
        const writeLong = (tag: number, val: number) => {
          ifd.writeUInt16LE(tag, pos);
          ifd.writeUInt16LE(4, pos + 2);
          ifd.writeUInt32LE(1, pos + 4);
          ifd.writeUInt32LE(val, pos + 8);
          pos += 12;
        };

        writeLong(256, width);
        writeLong(257, height);
        writeShort(258, 16);
        writeShort(259, 1);
        writeShort(262, 1);
        if (hasDesc) {
          ifd.writeUInt16LE(270, pos);
          ifd.writeUInt16LE(2, pos + 2);
          ifd.writeUInt32LE(descBytes!.length, pos + 4);
          if (descBytes!.length <= 4) {
            descBytes!.copy(ifd, pos + 8);
          } else {
            ifd.writeUInt32LE(descOffset, pos + 8);
          }
          pos += 12;
        }
        writeLong(273, pixelOffset);
        writeShort(277, 1);
        writeLong(278, height);
        writeLong(279, pixelBytesLen);
        ifd.writeUInt32LE(nextIfdOffset, pos);
        parts.push(ifd);
        if (extraDescBytes > 0) {
          parts.push(descBytes!);
        }
        const pixBuf = Buffer.alloc(pixelBytesLen);
        const plane = slices[z]!;
        for (let i = 0; i < width * height; i += 1) {
          pixBuf.writeUInt16LE(plane[i] ?? 0, i * 2);
        }
        parts.push(pixBuf);
        cursor = pixelOffset + pixelBytesLen;
      }
      return Buffer.concat(parts);
    };

    // 1. 6-slice 3D volume where bright object exists ONLY on z = 2..4 (z = 0 is dark background)
    const w3d = 16;
    const h3d = 16;
    const slices: Uint16Array[] = [];
    for (let z = 0; z < 6; z += 1) {
      const sl = new Uint16Array(w3d * h3d).fill(100);
      if (z >= 2 && z <= 4) {
        for (let y = 4; y <= 11; y += 1) {
          for (let x = 4; x <= 11; x += 1) {
            if ((x - 7.5) ** 2 + (y - 7.5) ** 2 <= 12) {
              sl[y * w3d + x] = 42000;
            }
          }
        }
      }
      slices.push(sl);
    }
    const uncalTiffPath = path.join(home, 'stack_uncal_6z.tif');
    fs.writeFileSync(uncalTiffPath, buildMultipageU16Tiff(w3d, h3d, slices));

    const regUncal = await server.state.registerImageFromFile(uncalTiffPath, home);
    expect(regUncal.asset.depthZ).toBe(6);
    expect(regUncal.asset.zPlanes).toHaveLength(6);
    expect(regUncal.asset.pixelSizeZUm).toBeNull();

    const objUncal = await call('pixelogy_objects_3d', {
      assetId: regUncal.asset.assetId,
      params: { min_voxel_count: 8 },
    });
    expect(objUncal.isError).toBeFalsy();
    expect(objUncal.structuredContent.calibrated).toBe(false);
    expect(
      (objUncal.structuredContent.report as { voxel_size_um: unknown }).voxel_size_um,
    ).toBeNull();
    expect(
      (objUncal.structuredContent.report as { object_count: number }).object_count,
    ).toBeGreaterThanOrEqual(1);

    // OME-TIFF with XY only (no PhysicalSizeZ) MUST NOT fabricate dz = dx
    const xyOnlyOme = `<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="${w3d}" SizeY="${h3d}" SizeZ="6" SizeC="1" SizeT="1" PhysicalSizeX="0.325" PhysicalSizeXUnit="µm" PhysicalSizeY="0.325" PhysicalSizeYUnit="µm"/></Image></OME>`;
    const xyOnlyPath = path.join(home, 'stack_xy_only.ome.tif');
    fs.writeFileSync(xyOnlyPath, buildMultipageU16Tiff(w3d, h3d, slices, xyOnlyOme));
    const regXyOnly = await server.state.registerImageFromFile(xyOnlyPath, home);
    expect(regXyOnly.asset.pixelSizeUm).toBeCloseTo(0.325, 6);
    expect(regXyOnly.asset.pixelSizeZUm).toBeNull();
    const objXyOnly = await call('pixelogy_objects_3d', { assetId: regXyOnly.asset.assetId });
    expect(objXyOnly.structuredContent.calibrated).toBe(false);
    expect(
      (objXyOnly.structuredContent.report as { voxel_size_um: unknown }).voxel_size_um,
    ).toBeNull();

    // OME-TIFF with explicit anisotropic PhysicalSizeZ = 0.85 um preserves exact [0.325, 0.325, 0.85]
    const full3dOme = `<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="${w3d}" SizeY="${h3d}" SizeZ="6" SizeC="1" SizeT="1" PhysicalSizeX="0.325" PhysicalSizeXUnit="µm" PhysicalSizeY="0.325" PhysicalSizeYUnit="µm" PhysicalSizeZ="0.85" PhysicalSizeZUnit="µm"/></Image></OME>`;
    const full3dPath = path.join(home, 'stack_cal_3d.ome.tif');
    fs.writeFileSync(full3dPath, buildMultipageU16Tiff(w3d, h3d, slices, full3dOme));
    const regFull3d = await server.state.registerImageFromFile(full3dPath, home);
    expect(regFull3d.asset.depthZ).toBe(6);
    expect(regFull3d.asset.pixelSizeZUm).toBeCloseTo(0.85, 6);
    const objFull3d = await call('pixelogy_objects_3d', { assetId: regFull3d.asset.assetId });
    expect(objFull3d.structuredContent.calibrated).toBe(true);
    expect(
      (objFull3d.structuredContent.report as { voxel_size_um: number[] }).voxel_size_um,
    ).toEqual([0.325, 0.325, 0.85]);

    // 2. WSI heavy-downsample refusal across all 5 asset-loading Pathology AI tools (.ndpi & .mrxs)
    const loadedFix = await call('load_fixture', { fixtureId: 'multiplex_12plex_roi_v1' });
    const baseAssetId = String(
      (loadedFix.structuredContent as { assetId?: string }).assetId,
    );
    const baseAsset = server.state.getAsset(baseAssetId);
    const ndpiDownsampled = {
      ...baseAsset,
      assetId: 'asset_ndpi_ds16',
      name: 'biopsy_overview.ndpi',
      format: 'NDPI',
      metadata: {
        ...baseAsset.metadata,
        'ndpi.decoded_pyramid_level': '3',
        'ndpi.downsample_factor': '16.000000',
        'ndpi.downsampled_fallback': 'true',
      },
    };
    const mrxsDownsampled = {
      ...baseAsset,
      assetId: 'asset_mrxs_ds32',
      name: 'resection_thumbnail.mrxs',
      format: 'MRXS',
      metadata: {
        ...baseAsset.metadata,
        'mrxs.decoded_pyramid_level': '5',
        'mrxs.downsample_factor': '32.000000',
        'mrxs.downsampled_fallback': 'true',
      },
    };
    server.state.assets.set(ndpiDownsampled.assetId, ndpiDownsampled);
    server.state.assets.set(mrxsDownsampled.assetId, mrxsDownsampled);

    for (const wsiId of [ndpiDownsampled.assetId, mrxsDownsampled.assetId]) {
      const r1 = await call('pixelogy_tumor_margin_bands', {
        assetId: wsiId,
        polygonPx: [
          [10, 10],
          [50, 10],
          [50, 50],
        ],
        bandEdges: [-10, 0, 10],
        cells: [],
      });
      expect(r1.isError).toBe(true);
      expect(JSON.stringify(r1)).toContain('WSI_DOWNSAMPLE_REFUSED');

      const r2 = await call('pixelogy_find_similar_tissue', {
        assetId: wsiId,
        positivePointsPx: [[20, 20]],
      });
      expect(r2.isError).toBe(true);
      expect(JSON.stringify(r2)).toContain('WSI_DOWNSAMPLE_REFUSED');

      const r3 = await call('pixelogy_phenotype_cells', {
        assetId: wsiId,
        cells: [
          { cell_id: 1, x_px: 10, y_px: 10, label: 'A' },
          { cell_id: 2, x_px: 20, y_px: 20, label: 'B' },
          { cell_id: 3, x_px: 30, y_px: 30, label: 'A' },
          { cell_id: 4, x_px: 40, y_px: 40, label: 'B' },
        ],
      });
      expect(r3.isError).toBe(true);
      expect(JSON.stringify(r3)).toContain('WSI_DOWNSAMPLE_REFUSED');

      const r4Fixed = await call('pixelogy_register_serial_slides', {
        fixedAssetId: wsiId,
        movingAssetId: baseAsset.assetId,
      });
      expect(r4Fixed.isError).toBe(true);
      expect(JSON.stringify(r4Fixed)).toContain('WSI_DOWNSAMPLE_REFUSED');

      const r4Moving = await call('pixelogy_register_serial_slides', {
        fixedAssetId: baseAsset.assetId,
        movingAssetId: wsiId,
      });
      expect(r4Moving.isError).toBe(true);
      expect(JSON.stringify(r4Moving)).toContain('WSI_DOWNSAMPLE_REFUSED');

      const r5 = await call('pixelogy_smart_tissue_wand', {
        assetId: wsiId,
        seedsPx: [[24, 24]],
      });
      expect(r5.isError).toBe(true);
      expect(JSON.stringify(r5)).toContain('WSI_DOWNSAMPLE_REFUSED');
    }

    // 3. RGB Rec.709 luminance consistency in pixelogy_scan_manuscript (assetIds vs filePaths)
    const buildRgbU8Tiff = (w: number, h: number): Buffer => {
      const entryCount = 10;
      const ifdBytes = 2 + entryCount * 12 + 4;
      const bpsOffset = 8 + ifdBytes;
      const pixOffset = bpsOffset + 6;
      const pixBytes = w * h * 3;
      const buf = Buffer.alloc(pixOffset + pixBytes);
      buf.write('II', 0, 'ascii');
      buf.writeUInt16LE(42, 2);
      buf.writeUInt32LE(8, 4);
      buf.writeUInt16LE(entryCount, 8);
      let pos = 10;
      const writeS = (tag: number, val: number) => {
        buf.writeUInt16LE(tag, pos);
        buf.writeUInt16LE(3, pos + 2);
        buf.writeUInt32LE(1, pos + 4);
        buf.writeUInt16LE(val, pos + 8);
        pos += 12;
      };
      const writeL = (tag: number, val: number) => {
        buf.writeUInt16LE(tag, pos);
        buf.writeUInt16LE(4, pos + 2);
        buf.writeUInt32LE(1, pos + 4);
        buf.writeUInt32LE(val, pos + 8);
        pos += 12;
      };
      writeL(256, w);
      writeL(257, h);
      // Tag 258 BitsPerSample = [8, 8, 8]
      buf.writeUInt16LE(258, pos);
      buf.writeUInt16LE(3, pos + 2);
      buf.writeUInt32LE(3, pos + 4);
      buf.writeUInt32LE(bpsOffset, pos + 8);
      pos += 12;
      writeS(259, 1);
      writeS(262, 2); // RGB
      writeL(273, pixOffset);
      writeS(277, 3);
      writeL(278, h);
      writeL(279, pixBytes);
      writeS(284, 1); // Chunky RGB
      buf.writeUInt32LE(0, pos);
      buf.writeUInt16LE(8, bpsOffset);
      buf.writeUInt16LE(8, bpsOffset + 2);
      buf.writeUInt16LE(8, bpsOffset + 4);

      // Put flat constant in Red channel and rich cellular texture ONLY in Green/Blue channels!
      // Before fix: assetIds used Red-only (flat!) while filePaths used Rec.709 luminance -> 0 matches!
      let rng = 20261230;
      const rand = () => {
        rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
        return rng / 4294967296;
      };
      const blobs: Array<[number, number, number, number]> = [];
      for (let k = 0; k < 24; k += 1) {
        blobs.push([6 + rand() * (w - 12), 6 + rand() * (h - 12), 2.5 + rand() * 4, 80 + rand() * 150]);
      }
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          let g = 20;
          for (const [bx, by, br, amp] of blobs) {
            const d2 = (x - bx) ** 2 + (y - by) ** 2;
            if (d2 < br * br * 6) g += amp * Math.exp(-d2 / (2 * br * br));
          }
          const b = 30 + ((x * 3 + y * 5) % 90);
          const off = pixOffset + (y * w + x) * 3;
          buf[off] = 40; // Constant Red channel!
          buf[off + 1] = Math.max(0, Math.min(255, Math.round(g)));
          buf[off + 2] = Math.max(0, Math.min(255, Math.round(b)));
        }
      }
      return buf;
    };

    const rgbBuf = buildRgbU8Tiff(64, 64);
    const dirA = path.join(home, 'figA');
    const dirB = path.join(home, 'figB');
    fs.mkdirSync(dirA, { recursive: true });
    fs.mkdirSync(dirB, { recursive: true });
    const rgbPathA = path.join(dirA, 'panel_a_rgb.tif');
    const rgbPathB = path.join(dirB, 'panel_b_rgb.tif');
    fs.writeFileSync(rgbPathA, rgbBuf);
    fs.writeFileSync(rgbPathB, rgbBuf);

    const regRgb = await server.state.registerImageFromFile(rgbPathA, dirA);
    const scanParity = await call('pixelogy_scan_manuscript', {
      assetIds: [regRgb.asset.assetId],
      filePaths: [rgbPathB],
      params: { detect_splice_seams: false },
    });
    expect(scanParity.isError).toBeFalsy();
    const parityRep = scanParity.structuredContent.report as {
      matches: Array<{ ncc: number }>;
    };
    expect(parityRep.matches.length).toBeGreaterThanOrEqual(1);
    expect(parityRep.matches[0]!.ncc).toBeGreaterThan(0.999);

    // 4. Dynamic package version in generate_methods_text
    const methods = await call('generate_methods_text', {
      journalProfile: 'nature',
    });
    expect(methods.isError).toBeFalsy();
    expect(String(methods.structuredContent.methodsText)).toContain(
      `Pixelogy v${MCP_SERVER_VERSION}`,
    );
  });
});
