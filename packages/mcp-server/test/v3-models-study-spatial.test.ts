import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { afterEach, describe, expect, it } from 'vitest';
import { PixelogyMcpServer, computeStudyProvenanceRoot } from '../src/index.js';
import { MAX_SPATIAL_TEXT_BYTES } from '../src/v3-tools.js';

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

async function callMcpTool(
  server: PixelogyMcpServer,
  name: string,
  args: Record<string, unknown>,
): Promise<{ isError?: boolean; structuredContent: Record<string, unknown> }> {
  const resp = await server.handleMessage({
    jsonrpc: '2.0',
    id: name,
    method: 'tools/call',
    params: { name, arguments: args },
  });
  return resp!.result as { isError?: boolean; structuredContent: Record<string, unknown> };
}

describe('@pixelogy/mcp-server v0.3 audited models, study, and spatial-omics tools', () => {
  it('verifies installed ONNX models, blocks tampered bytes, and requires confirmationToken on writes', async () => {
    const homeDir = makeTempDir('pixelogy-mcp-v3-home-');
    const workspace = makeTempDir('pixelogy-mcp-v3-ws-');
    const modelsDir = path.join(homeDir, 'models');
    fs.mkdirSync(modelsDir, { recursive: true });

    const onnxBytes = Buffer.from('synthetic-verified-onnx-model-bytes-v3');
    const sha256 = crypto.createHash('sha256').update(onnxBytes).digest('hex');
    fs.writeFileSync(path.join(modelsDir, 'pixelogy-nuclei-2d-fluo.onnx'), onnxBytes);
    fs.writeFileSync(
      path.join(modelsDir, 'pixelogy-nuclei-2d-fluo.manifest.json'),
      JSON.stringify({
        id: 'pixelogy-nuclei-2d-fluo',
        name: 'Pixelogy Nuclei 2D Fluo',
        version: '0.3.0',
        license: 'MIT License',
        spdx_id: 'MIT',
        commercial_safe: true,
        expected_sha256: sha256,
        size_mb: 0.01,
        tasks: ['boundary_watershed_2d'],
        training_datasets: ['DSB 2018 (CC0)'],
        citation: 'Pixelogy',
        source_url: 'https://huggingface.co/jameshyojaelee/pixelogy-models',
      }),
    );

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: workspace,
      privacyTier: 'metrics_only_redaction',
    });

    // 1. Verify passes and redacts local path under metrics_only_redaction
    const verOk = await callMcpTool(server, 'pixelogy_models_verify', {
      modelId: 'pixelogy-nuclei-2d-fluo',
    });
    expect(verOk.isError).toBeUndefined();
    expect(verOk.structuredContent.valid).toBe(true);
    expect(verOk.structuredContent.sha256Matched).toBe(true);
    expect(String(verOk.structuredContent.onnxPath)).toMatch(/^redacted:\/\//);

    // 2. pixelogy_models_run hard-blocks pixel output under metrics_only_redaction
    const pxBlocked = await callMcpTool(server, 'pixelogy_models_run', {
      modelId: 'pixelogy-nuclei-2d-fluo',
      task: 'boundary_watershed_2d',
      includePreviewPng: true,
    });
    expect(pxBlocked.isError).toBe(true);
    expect(pxBlocked.structuredContent.code).toBe('PRIVACY_PIXEL_REDACTED');

    // 3. Write output path requires explicit confirmationToken
    const outPath = path.join(workspace, 'run_report.json');
    const needConfirm = await callMcpTool(server, 'pixelogy_models_run', {
      modelId: 'pixelogy-nuclei-2d-fluo',
      task: 'boundary_watershed_2d',
      writeOutputPath: outPath,
    });
    expect(needConfirm.isError).toBe(true);
    expect(needConfirm.structuredContent.code).toBe('WRITE_CONFIRMATION_REQUIRED');
    const token = String(needConfirm.structuredContent.expectedConfirmationToken);
    expect(token.length).toBeGreaterThanOrEqual(16);
    expect(fs.existsSync(outPath)).toBe(false);

    // Providing the exact confirmation token succeeds and writes atomically
    const confirmedRun = await callMcpTool(server, 'pixelogy_models_run', {
      modelId: 'pixelogy-nuclei-2d-fluo',
      task: 'boundary_watershed_2d',
      writeOutputPath: outPath,
      confirmationToken: token,
    });
    expect(confirmedRun.isError).toBeUndefined();
    expect(confirmedRun.structuredContent.verified).toBe(true);
    expect(fs.existsSync(outPath)).toBe(true);

    // 4. Tamper model bytes -> verify fails
    fs.writeFileSync(path.join(modelsDir, 'pixelogy-nuclei-2d-fluo.onnx'), Buffer.from('tampered'));
    const verBad = await callMcpTool(server, 'pixelogy_models_verify', {
      modelId: 'pixelogy-nuclei-2d-fluo',
    });
    expect(verBad.isError).toBe(true);
    expect(verBad.structuredContent.valid).toBe(false);
    expect(verBad.structuredContent.sha256Matched).toBe(false);
  });

  it('inspects, queries (with write confirmation), and cryptographically verifies `.pixelogy-study` bundles', async () => {
    const homeDir = makeTempDir('pixelogy-mcp-study-home-');
    const workspace = makeTempDir('pixelogy-mcp-study-ws-');
    const studyDir = path.join(workspace, 'cohort.pixelogy-study');
    fs.mkdirSync(path.join(studyDir, 'tables'), { recursive: true });
    fs.mkdirSync(path.join(studyDir, 'masks'), { recursive: true });
    fs.mkdirSync(path.join(studyDir, 'exports'), { recursive: true });

    const csvContent = 'cell_id,area_px,marker\n1,120,pos\n2,45,neg\n3,210,pos\n';
    const csvSha = crypto.createHash('sha256').update(csvContent, 'utf8').digest('hex');
    fs.writeFileSync(path.join(studyDir, 'tables', 'cells.csv'), csvContent, 'utf8');

    const manifest = {
      schema_version: 'pixelogy-study-v1',
      study_id: 'cohort_01',
      title: 'Cohort Study',
      description: 'Verification study',
      created_utc: '2026-12-31T00:00:00Z',
      updated_utc: '2026-12-31T00:00:00Z',
      software_version: '0.3.0',
      sources: [],
      display_states: [],
      roi_sets: [],
      active_gates: [
        {
          gate_id: 'g_area',
          name: 'Area >= 100',
          table_id: 'cells',
          column: 'area_px',
          op: 'gte' as const,
          min_value: 100,
          enabled: true,
        },
      ],
      plot_layouts: [],
      human_edited_instances: [],
      ruo_flags: {
        research_use_only: true,
        not_for_clinical_diagnosis: true,
        disclaimer: 'Research Use Only',
        display_quant_firewall_verified: true,
      },
      masks: [],
      tables: [
        {
          table_id: 'cells',
          name: 'Cells',
          relative_path: 'tables/cells.csv',
          columns: ['cell_id', 'area_px', 'marker'],
          row_count: 3,
          sha256: csvSha,
          blake3: '0'.repeat(64),
        },
      ],
      exports: [],
      provenance_dag: [],
      provenance_root_sha256: '',
    };
    manifest.provenance_root_sha256 = computeStudyProvenanceRoot(manifest);
    fs.writeFileSync(path.join(studyDir, 'study.json'), JSON.stringify(manifest, null, 2));

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: workspace,
      privacyTier: 'airgapped_local_only',
    });

    const insp = await callMcpTool(server, 'pixelogy_study_inspect', { studyDir });
    expect(insp.isError).toBeUndefined();
    expect((insp.structuredContent.summary as { studyId: string }).studyId).toBe('cohort_01');
    expect(String(insp.structuredContent.studyDir)).toMatch(/^redacted:\/\//);

    const ver = await callMcpTool(server, 'pixelogy_study_verify', { studyDir });
    expect(ver.isError).toBeUndefined();
    expect(ver.structuredContent.valid).toBe(true);
    expect(ver.structuredContent.provenanceRootVerified).toBe(true);

    const qry = await callMcpTool(server, 'pixelogy_study_query', {
      studyDir,
      tableId: 'cells',
      applyManifestActiveGates: true,
      sortBy: 'area_px',
      sortDesc: true,
    });
    expect(qry.isError).toBeUndefined();
    expect(qry.structuredContent.matchedRows).toBe(2);
    expect((qry.structuredContent.rows as string[][])[0]![0]).toBe('3');

    // Write export requires confirmationToken
    const exportCsv = path.join(workspace, 'gated_cells.csv');
    const needTok = await callMcpTool(server, 'pixelogy_study_query', {
      studyDir,
      tableId: 'cells',
      applyManifestActiveGates: true,
      writeExportPath: exportCsv,
    });
    expect(needTok.isError).toBe(true);
    expect(needTok.structuredContent.code).toBe('WRITE_CONFIRMATION_REQUIRED');
    const tok = String(needTok.structuredContent.expectedConfirmationToken);

    const exported = await callMcpTool(server, 'pixelogy_study_query', {
      studyDir,
      tableId: 'cells',
      applyManifestActiveGates: true,
      writeExportPath: exportCsv,
      confirmationToken: tok,
    });
    expect(exported.isError).toBeUndefined();
    expect(fs.readFileSync(exportCsv, 'utf8')).toContain('cell_id,area_px,marker');

    // Tampering table fails study_verify
    fs.writeFileSync(path.join(studyDir, 'tables', 'cells.csv'), 'tampered\n', 'utf8');
    const verBad = await callMcpTool(server, 'pixelogy_study_verify', { studyDir });
    expect(verBad.isError).toBe(true);
    expect(verBad.structuredContent.valid).toBe(false);
  });

  it('inspects and queries genes on Visium CytAssist spatial omics folders across privacy tiers', async () => {
    const homeDir = makeTempDir('pixelogy-mcp-sp-home-');
    const workspace = makeTempDir('pixelogy-mcp-sp-ws-');
    const visiumDir = path.join(workspace, 'visium_slide');
    fs.mkdirSync(path.join(visiumDir, 'spatial'), { recursive: true });
    fs.mkdirSync(path.join(visiumDir, 'filtered_feature_bc_matrix'), { recursive: true });
    fs.writeFileSync(
      path.join(visiumDir, 'spatial', 'tissue_positions.csv'),
      'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nBC1,1,0,0,10.0,20.0\nBC2,1,0,1,30.0,40.0\n',
    );
    fs.writeFileSync(
      path.join(visiumDir, 'spatial', 'scalefactors_json.json'),
      JSON.stringify({ spot_diameter_fullres: 55.0 }),
    );
    fs.writeFileSync(path.join(visiumDir, 'filtered_feature_bc_matrix', 'barcodes.tsv'), 'BC1\nBC2\n');
    fs.writeFileSync(
      path.join(visiumDir, 'filtered_feature_bc_matrix', 'features.tsv'),
      'ENSG001\tMKI67\tGene Expression\nENSG002\tGAPDH\tGene Expression\n',
    );
    fs.writeFileSync(
      path.join(visiumDir, 'filtered_feature_bc_matrix', 'matrix.mtx'),
      '%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 7\n1 2 15\n',
    );

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: workspace,
      privacyTier: 'metrics_only_redaction',
    });

    const insp = await callMcpTool(server, 'pixelogy_spatial_omics_inspect', {
      datasetPath: visiumDir,
    });
    expect(insp.isError).toBeUndefined();
    expect(insp.structuredContent.modality).toBe('visium_cytassist');
    expect(insp.structuredContent.nObs).toBe(2);
    expect(insp.structuredContent.nVars).toBe(2);
    expect(String(insp.structuredContent.datasetPath)).toMatch(/^redacted:\/\//);

    const q = await callMcpTool(server, 'pixelogy_spatial_omics_query_gene', {
      datasetPath: visiumDir,
      gene: 'MKI67',
      layer: 'raw',
    });
    expect(q.isError).toBeUndefined();
    expect(q.structuredContent.geneName).toBe('MKI67');
    expect(q.structuredContent.isRawCounts).toBe(true);
    expect(q.structuredContent.values).toEqual([7, 15]);
    expect(q.structuredContent.mean).toBe(11);
  });

  it('refuses Visium symlinks, traps oversized gunzip bombs, and redacts PHI dataset names', async () => {
    const homeDir = makeTempDir('pixelogy-mcp-spsec-home-');
    const workspace = makeTempDir('pixelogy-mcp-spsec-ws-');
    const outsideDir = makeTempDir('pixelogy-mcp-spsec-outside-');
    fs.writeFileSync(path.join(outsideDir, 'secret.csv'), 'barcode,in_tissue,0,0,1,2\nSECRET,1,0,0,1,2\n');

    const phiVisiumDir = path.join(workspace, 'patient_DOE_MRN12345_visium');
    fs.mkdirSync(path.join(phiVisiumDir, 'spatial'), { recursive: true });
    fs.mkdirSync(path.join(phiVisiumDir, 'filtered_feature_bc_matrix'), { recursive: true });
    fs.writeFileSync(
      path.join(phiVisiumDir, 'spatial', 'tissue_positions.csv'),
      'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nBC1,1,0,0,10.0,20.0\n',
    );
    fs.writeFileSync(
      path.join(phiVisiumDir, 'filtered_feature_bc_matrix', 'barcodes.tsv'),
      'BC1\n',
    );
    fs.writeFileSync(
      path.join(phiVisiumDir, 'filtered_feature_bc_matrix', 'features.tsv'),
      'ENSG001\tMKI67\tGene Expression\n',
    );
    fs.writeFileSync(
      path.join(phiVisiumDir, 'filtered_feature_bc_matrix', 'matrix.mtx'),
      '%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 5\n',
    );

    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: workspace,
      privacyTier: 'metrics_only_redaction',
    });

    // 1. [P1-4] Privacy tier redacts dataset.name in structuredContent and error messages
    const insp = await callMcpTool(server, 'pixelogy_spatial_omics_inspect', {
      datasetPath: phiVisiumDir,
    });
    expect(insp.isError).toBeUndefined();
    expect(insp.structuredContent.name).toBe('redacted_spatial_dataset');
    expect(JSON.stringify(insp.structuredContent)).not.toContain('patient_DOE');
    expect(JSON.stringify(insp.structuredContent)).not.toContain('MRN12345');

    const missingGeneResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'missing-gene',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_query_gene',
        arguments: { datasetPath: phiVisiumDir, gene: 'NONEXISTENT_GENE' },
      },
    });
    const missingGeneText = JSON.stringify(missingGeneResp);
    expect(missingGeneText).not.toContain('patient_DOE');
    expect(missingGeneText).not.toContain('MRN12345');
    expect(missingGeneText).toContain('redacted_spatial_dataset');

    const missingLayerResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'missing-layer',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_query_gene',
        arguments: { datasetPath: phiVisiumDir, gene: 'MKI67', layer: 'bad_layer' },
      },
    });
    const missingLayerText = JSON.stringify(missingLayerResp);
    expect(missingLayerText).not.toContain('patient_DOE');
    expect(missingLayerText).not.toContain('MRN12345');

    // 2. [P0-4] Symlinked `tissue_positions.csv` is refused
    const symFileVisium = path.join(workspace, 'visium_sym_file');
    fs.mkdirSync(path.join(symFileVisium, 'spatial'), { recursive: true });
    fs.symlinkSync(
      path.join(outsideDir, 'secret.csv'),
      path.join(symFileVisium, 'spatial', 'tissue_positions.csv'),
    );
    const symFileResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'sym-file',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_inspect',
        arguments: { datasetPath: symFileVisium },
      },
    });
    expect(JSON.stringify(symFileResp)).toContain('SYMLINK_REFUSED');

    // 3. [P0-4] Symlinked `spatial/` subdir is refused
    const symDirVisium = path.join(workspace, 'visium_sym_dir');
    fs.mkdirSync(symDirVisium, { recursive: true });
    fs.symlinkSync(outsideDir, path.join(symDirVisium, 'spatial'));
    const symDirResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'sym-dir',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_inspect',
        arguments: { datasetPath: symDirVisium },
      },
    });
    expect(JSON.stringify(symDirResp)).toContain('SYMLINK_REFUSED');

    // 4. [P0-4] Symlinked `filtered_feature_bc_matrix/` subdir is refused
    const symMtxVisium = path.join(workspace, 'visium_sym_mtx');
    fs.mkdirSync(path.join(symMtxVisium, 'spatial'), { recursive: true });
    fs.writeFileSync(
      path.join(symMtxVisium, 'spatial', 'tissue_positions.csv'),
      'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nBC1,1,0,0,10.0,20.0\n',
    );
    fs.symlinkSync(outsideDir, path.join(symMtxVisium, 'filtered_feature_bc_matrix'));
    const symMtxResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'sym-mtx',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_inspect',
        arguments: { datasetPath: symMtxVisium },
      },
    });
    expect(JSON.stringify(symMtxResp)).toContain('SYMLINK_REFUSED');

    // 5. [P0-4] Oversized `.gz` decompression bomb exceeding MAX_SPATIAL_TEXT_BYTES is trapped
    const bombVisium = path.join(workspace, 'visium_gz_bomb');
    fs.mkdirSync(path.join(bombVisium, 'spatial'), { recursive: true });
    fs.mkdirSync(path.join(bombVisium, 'filtered_feature_bc_matrix'), { recursive: true });
    fs.writeFileSync(
      path.join(bombVisium, 'spatial', 'tissue_positions.csv'),
      'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nBC1,1,0,0,10.0,20.0\n',
    );
    const bombGz = zlib.gzipSync(Buffer.alloc(MAX_SPATIAL_TEXT_BYTES + 1024 * 1024, 0x20));
    fs.writeFileSync(
      path.join(bombVisium, 'filtered_feature_bc_matrix', 'barcodes.tsv.gz'),
      bombGz,
    );
    fs.writeFileSync(
      path.join(bombVisium, 'filtered_feature_bc_matrix', 'matrix.mtx'),
      '%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 5\n',
    );
    const bombResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'gz-bomb',
      method: 'tools/call',
      params: {
        name: 'pixelogy_spatial_omics_inspect',
        arguments: { datasetPath: bombVisium },
      },
    });
    const bombText = JSON.stringify(bombResp);
    const bombResult = bombResp?.result as { isError?: boolean } | undefined;
    expect(bombResult?.isError || 'error' in (bombResp ?? {})).toBeTruthy();
    expect(bombText.toLowerCase()).toMatch(
      /larger than 67108864|maxoutputlength|buffer length|limit|rangeerror/,
    );
  });
});
