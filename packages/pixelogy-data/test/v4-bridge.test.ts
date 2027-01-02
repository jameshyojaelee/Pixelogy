import { describe, expect, it, vi } from 'vitest';
import {
  auditSelectedRepresentativeWasm,
  blindStudyWasm,
  buildSuperplotSummaryWasm,
  buildTriageQueueWasm,
  compareConditionsHierarchicalWasm,
  computeClemLoocv2dWasm,
  createTauriV4Client,
  decodeGradientFlows2dWasm,
  extractSurfaceMesh3dWasm,
  fitAndWarpClemTps2dWasm,
  inspectZarrShardingMetadataWasm,
  interpolateMasksBetweenSlicesWasm,
  invokeTauriV4Command,
  isTauriV4RuntimeAvailable,
  planTiledGridWasm,
  quantifyQpiDryMassWasm,
  reassignTranscriptsBaysorWasm,
  selectObjectiveRepresentativeFovsWasm,
  TAURI_V4_COMMANDS,
  unblindStudyWasm,
} from '../src/v4-bridge.js';

describe('@pixelogy/data v4-bridge (WASM engines + Tauri IPC)', () => {
  it('runs cryptographic blinding, unblinding, and objective representative FOV selection in WASM', async () => {
    const samples = [
      {
        sample_key: 'S1',
        original_filename: 'ctrl_r1.tif',
        condition_label: 'Control',
        biological_replicate_id: 'R1',
      },
      {
        sample_key: 'S2',
        original_filename: 'drug_r2.tif',
        condition_label: 'Treated',
        biological_replicate_id: 'R2',
      },
      {
        sample_key: 'S3',
        original_filename: 'ctrl_r3.tif',
        condition_label: 'Control',
        biological_replicate_id: 'R3',
      },
    ];
    const blinded = await blindStudyWasm(samples, 'pass-v4-test', 99);
    expect(Array.isArray(blinded.blinded_samples)).toBe(true);
    expect((blinded.blinded_samples as unknown[]).length).toBe(3);

    const unblinded = await unblindStudyWasm(blinded, 'pass-v4-test');
    expect((unblinded.mappings as unknown[]).length).toBe(3);

    const cohort = [
      { fov_id: 'fov1', condition: 'Ctrl', biological_replicate_id: 'R1', primary_metric_value: 10.0 },
      { fov_id: 'fov2', condition: 'Ctrl', biological_replicate_id: 'R2', primary_metric_value: 12.0 },
      { fov_id: 'fov3', condition: 'Ctrl', biological_replicate_id: 'R3', primary_metric_value: 14.0 },
      { fov_id: 'fov4', condition: 'Ctrl', biological_replicate_id: 'R4', primary_metric_value: 45.0 },
    ];
    const rep = await selectObjectiveRepresentativeFovsWasm(cohort);
    expect((rep.conditions as unknown[]).length).toBe(1);

    const audit = await auditSelectedRepresentativeWasm('fov4', cohort);
    expect(audit.selected_fov_id).toBe('fov4');
  });

  it('runs SuperPlots summary, hierarchical LME comparison, and CLEM 2D TPS + LOOCV in WASM', async () => {
    const obs = [];
    for (const [cond, base] of [
      ['Ctrl', 10.0],
      ['Drug', 25.0],
    ] as const) {
      for (let r = 1; r <= 3; r += 1) {
        for (let c = 0; c < 4; c += 1) {
          obs.push({
            condition: cond,
            biological_replicate_id: `${cond}_R${r}`,
            technical_replicate_id: `FOV_${c}`,
            value: base + r * 0.4 + c * 0.1,
          });
        }
      }
    }
    const summary = await buildSuperplotSummaryWasm(obs);
    expect(Object.keys(summary.conditions as Record<string, unknown>)).toHaveLength(2);

    const cmp = await compareConditionsHierarchicalWasm(obs, 'Ctrl', 'Drug', 11);
    const lme = cmp.lme_reml as { fixed_effect: number };
    expect(lme.fixed_effect).toBeGreaterThan(10.0);

    const src: Array<[number, number]> = [
      [0, 0],
      [10, 0],
      [0, 10],
      [10, 10],
      [5, 5],
    ];
    const dst: Array<[number, number]> = [
      [2, 3],
      [12, 3],
      [2, 13],
      [12, 13],
      [7, 8],
    ];
    const fit = await fitAndWarpClemTps2dWasm({
      src_points: src,
      dst_points: dst,
      regularization: 1e-6,
      query_points: [[4, 6]],
    });
    expect(fit.warped_points[0]![0]).toBeCloseTo(6, 3);
    expect(fit.warped_points[0]![1]).toBeCloseTo(9, 3);

    const loocv = await computeClemLoocv2dWasm({
      src_points: src,
      dst_points: dst,
      regularization: 1e-6,
      um_per_unit: 0.1,
      query_points: [[4, 6]],
    });
    expect(loocv.loocv_rmse_um).toBeLessThan(1e-3);
  });

  it('runs triage queue, tiled grid planner, 3D surface extraction, SDF mask interpolation, QPI, Baysor, flows, and Zarr sharding inspection in WASM', async () => {
    const mask = new Uint32Array(16 * 16);
    for (let y = 2; y < 6; y += 1) {
      for (let x = 2; x < 6; x += 1) mask[y * 16 + x] = 1;
    }
    for (let y = 10; y < 14; y += 1) {
      for (let x = 10; x < 14; x += 1) mask[y * 16 + x] = 2;
    }
    const triage = await buildTriageQueueWasm(mask, 16, 16, { ttaViews: [mask] });
    expect(triage.total_instances).toBe(2);

    const plan = await planTiledGridWasm(1, 1024, 1024);
    expect(plan.tile_count).toBe(4);

    const field = new Float32Array(6 * 6 * 6);
    for (let z = 1; z < 5; z += 1) {
      for (let y = 1; y < 5; y += 1) {
        for (let x = 1; x < 5; x += 1) {
          field[(z * 6 + y) * 6 + x] = 1.0;
        }
      }
    }
    const surf = await extractSurfaceMesh3dWasm(field, [6, 6, 6], [1, 1, 1], 0.5, 'obj');
    expect(surf.mesh.indices.length).toBeGreaterThan(0);
    expect(surf.exported_text).toContain('v ');

    const interp = await interpolateMasksBetweenSlicesWasm(mask, 0, mask, 2, 16, 16);
    expect((interp.slices as unknown[]).length).toBe(1);

    const qpiLabels = new Array<number>(64).fill(0);
    const qpiPhase = new Array<number>(64).fill(0);
    for (let y = 2; y < 6; y += 1) {
      for (let x = 2; x < 6; x += 1) {
        qpiLabels[y * 8 + x] = 1;
        qpiPhase[y * 8 + x] = 0.5;
      }
    }
    const qpi = await quantifyQpiDryMassWasm({
      width: 8,
      height: 8,
      config: {
        lambda_nm: 532.0,
        alpha_ml_per_g: 0.19,
        um_per_px: 0.5,
        background_phase_rad: 0.0,
      },
      frames: [{ time_hr: 0.0, phase_rad: qpiPhase, labels: qpiLabels }],
    });
    expect(qpi.ruo_notice).toContain('Research Use Only');

    const baysor = await reassignTranscriptsBaysorWasm({
      transcripts: [
        { x_um: 1, y_um: 1, gene_id: 1, prior_cell_id: 1, prior_confidence: 0.9 },
        { x_um: 10, y_um: 10, gene_id: 2, prior_cell_id: 2, prior_confidence: 0.9 },
      ],
      cells: [
        { cell_id: 1, centroid_x_um: 1, centroid_y_um: 1, radius_um: 3 },
        { cell_id: 2, centroid_x_um: 10, centroid_y_um: 10, radius_um: 3 },
      ],
    });
    expect((baysor.assignments as unknown[]).length).toBe(2);

    const n = 16 * 16;
    const cellprob = new Float32Array(n).fill(-2);
    for (let y = 5; y < 11; y += 1) {
      for (let x = 5; x < 11; x += 1) cellprob[y * 16 + x] = 4;
    }
    const flows = await decodeGradientFlows2dWasm(
      new Float32Array(n),
      new Float32Array(n),
      cellprob,
      16,
      16,
    );
    expect(Array.isArray(flows.labels)).toBe(true);

    const zarr = await inspectZarrShardingMetadataWasm({
      zarr_format: 3,
      node_type: 'array',
      shape: [16, 16],
      data_type: 'uint16',
      chunk_grid: { name: 'regular', configuration: { chunk_shape: [16, 16] } },
      codecs: [
        {
          name: 'sharding_indexed',
          configuration: {
            chunk_shape: [4, 4],
            codecs: [{ name: 'bytes', configuration: { endian: 'little' } }],
            index_codecs: [
              { name: 'bytes', configuration: { endian: 'little' } },
              { name: 'crc32c' },
            ],
            index_location: 'end',
          },
        },
      ],
    });
    expect(zarr.sharded).toBe(true);
    expect(zarr.chunks_per_shard).toEqual([4, 4]);
  });

  it('routes typed Tauri IPC commands cleanly and rejects when no runtime is attached', async () => {
    expect(TAURI_V4_COMMANDS.length).toBe(25);
    expect(isTauriV4RuntimeAvailable()).toBe(false);
    await expect(
      invokeTauriV4Command('v4_plan_tiled_grid', { volumeShapeZyx: [1, 512, 512] }),
    ).rejects.toThrow(/Tauri v2 runtime unavailable/);

    const mockInvoke = vi.fn(async (cmd: string, args?: Record<string, unknown>) => ({
      cmd,
      args,
    }));
    expect(isTauriV4RuntimeAvailable(mockInvoke)).toBe(true);
    const client = createTauriV4Client(mockInvoke);
    const res = await client.planTiledGrid([1, 1024, 1024]);
    expect(mockInvoke).toHaveBeenCalledWith('v4_plan_tiled_grid', {
      volumeShapeZyx: [1, 1024, 1024],
      configJson: null,
    });
    expect(res).toEqual({
      cmd: 'v4_plan_tiled_grid',
      args: { volumeShapeZyx: [1, 1024, 1024], configJson: null },
    });
  });
});
