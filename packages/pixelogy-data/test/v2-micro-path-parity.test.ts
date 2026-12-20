import { describe, expect, it } from 'vitest';
import {
  runBrightfieldStainWasm,
  runColonyScreeningGfpWasm,
  runColonyScreeningXGalWasm,
  runEliSpotWasm,
  runHemocytometerWasm,
  runIhcScoringWasm,
  runKirbyBauerWasm,
  runOrganoidViabilityWasm,
  runStereologyCavalieriCountsWasm,
  runStereologyCavalieriMasksWasm,
  runStereologyFractionatorWasm,
  runTranswellInvasionWasm,
  runViralPlaqueWasm,
} from '../src/index.js';

const EXPECTED_RUO = 'Research Use Only — Not for Clinical Diagnosis (RUO)';

function paintDisk(
  buf: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  radius: number,
  val: number,
): void {
  const r2 = radius * radius;
  const x0 = Math.max(0, Math.floor(cx - radius - 1));
  const x1 = Math.min(w - 1, Math.ceil(cx + radius + 1));
  const y0 = Math.max(0, Math.floor(cy - radius - 1));
  const y1 = Math.min(h - 1, Math.ceil(cy + radius + 1));
  for (let y = y0; y <= y1; y += 1) {
    const dy = y - cy;
    for (let x = x0; x <= x1; x += 1) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        buf[y * w + x] = val;
      }
    }
  }
}

function paintEllipse(
  buf: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  val: number,
): void {
  const rm = Math.max(rx, ry);
  const x0 = Math.max(0, Math.floor(cx - rm - 1));
  const x1 = Math.min(w - 1, Math.ceil(cx + rm + 1));
  const y0 = Math.max(0, Math.floor(cy - rm - 1));
  const y1 = Math.min(h - 1, Math.ceil(cy + rm + 1));
  for (let y = y0; y <= y1; y += 1) {
    const dy = (y - cy) / ry;
    for (let x = x0; x <= x1; x += 1) {
      const dx = (x - cx) / rx;
      if (dx * dx + dy * dy <= 1.0) {
        buf[y * w + x] = val;
      }
    }
  }
}

describe('Wave V2-4 Track 4A — Microbiology & Pathology (RUO) WASM & 0-Bit Parity', () => {
  it('runs Kirby–Bauer, Viral Plaque, Colony Screening (X-Gal & GFP), ELISPOT/FluoroSpot, Hemocytometer, Transwell & Organoid in WASM', async () => {
    // 1. Kirby–Bauer Disk Diffusion
    const kw = 120;
    const kh = 120;
    const kbImg = new Float32Array(kw * kh).fill(160);
    for (let y = 0; y < kh; y += 1) {
      for (let x = 0; x < kw; x += 1) {
        const r = Math.hypot(x - 60, y - 60);
        if (r <= 15) kbImg[y * kw + x] = 240;
        else if (r <= 40) kbImg[y * kw + x] = 40;
      }
    }
    const kbRep = await runKirbyBauerWasm(kbImg, kw, kh, {
      pixel_size_mm: 0.2,
      disk_diameter_mm: 6.0,
      max_halo_radius_mm: 11.0,
      disks: [
        {
          disk_id: 'D1',
          antibiotic_name: 'AMP',
          center_x: 60,
          center_y: 60,
          disk_diameter_mm: 6.0,
          breakpoints: { resistant_max_mm: 13.0, susceptible_min_mm: 18.0 },
        },
      ],
    });
    expect(kbRep.disk_count).toBe(1);
    expect(Math.abs(kbRep.disks[0]!.halo_diameter_mm - 16.0)).toBeLessThan(0.5);
    expect(kbRep.disks[0]!.category).toBe('I');

    // 2. Viral Plaque / FFU
    const vw = 100;
    const vh = 100;
    const vpImg = new Float32Array(vw * vh).fill(20);
    for (const [px, py] of [
      [35, 35],
      [50, 35],
      [65, 35],
      [35, 62],
      [50, 62],
      [65, 62],
    ] as const) {
      paintDisk(vpImg, vw, vh, px, py, 3.2, 220);
    }
    const vpRep = await runViralPlaqueWasm(vpImg, vw, vh, {
      single_dish_dilution_fraction: 1e-4,
      single_dish_inoculum_volume_ml: 0.2,
    });
    expect(vpRep.wells[0]!.plaque_count).toBe(6);
    expect(vpRep.overall_mean_pfu_per_ml).toBeCloseTo(3.0e5, 3);

    // 3. X-Gal Blue-White & GFP Colony Screening
    const cw = 140;
    const ch = 80;
    const xr = new Float32Array(cw * ch).fill(195);
    const xg = new Float32Array(cw * ch).fill(190);
    const xb = new Float32Array(cw * ch).fill(178);
    const gTot = new Float32Array(cw * ch).fill(15);
    const gGfp = new Float32Array(cw * ch).fill(12);
    for (let i = 0; i < 10; i += 1) {
      const cx = 18 + (i % 5) * 26;
      const cy = 22 + Math.floor(i / 5) * 34;
      const isBlue = i < 4;
      paintDisk(xr, cw, ch, cx, cy, 4.5, isBlue ? 38 : 244);
      paintDisk(xg, cw, ch, cx, cy, 4.5, isBlue ? 118 : 242);
      paintDisk(xb, cw, ch, cx, cy, 4.5, isBlue ? 185 : 232);
      paintDisk(gTot, cw, ch, cx, cy, 4.5, 220);
      if (i < 6) paintDisk(gGfp, cw, ch, cx, cy, 4.5, 250);
    }
    const xgalRep = await runColonyScreeningXGalWasm(xr, xg, xb, cw, ch);
    expect(xgalRep.total_colonies).toBe(10);
    expect(xgalRep.blue_count).toBe(4);
    expect(xgalRep.white_count).toBe(6);

    const gfpRep = await runColonyScreeningGfpWasm(gTot, gGfp, cw, ch);
    expect(gfpRep.total_colonies).toBe(10);
    expect(gfpRep.gfp_positive_count).toBe(6);
    expect(gfpRep.gfp_negative_count).toBe(4);

    // 4. 2-Color FluoroSpot ELISPOT
    const ew = 120;
    const eh = 120;
    const f0 = new Float32Array(ew * eh).fill(10);
    const f1 = new Float32Array(ew * eh).fill(10);
    paintDisk(f0, ew, eh, 40, 40, 2.6, 250);
    paintDisk(f0, ew, eh, 60, 40, 2.6, 250);
    paintDisk(f1, ew, eh, 60, 40, 2.6, 250);
    paintDisk(f1, ew, eh, 80, 70, 2.6, 250);
    const eliRep = await runEliSpotWasm([f0, f1], ew, eh, {
      mode: 'fluorospot',
      pixel_size_um: 5.0,
      default_cells_seeded: 100_000,
    });
    expect(eliRep.wells[0]!.channels[0]!.spot_count).toBe(2);
    expect(eliRep.wells[0]!.channels[1]!.spot_count).toBe(2);
    expect(eliRep.wells[0]!.coexpression?.ch0_ch1_total).toBe(1);
    expect(eliRep.wells[0]!.coexpression?.ch0_only).toBe(1);
    expect(eliRep.wells[0]!.coexpression?.ch1_only).toBe(1);

    // 5. Hemocytometer (Neubauer auto-grid + Trypan blue)
    const hw = 160;
    const hh = 160;
    const hr = new Float32Array(hw * hh).fill(195);
    const hg = new Float32Array(hw * hh).fill(195);
    const hb = new Float32Array(hw * hh).fill(195);
    for (const pos of [20, 22, 138, 140]) {
      for (let x = 0; x < hw; x += 1) {
        hr[pos * hw + x] = 65;
        hg[pos * hw + x] = 65;
        hb[pos * hw + x] = 65;
      }
      for (let y = 0; y < hh; y += 1) {
        hr[y * hw + pos] = 65;
        hg[y * hw + pos] = 65;
        hb[y * hw + pos] = 65;
      }
    }
    // 6 live + 2 dead inside [21..139)^2 => 75% viability
    for (let i = 0; i < 8; i += 1) {
      const cx = 42 + (i % 4) * 26;
      const cy = 52 + Math.floor(i / 4) * 52;
      if (i < 6) {
        paintDisk(hr, hw, hh, cx, cy, 3.0, 248);
        paintDisk(hg, hw, hh, cx, cy, 3.0, 248);
        paintDisk(hb, hw, hh, cx, cy, 3.0, 248);
      } else {
        paintDisk(hr, hw, hh, cx, cy, 3.2, 50);
        paintDisk(hg, hw, hh, cx, cy, 3.2, 70);
        paintDisk(hb, hw, hh, cx, cy, 3.2, 145);
      }
    }
    const hemoRep = await runHemocytometerWasm(hr, hg, hb, hw, hh, {
      dilution_factor: 2.0,
      chamber_depth_mm: 0.1,
      square_side_mm: 1.0,
    });
    expect(hemoRep.grid_auto_detected).toBe(true);
    expect(hemoRep.total_live_count).toBe(6);
    expect(hemoRep.total_dead_count).toBe(2);
    expect(hemoRep.viability_pct).toBeCloseTo(75.0, 5);
    expect(hemoRep.total_cells_per_ml).toBeCloseTo(1.6e5, 3);

    // 6. Transwell Invasion with Pore Rejection
    const tw = 200;
    const th = 140;
    const twImg = new Float32Array(tw * th).fill(235);
    for (let i = 0; i < 5; i += 1) {
      paintEllipse(twImg, tw, th, 28 + i * 36, 40, 10.5, 8.0, 65);
    }
    for (let i = 0; i < 12; i += 1) {
      paintDisk(twImg, tw, th, 16 + (i % 6) * 32, 90 + Math.floor(i / 6) * 28, 3.8, 70);
    }
    const twRep = await runTranswellInvasionWasm(twImg, tw, th, {
      pixel_size_um: 1.0,
      pore_diameter_um: 8.0,
      min_cell_diameter_um: 12.5,
    });
    expect(twRep.invading_cell_count).toBe(5);
    expect(twRep.rejected_pore_count).toBe(12);

    // 7. Organoid Core-Shell Viability
    const ow = 100;
    const oh = 100;
    const oCal = new Float32Array(ow * oh).fill(10);
    const oPi = new Float32Array(ow * oh).fill(10);
    for (let y = 0; y < oh; y += 1) {
      for (let x = 0; x < ow; x += 1) {
        const r = Math.hypot(x - 50, y - 50);
        if (r <= 36) {
          if (r <= 18) {
            oCal[y * ow + x] = 40;
            oPi[y * ow + x] = 520;
          } else {
            oCal[y * ow + x] = 600;
            oPi[y * ow + x] = 30;
          }
        }
      }
    }
    const orgRep = await runOrganoidViabilityWasm(oCal, oPi, ow, oh, {
      params: { pixel_size_um: 2.0, num_radial_bins: 20 },
    });
    expect(orgRep.detected).toBe(true);
    expect(Math.abs(orgRep.necrotic_core_radius_fraction - 0.5)).toBeLessThan(0.05);
    expect(orgRep.circularity).toBeGreaterThan(0.92);
  });

  it('runs Pathology IHC, Brightfield Stains, Cavalieri & Optical Fractionator with mandatory RUO notice', async () => {
    // 1. Brightfield Masson's Trichrome (80x80, 30% collagen fibrosis)
    const bw = 80;
    const bh = 80;
    const br = new Float32Array(bw * bh).fill(248);
    const bg = new Float32Array(bw * bh).fill(248);
    const bb = new Float32Array(bw * bh).fill(248);
    for (let y = 10; y < 70; y += 1) {
      for (let x = 10; x < 70; x += 1) {
        if (y < 28) {
          br[y * bw + x] = 75;
          bg[y * bw + x] = 102;
          bb[y * bw + x] = 212;
        } else {
          br[y * bw + x] = 218;
          bg[y * bw + x] = 97;
          bb[y * bw + x] = 107;
        }
      }
    }
    const bfRep = await runBrightfieldStainWasm(br, bg, bb, bw, bh, {
      preset: 'massons_trichrome',
    });
    expect(bfRep.ruo_notice).toBe(EXPECTED_RUO);
    expect(Math.abs(bfRep.positive_area_pct - 30.0)).toBeLessThan(0.5);

    // 2. IHC Ki-67 + PD-L1 RUO verification
    const ihcRep = await runIhcScoringWasm(br, bg, bb, bw, bh, {
      params: { mode: 'ki67' },
    });
    expect(ihcRep.ruo_notice).toBe(EXPECTED_RUO);

    // 3. Cavalieri counts + masks
    const cavSections = [12, 28, 44, 52, 44, 28, 12].map((point_count, section_index) => ({
      section_index,
      point_count,
    }));
    const cavRep = await runStereologyCavalieriCountsWasm(cavSections, {
      section_spacing_um: 50,
      area_per_point_um2: 100,
      shape_factor: 4,
      smoothness: 'm1',
    });
    expect(cavRep.ruo_notice).toBe(EXPECTED_RUO);
    expect(cavRep.estimated_volume_um3).toBeCloseTo(50 * 100 * 220, 6);
    expect(cavRep.ce_m1).toBeLessThanOrEqual(cavRep.ce_m0);

    // Cavalieri mask stack (4 sections of 40x40 disk)
    const masks = new Uint8Array(4 * 40 * 40);
    for (let s = 0; s < 4; s += 1) {
      const off = s * 1600;
      for (let y = 0; y < 40; y += 1) {
        for (let x = 0; x < 40; x += 1) {
          if (Math.hypot(x - 20, y - 20) <= 12) {
            masks[off + y * 40 + x] = 1;
          }
        }
      }
    }
    const cavMaskRep = await runStereologyCavalieriMasksWasm(masks, 4, 40, 40, {
      section_spacing_um: 10,
      pixel_size_um: 1,
      grid_spacing_px: 4,
    });
    expect(cavMaskRep.ruo_notice).toBe(EXPECTED_RUO);
    expect(cavMaskRep.estimated_volume_um3).toBeGreaterThan(10_000);

    // 4. Optical Fractionator
    const fracRep = await runStereologyFractionatorWasm(
      [
        {
          section_index: 0,
          frames: [{ frame_id: 'F0', x0: 0, y0: 0, x1: 50, y1: 50, z_min: 2, z_max: 12 }],
          objects: [
            { x: 15, y: 15, radius: 2, z: 5 },
            { x: 35, y: 25, radius: 2, z: 8 },
            { x: 0.5, y: 20, radius: 2, z: 5 },
          ],
        },
        {
          section_index: 1,
          frames: [{ frame_id: 'F1', x0: 0, y0: 0, x1: 50, y1: 50, z_min: 2, z_max: 12 }],
          objects: [{ x: 25, y: 25, radius: 2, z: 7 }],
        },
      ],
      { ssf: 0.2, asf: 0.25, hsf: 0.5, smoothness: 'm1' },
    );
    expect(fracRep.ruo_notice).toBe(EXPECTED_RUO);
    expect(fracRep.total_counted_q).toBe(3);
    expect(fracRep.excluded_by_forbidden_line).toBe(1);
    expect(fracRep.estimated_total_n).toBeCloseTo(120, 9);
  });

  it('achieves exact 0-bit Native <-> WASM SHA-256 parity across Microbiology & Pathology engines', async () => {
    // 1. Kirby-Bauer golden
    const kbImg = new Float32Array(120 * 120).fill(160);
    for (let y = 0; y < 120; y += 1) {
      for (let x = 0; x < 120; x += 1) {
        const r = Math.hypot(x - 60, y - 60);
        if (r <= 15) kbImg[y * 120 + x] = 240;
        else if (r <= 40) kbImg[y * 120 + x] = 40;
      }
    }
    const kbRep = await runKirbyBauerWasm(kbImg, 120, 120, {
      pixel_size_mm: 0.2,
      disk_diameter_mm: 6.0,
      max_halo_radius_mm: 11.0,
      disks: [
        {
          disk_id: 'D1',
          antibiotic_name: 'AMP',
          center_x: 60,
          center_y: 60,
          disk_diameter_mm: 6.0,
          breakpoints: { resistant_max_mm: 13.0, susceptible_min_mm: 18.0 },
        },
      ],
    });

    // 2. Viral Plaque golden
    const vpImg = new Float32Array(100 * 100).fill(20);
    for (const [px, py] of [
      [35, 35],
      [50, 35],
      [65, 35],
      [35, 62],
      [50, 62],
      [65, 62],
    ] as const) {
      paintDisk(vpImg, 100, 100, px, py, 3.2, 220);
    }
    const vpRep = await runViralPlaqueWasm(vpImg, 100, 100, {
      single_dish_dilution_fraction: 1e-4,
      single_dish_inoculum_volume_ml: 0.2,
    });

    // 3. Organoid golden
    const oCal = new Float32Array(100 * 100).fill(10);
    const oPi = new Float32Array(100 * 100).fill(10);
    for (let y = 0; y < 100; y += 1) {
      for (let x = 0; x < 100; x += 1) {
        const r = Math.hypot(x - 50, y - 50);
        if (r <= 36) {
          if (r <= 18) {
            oCal[y * 100 + x] = 40;
            oPi[y * 100 + x] = 520;
          } else {
            oCal[y * 100 + x] = 600;
            oPi[y * 100 + x] = 30;
          }
        }
      }
    }
    const orgRep = await runOrganoidViabilityWasm(oCal, oPi, 100, 100, {
      params: { pixel_size_um: 2.0, num_radial_bins: 20 },
    });

    // 4. Brightfield Masson golden
    const br = new Float32Array(80 * 80).fill(248);
    const bg = new Float32Array(80 * 80).fill(248);
    const bb = new Float32Array(80 * 80).fill(248);
    for (let y = 10; y < 70; y += 1) {
      for (let x = 10; x < 70; x += 1) {
        if (y < 28) {
          br[y * 80 + x] = 75;
          bg[y * 80 + x] = 102;
          bb[y * 80 + x] = 212;
        } else {
          br[y * 80 + x] = 218;
          bg[y * 80 + x] = 97;
          bb[y * 80 + x] = 107;
        }
      }
    }
    const bfRep = await runBrightfieldStainWasm(br, bg, bb, 80, 80, {
      preset: 'massons_trichrome',
    });

    // 5. Cavalieri & Fractionator golden
    const cavRep = await runStereologyCavalieriCountsWasm(
      [12, 28, 44, 52, 44, 28, 12].map((point_count, section_index) => ({
        section_index,
        point_count,
      })),
      { section_spacing_um: 50, area_per_point_um2: 100, shape_factor: 4, smoothness: 'm1' },
    );

    const fracRep = await runStereologyFractionatorWasm(
      [
        {
          section_index: 0,
          frames: [{ frame_id: 'F0', x0: 0, y0: 0, x1: 50, y1: 50, z_min: 2, z_max: 12 }],
          objects: [
            { x: 15, y: 15, radius: 2, z: 5 },
            { x: 35, y: 25, radius: 2, z: 8 },
            { x: 0.5, y: 20, radius: 2, z: 5 },
          ],
        },
        {
          section_index: 1,
          frames: [{ frame_id: 'F1', x0: 0, y0: 0, x1: 50, y1: 50, z_min: 2, z_max: 12 }],
          objects: [{ x: 25, y: 25, radius: 2, z: 7 }],
        },
      ],
      { ssf: 0.2, asf: 0.25, hsf: 0.5, smoothness: 'm1' },
    );

    // Deterministic replay check
    const cavRep2 = await runStereologyCavalieriCountsWasm(
      [12, 28, 44, 52, 44, 28, 12].map((point_count, section_index) => ({
        section_index,
        point_count,
      })),
      { section_spacing_um: 50, area_per_point_um2: 100, shape_factor: 4, smoothness: 'm1' },
    );
    expect(cavRep.report_sha256).toBe(cavRep2.report_sha256);

    // Exact 0-bit golden SHA-256 assertions (pinned to native cargo test v2_micro_path)
    expect(kbRep.report_sha256).toBe(
      '68b238b08b0db2f8d2d203e425c6d58dccef408713ab78312df994b5ac7033e4',
    );
    expect(vpRep.report_sha256).toBe(
      'b2a84be9db080147ea585d0ca8b9159e3b17c7bb69199e36a3870cb82e8d90f9',
    );
    expect(orgRep.report_sha256).toBe(
      '6f1a47a78c06f7097d076597928107b2c64123b051726f69d5839817d233ab3d',
    );
    expect(bfRep.report_sha256).toBe(
      '883670ebed46dbcabe827674d4f64be7d6262ea317716924da7a7f4199069c58',
    );
    expect(cavRep.report_sha256).toBe(
      '6739b5145a4b478f0a4d17c124e0a3398958f36b2672b264065be15182308a73',
    );
    expect(fracRep.report_sha256).toBe(
      'bf0ac078bbd6f6c79c9ec47d47d52dd8de6f8ce9849ddce5468695da6422ad86',
    );

    // runEliSpotWasm throws RangeError on short channel plane instead of silent zero-padding
    await expect(runEliSpotWasm([new Float32Array(10)], 8, 8)).rejects.toThrow(RangeError);
  });
});
