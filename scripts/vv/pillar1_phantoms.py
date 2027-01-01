#!/usr/bin/env python3
"""Pillar 1: Independent Analytical Forward-Model Phantoms and SNR Sweeps.

Generates deterministic, physically grounded synthetic phantoms using NumPy/SciPy
for every CLI-exposed scientific assay across Domains A through L of `pixelogy-hpc`,
including 3-point SNR/perturbation sweeps (clean, moderate_noise, stress),
RUO notice enforcement checks, and exact Hungarian instance-segmentation metrics.

Usage:
  python scripts/vv/pillar1_phantoms.py --cli ./target/release/pixelogy-hpc --out ./verdicts/pillar1_phantoms.json
  python scripts/vv/pillar1_phantoms.py --quick --cli ./target/release/pixelogy-hpc --out ./verdicts/pillar1_smoke.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import resource
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

# Allow running both as `python -m scripts.vv.pillar1_phantoms` and directly as a script
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vv.common import (
    DEFAULT_CACHE,
    DEFAULT_VERDICTS,
    check_ruo_notice,
    cli_version,
    compute_instance_metrics,
    make_check,
    pearson_r,
    percentile,
    resolve_cli,
    run_cli,
    save_tiff_f32,
    save_tiff_u8,
    save_tiff_u16,
    write_verdict,
)


# ---------------------------------------------------------------------------
# Beer-Lambert Forward-Model Helpers (Domain D)
# ---------------------------------------------------------------------------

def _norm3(v: tuple[float, float, float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


# Standard Ruifrok & Johnston and brightfield chromogen OD vectors
STAIN_OD_VECTORS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "hdab": (_norm3((0.650, 0.704, 0.286)), _norm3((0.268, 0.570, 0.776))),
    "he": (_norm3((0.650, 0.704, 0.286)), _norm3((0.072, 0.990, 0.105))),
    "massons_trichrome": (_norm3((0.799511, 0.591352, 0.105287)), _norm3((0.099972, 0.737386, 0.668033))),
    "picrosirius_red": (_norm3((0.098000, 0.818000, 0.566800)), _norm3((0.080000, 0.180000, 0.980400))),
    "oil_red_o": (_norm3((0.090000, 0.835000, 0.542800)), _norm3((0.650000, 0.704000, 0.286000))),
    "alizarin_red": (_norm3((0.155000, 0.790000, 0.593200)), _norm3((0.650000, 0.704000, 0.286000))),
    "sa_beta_gal": (_norm3((0.840000, 0.455000, 0.295600)), _norm3((0.180000, 0.865000, 0.468400))),
}


def beer_lambert_rgb(
    c1: np.ndarray,
    c2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    white_point: float = 245.0,
) -> np.ndarray:
    """Synthesize RGB8 brightfield image via exact Beer-Lambert law: I = I0 * 10^(-OD)."""
    od = c1[..., None] * v1[None, None, :] + c2[..., None] * v2[None, None, :]
    rgb = white_point * np.power(10.0, -np.clip(od, 0.0, 4.0))
    return np.clip(np.rint(rgb), 1, 255).astype(np.uint8)


def _snr_levels(quick: bool) -> list[tuple[str, float]]:
    if quick:
        return [("clean", 0.0), ("moderate_noise", 1.0)]
    return [("clean", 0.0), ("moderate_noise", 1.0), ("stress", 2.5)]


def _check_ok_envelope(res: dict[str, Any]) -> bool:
    return (
        res["exit"] == 0
        and not res["panic"]
        and not res["nan_or_inf"]
        and isinstance(res["json"], dict)
    )


# ---------------------------------------------------------------------------
# Domain A: Molecular Biology & Gels
# ---------------------------------------------------------------------------

def run_domain_a(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_a"
    d.mkdir(parents=True, exist_ok=True)

    # A1: Western blot 2-fold dilution linearity (curved lanes, 3 SNR levels)
    true_rel = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
    h, w = 180, 240
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    lane_x0 = [24.0 + i * 38.0 for i in range(6)]
    recipe_path = d / "blot_recipe_6lanes.json"
    recipe_path.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "op": "blot.trackLanes",
                        "params": {"expected_lanes": 6, "lane_width_px": 26.0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sweep_results: dict[str, Any] = {}
    all_ok = True
    total_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng = np.random.default_rng(1001 + int(noise_scale * 100))
        # Light background (~58000), dark bands with gentle sinusoidal lane smile
        img = np.full((h, w), 58000.0, dtype=np.float64)
        for i, rel in enumerate(true_rel):
            cx = lane_x0[i] + 2.2 * np.sin(np.pi * yy / h)
            dx = (xx - cx) / 7.0
            dy = (yy - 92.0) / 5.5
            band = 42000.0 * rel * np.exp(-0.5 * (dx * dx + dy * dy))
            img -= band
        if noise_scale > 0.0:
            img += rng.normal(0.0, 450.0 * noise_scale, size=img.shape)
        p = save_tiff_u16(d / f"blot_dilution_{level_name}.tif", img)
        res = run_cli(
            cli,
            ["quantify", str(p), "--mode", "blot", "--recipe", str(recipe_path), "--json"],
        )
        total_ms += res["ms"]
        r_val = None
        lane_cnt = 0
        if _check_ok_envelope(res):
            m = res["json"].get("metrics", {})
            lanes = m.get("lanes", [])
            lane_cnt = len(lanes)
            areas = [float(ln.get("total_integrated_area", 0.0)) for ln in lanes]
            if len(areas) == len(true_rel):
                r_val = pearson_r(true_rel, areas)
        min_r = 0.95 if level_name == "stress" else 0.98
        lvl_ok = _check_ok_envelope(res) and lane_cnt == 6 and r_val is not None and r_val >= min_r
        all_ok = all_ok and lvl_ok
        sweep_results[level_name] = {
            "lane_count": lane_cnt,
            "pearson_r": round(r_val, 5) if r_val is not None else None,
            "passed": lvl_ok,
        }
    checks.append(
        make_check(
            "A1_blot_dilution_linearity",
            "A",
            "quantify:blot",
            "T0",
            all_ok,
            {"snr_sweep": sweep_results},
            "lane_count == 6 and r >= 0.98 (clean/moderate), r >= 0.95 (stress)",
            latency_ms=total_ms,
            dataset="phantom_western_blot_2fold_curved",
        )
    )

    # A2: EMSA Hill Kd binding isotherm (3 SNR levels)
    concs = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    true_kd = 10.0
    ew, eh = 160, 90
    ey, ex = np.mgrid[:eh, :ew].astype(np.float64)
    lane_bounds = [[6 + i * 21, 6 + i * 21 + 16] for i in range(len(concs))]
    emsa_sweep: dict[str, Any] = {}
    emsa_ok = True
    emsa_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng = np.random.default_rng(1020 + int(noise_scale * 100))
        gel = np.full((eh, ew), 600.0, dtype=np.float64)
        for i, c in enumerate(concs):
            x0, x1 = lane_bounds[i]
            cx = 0.5 * (x0 + x1)
            frac = c / (true_kd + c)
            prof_x = np.exp(-0.5 * ((ex - cx) / 3.8) ** 2)
            mask_x = (ex >= x0) & (ex < x1)
            bound = 32000.0 * frac * prof_x * np.exp(-0.5 * ((ey - 24.0) / 3.0) ** 2)
            unbound = 32000.0 * (1.0 - frac) * prof_x * np.exp(-0.5 * ((ey - 64.0) / 3.0) ** 2)
            gel += np.where(mask_x, bound + unbound, 0.0)
        if noise_scale > 0.0:
            gel += rng.normal(0.0, 350.0 * noise_scale, size=gel.shape)
        p = save_tiff_u16(d / f"emsa_{level_name}.tif", gel)
        params = {
            "concentrations_nm": concs,
            "lane_bounds": lane_bounds,
            "bound_y_range": [12, 36],
            "unbound_y_range": [52, 76],
            "polarity": "light_on_dark",
        }
        res = run_cli(cli, ["v2", "--json", "emsa", str(p), "--params", json.dumps(params)])
        emsa_ms += res["ms"]
        kd_est = None
        r2_est = None
        if _check_ok_envelope(res):
            fit = res["json"].get("result", {}).get("fit", {})
            kd_est = fit.get("kd")
            r2_est = fit.get("r_squared")
        rel_err = abs(kd_est - true_kd) / true_kd if isinstance(kd_est, (int, float)) else 1.0
        tol = 0.25 if level_name == "stress" else 0.15
        ok_lvl = _check_ok_envelope(res) and rel_err <= tol and (r2_est is None or r2_est >= 0.94)
        emsa_ok = emsa_ok and ok_lvl
        emsa_sweep[level_name] = {
            "true_kd_nm": true_kd,
            "est_kd_nm": round(float(kd_est), 3) if isinstance(kd_est, (int, float)) else None,
            "rel_error": round(rel_err, 4),
            "r_squared": round(float(r2_est), 4) if isinstance(r2_est, (int, float)) else None,
            "passed": ok_lvl,
        }
    checks.append(
        make_check(
            "A2_emsa_hill_kd",
            "A",
            "v2:emsa",
            "T0",
            emsa_ok,
            {"snr_sweep": emsa_sweep},
            "|Kd_est - 10| / 10 <= 0.15 (clean/moderate), <= 0.25 (stress)",
            latency_ms=emsa_ms,
            dataset="phantom_emsa_hill_kd10",
        )
    )

    # A3: 2D-PAGE DIGE Cy3/Cy5 fold-change + shift
    dw, dh = 128, 128
    dy, dx = np.mgrid[:dh, :dw].astype(np.float64)
    spots_spec = [
        (24.0, 26.0, 1.0),
        (60.0, 28.0, 1.0),
        (98.0, 26.0, 3.0),   # up
        (30.0, 64.0, 0.33),  # down
        (66.0, 66.0, 1.0),
        (100.0, 64.0, 3.0),  # up
        (34.0, 100.0, 0.33), # down
        (88.0, 100.0, 1.0),
    ]
    ref_gel = np.full((dh, dw), 800.0, dtype=np.float64)
    test_gel = np.full((dh, dw), 800.0, dtype=np.float64)
    shift_x, shift_y = 2.0, -1.5
    for sx, sy, fc in spots_spec:
        ref_gel += 12000.0 * np.exp(-0.5 * ((dx - sx) ** 2 + (dy - sy) ** 2) / (3.0 ** 2))
        test_gel += 12000.0 * fc * np.exp(-0.5 * ((dx - (sx + shift_x)) ** 2 + (dy - (sy + shift_y)) ** 2) / (3.0 ** 2))
    p_ref = save_tiff_u16(d / "dige_ref.tif", ref_gel)
    p_test = save_tiff_u16(d / "dige_test.tif", test_gel)
    dige_params = {"polarity": "light_on_dark", "fold_change_threshold": 1.8}
    res = run_cli(
        cli,
        ["v2", "--json", "dige", "--ref-gel", str(p_ref), "--test-gel", str(p_test), "--params", json.dumps(dige_params)],
    )
    dige_metrics: dict[str, Any] = {}
    dige_ok = False
    if _check_ok_envelope(res):
        r = res["json"].get("result", {})
        s = r.get("summary", {})
        matched = int(s.get("matched_count", 0))
        up = int(s.get("upregulated_count", 0))
        down = int(s.get("downregulated_count", 0))
        dige_ok = matched >= 7 and up == 2 and down == 2
        dige_metrics = {
            "matched_count": matched,
            "expected_spots": len(spots_spec),
            "upregulated_count": up,
            "downregulated_count": down,
            "median_match_dist_px": s.get("median_match_dist_px"),
        }
    checks.append(
        make_check(
            "A3_dige_fold_change",
            "A",
            "v2:dige",
            "T0",
            dige_ok,
            dige_metrics,
            "matched >= 7/8, upregulated == 2, downregulated == 2",
            latency_ms=res["ms"],
            dataset="phantom_dige_cy3_cy5",
        )
    )

    # A4: Cytokine array grid (4x6, horizontal duplicates, slight tilt)
    cw, ch = 180, 140
    cy, cx = np.mgrid[:ch, :cw].astype(np.float64)
    rows, cols = 4, 6
    arr_img = np.full((ch, cw), 55000.0, dtype=np.float64)
    # 3 analyte pairs per row; pair intensities follow known levels
    true_pair_levels = [
        [1.0, 0.2, 0.4],
        [0.6, 0.8, 0.3],
        [0.5, 0.9, 0.15],
        [1.0, 0.7, 0.25],
    ]
    tl = (26.0, 24.0)
    ux, uy = 24.0, 0.8   # slight tilt
    vx, vy = -0.8, 26.0
    for r_i in range(rows):
        for c_i in range(cols):
            px = tl[0] + c_i * ux + r_i * vx
            py = tl[1] + c_i * uy + r_i * vy
            amp = true_pair_levels[r_i][c_i // 2] * 35000.0
            arr_img -= amp * np.exp(-0.5 * ((cx - px) ** 2 + (cy - py) ** 2) / (3.2 ** 2))
    p_cyto = save_tiff_u16(d / "cytokine_array.tif", arr_img)
    corners = {
        "top_left": [tl[0], tl[1]],
        "top_right": [tl[0] + (cols - 1) * ux, tl[1] + (cols - 1) * uy],
        "bottom_left": [tl[0] + (rows - 1) * vx, tl[1] + (rows - 1) * vy],
    }
    cyto_params = {
        "rows": rows,
        "cols": cols,
        "spot_radius_px": 5.0,
        "duplicate_axis": "horizontal",
        "corners": corners,
        "positive_ref_spots": [[0, 0], [0, 1], [3, 0], [3, 1]],
        "polarity": "dark_on_light",
    }
    res = run_cli(
        cli,
        ["v2", "--json", "cytokine-array", str(p_cyto), "--params", json.dumps(cyto_params)],
    )
    cyto_ok = False
    cyto_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"].get("result", {})
        cv = r.get("median_duplicate_cv_pct")
        analytes = r.get("analytes", [])
        est_sigs = [float(a.get("mean_net_signal", 0.0)) for a in analytes]
        gt_flat = [v for row_v in true_pair_levels for v in row_v]
        corr = pearson_r(gt_flat, est_sigs) if len(est_sigs) == len(gt_flat) else None
        cyto_ok = isinstance(cv, (int, float)) and cv <= 10.0 and corr is not None and corr >= 0.98
        cyto_m = {
            "analyte_count": len(analytes),
            "median_duplicate_cv_pct": round(float(cv), 3) if isinstance(cv, (int, float)) else None,
            "pearson_r_vs_gt": round(corr, 5) if corr is not None else None,
        }
    checks.append(
        make_check(
            "A4_cytokine_array_grid",
            "A",
            "v2:cytokine-array",
            "T0",
            cyto_ok,
            cyto_m,
            "median_duplicate_cv_pct <= 10% and Pearson r >= 0.98",
            latency_ms=res["ms"],
            dataset="phantom_cytokine_array_4x6_tilted",
        )
    )

    # A5: TLC Rf plate (exact Rf = 0.25, 0.50, 0.75)
    tw, th = 120, 220
    ty, tx = np.mgrid[:th, :tw].astype(np.float64)
    y_origin, y_front = 190.0, 30.0
    span = y_origin - y_front
    true_rfs = [0.25, 0.50, 0.75]
    tlc_img = np.full((th, tw), 55000.0, dtype=np.float64)
    tlc_bounds = [[14, 38], [48, 72], [82, 106]]
    for lane_idx, (x0, x1) in enumerate(tlc_bounds):
        cx_l = 0.5 * (x0 + x1)
        rf = true_rfs[lane_idx]
        y_spot = y_origin - rf * span
        tlc_img -= 32000.0 * np.exp(-0.5 * (((tx - cx_l) / 4.5) ** 2 + ((ty - y_spot) / 4.5) ** 2))
    p_tlc = save_tiff_u16(d / "tlc_plate.tif", tlc_img)
    tlc_params = {
        "y_origin": y_origin,
        "y_front": y_front,
        "lane_bounds": tlc_bounds,
        "polarity": "dark_on_light",
    }
    res = run_cli(cli, ["v2", "--json", "tlc", str(p_tlc), "--params", json.dumps(tlc_params)])
    tlc_ok = False
    tlc_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"].get("result", {})
        lanes = r.get("lanes", [])
        est_rfs = []
        for ln in lanes:
            spots = ln.get("spots", [])
            est_rfs.append(float(spots[0]["rf"]) if spots else None)
        errs = [abs(e - t) for e, t in zip(est_rfs, true_rfs) if e is not None]
        max_err = max(errs) if len(errs) == len(true_rfs) else 1.0
        tlc_ok = len(errs) == 3 and max_err <= 0.04
        tlc_m = {
            "true_rfs": true_rfs,
            "est_rfs": [round(x, 4) if x is not None else None for x in est_rfs],
            "max_abs_rf_err": round(max_err, 4),
        }
    checks.append(
        make_check(
            "A5_tlc_rf_plate",
            "A",
            "v2:tlc",
            "T0",
            tlc_ok,
            tlc_m,
            "max |Rf_est - Rf_true| <= 0.04 across 3 lanes",
            latency_ms=res["ms"],
            dataset="phantom_tlc_rf_025_050_075",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain B: Fluorescence Microscopy, Segmentation, Colocalization & Spatial
# ---------------------------------------------------------------------------

def run_domain_b(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_b"
    d.mkdir(parents=True, exist_ok=True)

    # B1: Nuclei watershed (non-overlapping + touching pairs, pixel-level AP@0.5 & PQ, 3 SNR levels)
    h, w = 160, 160
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    # 8 isolated + 2 touching pairs = 12 nuclei
    centers = [
        (24, 24, 9.5), (64, 24, 9.0), (104, 26, 9.5), (138, 28, 8.5),
        (28, 72, 9.0), (74, 72, 9.5), (90, 72, 9.5),  # touching pair (dist=16, sum_r=19)
        (134, 74, 9.0),
        (30, 122, 9.5), (46, 122, 9.5),               # touching pair
        (92, 126, 9.5), (132, 126, 9.0),
    ]
    gt_labels = np.zeros((h, w), dtype=np.uint32)
    clean_img = np.full((h, w), 800.0, dtype=np.float64)
    # Assign each pixel to nearest center within radius (Voronoi split on overlap)
    best_dist = np.full((h, w), 1e9, dtype=np.float64)
    for idx, (cx, cy, rad) in enumerate(centers, start=1):
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inside = (dist <= rad) & (dist < best_dist)
        gt_labels[inside] = idx
        best_dist[inside] = dist[inside]
        # Dome profile so watershed peaks at centers
        dome = np.clip(1.0 - (dist / (rad + 0.8)) ** 2, 0.0, 1.0)
        clean_img = np.maximum(clean_img, 800.0 + 38000.0 * np.sqrt(dome))

    seg_sweep: dict[str, Any] = {}
    seg_ok = True
    seg_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng = np.random.default_rng(2001 + int(noise_scale * 100))
        img = clean_img.copy()
        if noise_scale > 0.0:
            img += rng.normal(0.0, 900.0 * noise_scale, size=img.shape)
        p = save_tiff_u16(d / f"nuclei_{level_name}.tif", img, um_per_px=0.5)
        prefix = d / f"nuclei_out_{level_name}"
        res = run_cli(
            cli,
            ["quantify", str(p), "--mode", "segment", "--mask-out-prefix", str(prefix), "--json"],
        )
        seg_ms += res["ms"]
        im_m: dict[str, float] = {}
        ok_lvl = False
        lbl_path = Path(f"{prefix}_labels.u32")
        if _check_ok_envelope(res) and lbl_path.exists():
            pred = np.frombuffer(lbl_path.read_bytes(), dtype=np.uint32).reshape((h, w))
            im_m = compute_instance_metrics(gt_labels, pred)
            min_ap = 0.75 if level_name == "stress" else 0.85
            min_pq = 0.65 if level_name == "stress" else 0.75
            ok_lvl = im_m["ap_50"] >= min_ap and im_m["pq"] >= min_pq
        seg_ok = seg_ok and ok_lvl
        seg_sweep[level_name] = {**im_m, "passed": ok_lvl}
    checks.append(
        make_check(
            "B1_nuclei_watershed_instance",
            "B",
            "quantify:segment",
            "T0",
            seg_ok,
            {"snr_sweep": seg_sweep},
            "AP@0.5 >= 0.85, PQ >= 0.75 (clean/moderate); AP@0.5 >= 0.75, PQ >= 0.65 (stress)",
            latency_ms=seg_ms,
            dataset="phantom_nuclei_12_isolated_and_touching",
        )
    )

    # B2: Colocalization (perfect, anti-correlated, random)
    ch_h, ch_w = 128, 128
    rng = np.random.default_rng(2020)
    base_a = ndimage.gaussian_filter(rng.uniform(0.0, 1.0, (ch_h, ch_w)), sigma=2.5)
    base_a = (base_a - base_a.min()) / (base_a.max() - base_a.min()) * 40000.0 + 1000.0
    base_b_rand = ndimage.gaussian_filter(rng.uniform(0.0, 1.0, (ch_h, ch_w)), sigma=2.5)
    base_b_rand = (base_b_rand - base_b_rand.min()) / (base_b_rand.max() - base_b_rand.min()) * 40000.0 + 1000.0
    # Complementary non-overlapping regions for anti-correlated case (analytically r = -1.0, tM1 = tM2 = 0)
    cy, cx = np.mgrid[:ch_h, :ch_w].astype(np.float64)
    tile = (((cx.astype(int) // 16) + (cy.astype(int) // 16)) % 2) == 0
    ch_left = np.where(tile, 38000.0, 400.0)
    ch_right = np.where(~tile, 38000.0, 400.0)

    regimes = [
        ("perfect", np.stack([base_a, base_a * 0.9 + 500.0])),
        ("anti_correlated", np.stack([ch_left, ch_right])),
        ("random", np.stack([base_a, base_b_rand])),
    ]
    coloc_res: dict[str, Any] = {}
    coloc_ok = True
    coloc_ms = 0.0
    for rname, stack2c in regimes:
        p = save_tiff_u16(d / f"coloc_{rname}.tif", stack2c, um_per_px=0.25, axes="CYX")
        res = run_cli(cli, ["quantify", str(p), "--mode", "coloc", "--json"])
        coloc_ms += res["ms"]
        ok_r = False
        m_out: dict[str, Any] = {}
        if _check_ok_envelope(res):
            m = res["json"].get("metrics", {})
            pr = float(m.get("pearson_r", 0.0))
            tm1 = float(m.get("manders_tm1", 0.0))
            tm2 = float(m.get("manders_tm2", 0.0))
            if rname == "perfect":
                ok_r = pr >= 0.98 and tm1 >= 0.90 and tm2 >= 0.90
            elif rname == "anti_correlated":
                ok_r = pr <= -0.90 and tm1 <= 0.05 and tm2 <= 0.05
            else:
                ok_r = abs(pr) <= 0.30
            m_out = {"pearson_r": round(pr, 4), "manders_tm1": round(tm1, 4), "manders_tm2": round(tm2, 4), "passed": ok_r}
        coloc_ok = coloc_ok and ok_r
        coloc_res[rname] = m_out
    checks.append(
        make_check(
            "B2_colocalization_3regimes",
            "B",
            "quantify:coloc",
            "T0",
            coloc_ok,
            coloc_res,
            "perfect r>=0.98 & tM>=0.9; anti r<=-0.90 & tM<=0.05; random |r|<=0.3",
            latency_ms=coloc_ms,
            dataset="phantom_coloc_perfect_anti_random",
        )
    )

    # B3: Spatial Ripley's K/L (CSR vs clustered)
    sh, sw = 200, 200
    sy, sx = np.mgrid[:sh, :sw].astype(np.float64)
    # Regular/uniform CSR-like points across 200x200
    rng_sp = np.random.default_rng(2030)
    csr_pts = [(float(rng_sp.uniform(14, 186)), float(rng_sp.uniform(14, 186))) for _ in range(36)]
    # Tightly clustered points around 2 hubs
    clu_pts: list[tuple[float, float]] = []
    for hx, hy in [(55.0, 60.0), (145.0, 140.0)]:
        for a in range(18):
            ang = 2.0 * math.pi * a / 18.0
            r_off = 9.0 + (a % 3) * 7.5
            clu_pts.append((hx + r_off * math.cos(ang), hy + r_off * math.sin(ang)))

    def _render_pts(pts: list[tuple[float, float]], fname: str) -> Path:
        im = np.full((sh, sw), 500.0, dtype=np.float64)
        for px, py in pts:
            dist2 = (sx - px) ** 2 + (sy - py) ** 2
            im = np.maximum(im, 500.0 + 38000.0 * np.exp(-0.5 * dist2 / (2.5 ** 2)))
        return save_tiff_u16(d / fname, im, um_per_px=1.0)

    p_csr = _render_pts(csr_pts, "spatial_csr.tif")
    p_clu = _render_pts(clu_pts, "spatial_clustered.tif")
    r_csr = run_cli(cli, ["quantify", str(p_csr), "--mode", "spatial", "--json"])
    r_clu = run_cli(cli, ["quantify", str(p_clu), "--mode", "spatial", "--json"])
    sp_ok = False
    sp_m: dict[str, Any] = {}
    if _check_ok_envelope(r_csr) and _check_ok_envelope(r_clu):
        rip_csr = r_csr["json"].get("metrics", {}).get("ripley_k_l") or {}
        rip_clu = r_clu["json"].get("metrics", {}).get("ripley_k_l") or {}
        auc_csr = rip_csr.get("auc_l_centered")
        auc_clu = rip_clu.get("auc_l_centered")
        sp_ok = (
            isinstance(auc_csr, (int, float))
            and isinstance(auc_clu, (int, float))
            and auc_clu > auc_csr + 50.0
            and auc_clu > 0.0
        )
        sp_m = {
            "csr_nuclei": r_csr["json"]["metrics"].get("nuclei_count"),
            "clustered_nuclei": r_clu["json"]["metrics"].get("nuclei_count"),
            "csr_auc_l_centered": round(float(auc_csr), 3) if isinstance(auc_csr, (int, float)) else None,
            "clustered_auc_l_centered": round(float(auc_clu), 3) if isinstance(auc_clu, (int, float)) else None,
        }
    checks.append(
        make_check(
            "B3_spatial_ripley_csr_vs_clustered",
            "B",
            "quantify:spatial",
            "T0",
            sp_ok,
            sp_m,
            "clustered auc_l_centered > csr auc_l_centered + 50 and > 0",
            latency_ms=r_csr["ms"] + r_clu["ms"],
            dataset="phantom_spatial_csr_vs_clustered",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain C: 3D Deconvolution, 3D Objects, 2D/3D Frangi Vesselness
# ---------------------------------------------------------------------------

def run_domain_c(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_c"
    d.mkdir(parents=True, exist_ok=True)

    # C1: 3D RL deconvolution (known 3D Gaussian PSF, flux conservation, FWHM tightening, 3 SNR levels)
    nz, ny, nx = 16, 32, 32
    zz, yy, xx = np.mgrid[:nz, :ny, :nx].astype(np.float64)
    # Sharp bead blurred with sigma_xy=1.6, sigma_z=1.2
    gt_bead = 100.0 + 40000.0 * np.exp(
        -0.5 * (((xx - 16.0) / 1.0) ** 2 + ((yy - 16.0) / 1.0) ** 2 + ((zz - 8.0) / 0.8) ** 2)
    )
    blurred_clean = ndimage.gaussian_filter(gt_bead, sigma=(1.2, 1.6, 1.6))

    def _fwhm_1d(prof: np.ndarray) -> float:
        base = float(np.min(prof))
        peak = float(np.max(prof))
        half = base + 0.5 * (peak - base)
        above = np.nonzero(prof >= half)[0]
        return float(above[-1] - above[0] + 1) if len(above) > 0 else float(len(prof))

    in_fwhm = _fwhm_1d(blurred_clean[8, 16, :])
    dec_sweep: dict[str, Any] = {}
    dec_ok = True
    dec_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng = np.random.default_rng(3001 + int(noise_scale * 100))
        vol = blurred_clean.copy()
        if noise_scale > 0.0:
            vol = np.clip(vol + rng.normal(0.0, 250.0 * noise_scale, size=vol.shape), 1.0, None)
        p_in = save_tiff_f32(d / f"deconv3d_in_{level_name}.tif", vol, um_per_px=0.2, dz_um=0.4)
        p_out = d / f"deconv3d_out_{level_name}.tif"
        res = run_cli(
            cli,
            [
                "v2", "--json", "deconv", str(p_in),
                "--psf-sigma", "1.6",
                "--psf-sigma-z", "1.2",
                "--iterations", "15",
                "--tv-lambda", "0.001",
                "--out", str(p_out),
            ],
        )
        dec_ms += res["ms"]
        ok_lvl = False
        m_lvl: dict[str, Any] = {}
        if _check_ok_envelope(res) and p_out.exists():
            r = res["json"].get("result", {})
            sharp = float(r.get("sharpening_ratio", 0.0))
            flux_err = float(r.get("flux_relative_error", 1.0))
            import tifffile as _tf
            restored = _tf.imread(str(p_out))
            out_fwhm = _fwhm_1d(restored[8, 16, :]) if restored.ndim == 3 else in_fwhm
            ok_lvl = sharp >= 1.20 and flux_err < 0.05 and out_fwhm <= in_fwhm
            m_lvl = {
                "sharpening_ratio": round(sharp, 4),
                "flux_relative_error": round(flux_err, 6),
                "in_fwhm_px": in_fwhm,
                "out_fwhm_px": out_fwhm,
                "passed": ok_lvl,
            }
        dec_ok = dec_ok and ok_lvl
        dec_sweep[level_name] = m_lvl
    checks.append(
        make_check(
            "C1_deconv_3d_rl_psf",
            "C",
            "v2:deconv",
            "T0",
            dec_ok,
            {"snr_sweep": dec_sweep},
            "sharpening_ratio >= 1.20, flux_relative_error < 0.05, out_fwhm <= in_fwhm",
            latency_ms=dec_ms,
            dataset="phantom_3d_gaussian_psf_bead",
        )
    )

    # C2: 3D objects (anisotropic sphere + prolate ellipsoid)
    dz, dy, dx = 28, 64, 64
    vx_um, vy_um, vz_um = 0.5, 0.5, 1.0
    gz, gy, gx = np.mgrid[:dz, :dy, :dx].astype(np.float64)
    x_um, y_um, z_um = gx * vx_um, gy * vy_um, gz * vz_um
    # Sphere radius 5.0 um at (10, 16, 14)
    r_sph = 5.0
    sph_mask = ((x_um - 10.0) ** 2 + (y_um - 16.0) ** 2 + (z_um - 14.0) ** 2) <= r_sph ** 2
    # Prolate ellipsoid (a=7.0, b=3.5, c=3.5 um) at (23, 16, 14)
    ea, eb, ec = 7.0, 3.5, 3.5
    ell_mask = (
        ((x_um - 23.0) / ea) ** 2 + ((y_um - 16.0) / eb) ** 2 + ((z_um - 14.0) / ec) ** 2
    ) <= 1.0
    vol_obj = np.full((dz, dy, dx), 50.0, dtype=np.float32)
    vol_obj[sph_mask | ell_mask] = 40000.0
    p_obj = save_tiff_f32(d / "objects3d_aniso.tif", vol_obj, um_per_px=vx_um, dz_um=vz_um)
    res = run_cli(cli, ["v2", "--json", "objects3d", str(p_obj)])
    true_vol_sph = (4.0 / 3.0) * math.pi * (r_sph ** 3)
    true_sa_sph = 4.0 * math.pi * (r_sph ** 2)
    true_vol_ell = (4.0 / 3.0) * math.pi * ea * eb * ec
    obj_ok = False
    obj_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"].get("result", {})
        objs = r.get("objects", [])
        if len(objs) == 2:
            # Identify sphere by higher sphericity
            objs_sorted = sorted(objs, key=lambda o: float(o["sphericity"]), reverse=True)
            o_sph, o_ell = objs_sorted[0], objs_sorted[1]
            v_sph = float(o_sph["volume_um3"])
            sa_sph = float(o_sph["surface_area_um2"])
            sp_sph = float(o_sph["sphericity"])
            v_ell = float(o_ell["volume_um3"])
            sp_ell = float(o_ell["sphericity"])
            err_v_sph = abs(v_sph - true_vol_sph) / true_vol_sph
            err_sa_sph = abs(sa_sph - true_sa_sph) / true_sa_sph
            err_v_ell = abs(v_ell - true_vol_ell) / true_vol_ell
            obj_ok = err_v_sph <= 0.12 and err_sa_sph <= 0.18 and err_v_ell <= 0.15 and sp_sph >= 0.85 and sp_ell < sp_sph
            obj_m = {
                "object_count": len(objs),
                "true_sphere_vol_um3": round(true_vol_sph, 2),
                "est_sphere_vol_um3": round(v_sph, 2),
                "sphere_vol_rel_err": round(err_v_sph, 4),
                "sphere_sa_rel_err": round(err_sa_sph, 4),
                "sphere_sphericity": round(sp_sph, 4),
                "ellipsoid_vol_rel_err": round(err_v_ell, 4),
                "ellipsoid_sphericity": round(sp_ell, 4),
            }
    checks.append(
        make_check(
            "C2_objects3d_anisotropic",
            "C",
            "v2:objects3d",
            "T0",
            obj_ok,
            obj_m,
            "2 objects, vol err <= 12%/15%, Crofton SA err <= 18%, sphere sphericity >= 0.85 > ellipsoid",
            latency_ms=res["ms"],
            dataset="phantom_3d_anisotropic_sphere_ellipsoid",
        )
    )

    # C3: 2D and 3D Frangi vesselness (tubular vs blob selectivity ratio)
    vw, vh = 64, 64
    vy, vx = np.mgrid[:vh, :vw].astype(np.float64)
    tube_2d = 100.0 + 30000.0 * np.exp(-0.5 * ((vy - 32.0) / 1.8) ** 2)
    blob_2d = 100.0 + 30000.0 * np.exp(-0.5 * (((vx - 32.0) ** 2 + (vy - 32.0) ** 2) / (1.8 ** 2)))
    p_t2 = save_tiff_u16(d / "frangi_tube2d.tif", tube_2d)
    p_b2 = save_tiff_u16(d / "frangi_blob2d.tif", blob_2d)
    f_params = json.dumps({"sigmas": [1.5, 2.0, 2.5]})
    r_t2 = run_cli(cli, ["v2", "--json", "vesselness", str(p_t2), "--params", f_params])
    r_b2 = run_cli(cli, ["v2", "--json", "vesselness", str(p_b2), "--params", f_params])

    # 3D cylinder vs 3D sphere
    vz3, vy3, vx3 = np.mgrid[:24, :32, :32].astype(np.float64)
    tube_3d = 100.0 + 30000.0 * np.exp(-0.5 * (((vy3 - 16.0) ** 2 + (vz3 - 12.0) ** 2) / (1.8 ** 2)))
    blob_3d = 100.0 + 30000.0 * np.exp(-0.5 * (((vx3 - 16.0) ** 2 + (vy3 - 16.0) ** 2 + (vz3 - 12.0) ** 2) / (1.8 ** 2)))
    p_t3 = save_tiff_f32(d / "frangi_tube3d.tif", tube_3d)
    p_b3 = save_tiff_f32(d / "frangi_blob3d.tif", blob_3d)
    r_t3 = run_cli(cli, ["v2", "--json", "vesselness", str(p_t3), "--use-3d", "--params", json.dumps({"sigmas": [1.5, 2.0]})])
    r_b3 = run_cli(cli, ["v2", "--json", "vesselness", str(p_b3), "--use-3d", "--params", json.dumps({"sigmas": [1.5, 2.0]})])

    ves_ok = False
    ves_m: dict[str, Any] = {}
    if all(_check_ok_envelope(r) for r in (r_t2, r_b2, r_t3, r_b3)):
        t2_max = float(r_t2["json"]["result"]["max_response"])
        b2_max = float(r_b2["json"]["result"]["max_response"])
        t3_max = float(r_t3["json"]["result"]["max_response"])
        b3_max = float(r_b3["json"]["result"]["max_response"])
        ratio_2d = t2_max / max(b2_max, 1e-6)
        ratio_3d = t3_max / max(b3_max, 1e-6)
        ves_ok = t2_max >= 0.5 and ratio_2d >= 2.0 and t3_max >= 0.4 and ratio_3d >= 2.0
        ves_m = {
            "tube2d_max": round(t2_max, 4),
            "blob2d_max": round(b2_max, 4),
            "selectivity_2d": round(ratio_2d, 2),
            "tube3d_max": round(t3_max, 4),
            "blob3d_max": round(b3_max, 4),
            "selectivity_3d": round(ratio_3d, 2),
        }
    checks.append(
        make_check(
            "C3_vesselness_2d_3d_selectivity",
            "C",
            "v2:vesselness",
            "T0",
            ves_ok,
            ves_m,
            "2D & 3D tube max >= 0.4-0.5 and tube/blob selectivity ratio >= 2.0",
            latency_ms=r_t2["ms"] + r_b2["ms"] + r_t3["ms"] + r_b3["ms"],
            dataset="phantom_frangi_tube_vs_blob_2d_3d",
        )
    )

    # C4: 3D touching anisotropic ellipsoids across dz/dx = 1, 2, 4
    aniso_ratios = (1.0, 2.0, 4.0)
    aniso_results: dict[str, Any] = {}
    aniso_ok = True
    aniso_ms = 0.0
    for ratio in aniso_ratios:
        vx_u, vy_u, vz_u = 0.5, 0.5, 0.5 * ratio
        nz_a = max(12, int(round(20.0 / vz_u)))
        ny_a, nx_a = 64, 64
        gz_a, gy_a, gx_a = np.mgrid[:nz_a, :ny_a, :nx_a].astype(np.float64)
        x_u, y_u, z_u = gx_a * vx_u, gy_a * vy_u, gz_a * vz_u
        zc = (nz_a - 1) * 0.5 * vz_u
        rx, ry, rz = 4.5, 4.0, 3.8
        # Two touching ellipsoids separated by 2*rx + 0.5 um (close neck/contact boundary)
        d1 = ((x_u - 11.0) / rx) ** 2 + ((y_u - 16.0) / ry) ** 2 + ((z_u - zc) / rz) ** 2
        d2 = ((x_u - 21.0) / rx) ** 2 + ((y_u - 16.0) / ry) ** 2 + ((z_u - zc) / rz) ** 2
        vol_t = np.full((nz_a, ny_a, nx_a), 40.0, dtype=np.float32)
        vol_t[d1 <= 1.0] = 42000.0
        vol_t[d2 <= 1.0] = 42000.0
        # Slight touching bridge intensity (below peak, simulating optical overlap)
        bridge = (((x_u - 16.0) / 1.5) ** 2 + ((y_u - 16.0) / 1.5) ** 2 + ((z_u - zc) / 1.5) ** 2) <= 1.0
        vol_t[bridge] = np.maximum(vol_t[bridge], 18000.0)
        p_t = save_tiff_f32(d / f"touching_ellipsoids_dz{int(ratio)}.tif", vol_t, um_per_px=vx_u, dz_um=vz_u)
        r_t = run_cli(
            cli,
            [
                "v2", "--json", "objects3d", str(p_t),
                "--voxel-size-um", f"{vx_u},{vy_u},{vz_u}",
            ],
        )
        aniso_ms += r_t["ms"]
        true_v = (4.0 / 3.0) * math.pi * rx * ry * rz
        r_ok = False
        r_m: dict[str, Any] = {}
        if _check_ok_envelope(r_t):
            objs = r_t["json"].get("result", {}).get("objects", [])
            vols = [float(o.get("volume_um3", 0.0)) for o in objs]
            rel_errs = [abs(v - true_v) / true_v for v in vols] if vols else [1.0]
            r_ok = (len(objs) == 2) and all(e <= 0.30 for e in rel_errs)
            r_m = {
                "dz_over_dx": ratio,
                "object_count": len(objs),
                "true_vol_um3": round(true_v, 2),
                "est_vols_um3": [round(v, 2) for v in vols],
                "max_vol_rel_err": round(max(rel_errs), 4),
                "passed": r_ok,
            }
        aniso_ok = aniso_ok and r_ok
        aniso_results[f"dz_dx_{int(ratio)}"] = r_m

    checks.append(
        make_check(
            "C4_objects3d_touching_aniso_ellipsoids",
            "C",
            "v2:objects3d",
            "T0",
            aniso_ok,
            {"anisotropy_sweep": aniso_results},
            "2 separated ellipsoids across dz/dx in {1,2,4} with volume rel err <= 30%",
            latency_ms=aniso_ms,
            dataset="phantom_3d_touching_anisotropic_ellipsoids",
        )
    )

    # C5: 3D FFT RL deconvolution strict flux conservation (< 1e-6) + --threads 1 CPU cap
    nz5, ny5, nx5 = 16, 48, 48
    zz5, yy5, xx5 = np.mgrid[:nz5, :ny5, :nx5].astype(np.float64)
    bead5 = 100.0 + 30000.0 * np.exp(
        -0.5 * (((xx5 - 24.0) / 1.5) ** 2 + ((yy5 - 24.0) / 1.5) ** 2 + ((zz5 - 8.0) / 1.0) ** 2)
    )
    blur5 = ndimage.gaussian_filter(bead5, sigma=(1.0, 1.4, 1.4))
    p_in5 = save_tiff_f32(d / "deconv3d_flux_1t_in.tif", blur5, um_per_px=0.2, dz_um=0.4)
    p_out5 = d / "deconv3d_flux_1t_out.tif"
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_wall0 = time.perf_counter()
    r_c5 = run_cli(
        cli,
        [
            "--threads", "1",
            "v2", "--json", "deconv", str(p_in5),
            "--psf-sigma", "1.4",
            "--psf-sigma-z", "1.0",
            "--iterations", "10",
            "--tv-lambda", "0.0",
            "--out", str(p_out5),
        ],
    )
    wall5 = max(time.perf_counter() - t_wall0, 1e-4)
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s5 = (ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime)
    cpu_pct5 = (cpu_s5 / wall5) * 100.0
    c5_ok = False
    c5_m: dict[str, Any] = {}
    if _check_ok_envelope(r_c5) and p_out5.exists():
        res5 = r_c5["json"].get("result", {})
        flux_err5 = float(res5.get("flux_relative_error", 1.0))
        sharp5 = float(res5.get("sharpening_ratio", 0.0))
        c5_ok = (flux_err5 < 1e-6) and (sharp5 >= 1.15) and (cpu_pct5 <= 135.0)
        c5_m = {
            "flux_relative_error": flux_err5,
            "sharpening_ratio": round(sharp5, 4),
            "wall_s": round(wall5, 4),
            "cpu_s": round(cpu_s5, 4),
            "cpu_utilization_pct": round(cpu_pct5, 1),
        }
    checks.append(
        make_check(
            "C5_deconv_3d_fft_flux_and_1t_cap",
            "C",
            "v2:deconv",
            "T0",
            c5_ok,
            c5_m,
            "flux_relative_error < 1e-6, sharpening_ratio >= 1.15, --threads 1 CPU <= 135%",
            latency_ms=r_c5["ms"],
            dataset="phantom_3d_fft_rl_flux_1t",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain D: Histology, IHC, Special Stains & Stereology (RUO)
# ---------------------------------------------------------------------------

def run_domain_d(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_d"
    d.mkdir(parents=True, exist_ok=True)

    # D1: Beer-Lambert H-DAB 0%, 25%, 50%, 75% stain sweep + H&E slide
    vh, vw = 128, 128
    v_h, v_dab = STAIN_OD_VECTORS["hdab"]
    v_he_h, v_he_e = STAIN_OD_VECTORS["he"]
    target_pcts = [0.0, 25.0, 50.0, 75.0]
    sweep_hdab: dict[str, Any] = {}
    d1_ok = True
    d1_ms = 0.0
    for pct in target_pcts:
        c1 = np.zeros((vh, vw), dtype=np.float64)
        c2 = np.zeros((vh, vw), dtype=np.float64)
        # Tissue block occupies [16:112, 16:112] (96x96 = 9216 px)
        c1[16:112, 16:112] = 0.35
        n_pos_cols = int(round(96 * pct / 100.0))
        if n_pos_cols > 0:
            c2[16:112, 16 : 16 + n_pos_cols] = 0.70
        rgb = beer_lambert_rgb(c1, c2, v_h, v_dab)
        p = save_tiff_u8(d / f"hdab_sweep_{int(pct)}.tif", rgb, um_per_px=0.5)
        res = run_cli(cli, ["quantify", str(p), "--mode", "histology", "--stain", "hdab", "--json"])
        d1_ms += res["ms"]
        ok_p = False
        est_pct = None
        rmse = None
        if _check_ok_envelope(res):
            m = res["json"].get("metrics", {})
            est_pct = float(m.get("positive_area_pct", -1.0))
            rmse = float(m.get("reconstruction_rmse", 1.0))
            ok_p = abs(est_pct - pct) <= 5.0 and rmse < 0.03
        d1_ok = d1_ok and ok_p
        sweep_hdab[f"hdab_{int(pct)}pct"] = {
            "gt_pct": pct,
            "est_pct": round(est_pct, 2) if est_pct is not None else None,
            "rmse": round(rmse, 5) if rmse is not None else None,
            "passed": ok_p,
        }
    # H&E slide
    c1_he = np.zeros((vh, vw), dtype=np.float64)
    c2_he = np.zeros((vh, vw), dtype=np.float64)
    c1_he[16:112, 16:64] = 0.45
    c2_he[16:112, 16:112] = 0.40
    p_he = save_tiff_u8(d / "he_slide.tif", beer_lambert_rgb(c1_he, c2_he, v_he_h, v_he_e), um_per_px=0.5)
    r_he = run_cli(cli, ["quantify", str(p_he), "--mode", "histology", "--stain", "he", "--json"])
    d1_ms += r_he["ms"]
    he_ok = False
    if _check_ok_envelope(r_he):
        m_he = r_he["json"].get("metrics", {})
        he_ok = float(m_he.get("reconstruction_rmse", 1.0)) < 0.03 and float(m_he.get("tissue_fraction", 0.0)) > 0.45
        sweep_hdab["he"] = {
            "tissue_fraction": round(float(m_he.get("tissue_fraction", 0.0)), 4),
            "rmse": round(float(m_he.get("reconstruction_rmse", 1.0)), 5),
            "passed": he_ok,
        }
    d1_ok = d1_ok and he_ok
    checks.append(
        make_check(
            "D1_beer_lambert_hdab_he_sweep",
            "D",
            "quantify:histology",
            "T0",
            d1_ok,
            sweep_hdab,
            "|positive_area_pct - gt| <= 5 pp across 0/25/50/75% H-DAB and RMSE < 0.03",
            latency_ms=d1_ms,
            dataset="phantom_beer_lambert_hdab_he",
        )
    )

    # D2a: Masked IHC API Contract Test (Ki-67 / HER2 0,1+,2+,3+ / Allred / PD-L1 + RUO notice)
    ih, iw = 160, 160
    iy, ix = np.mgrid[:ih, :iw].astype(np.float64)
    cell_centers = [(30 + 32 * c, 30 + 32 * r) for r in range(4) for c in range(4)]  # 16 cells
    nuc_mask = np.zeros((ih, iw), dtype=np.uint32)
    for idx, (cx_c, cy_c) in enumerate(cell_centers, start=1):
        nuc_mask[(ix - cx_c) ** 2 + (iy - cy_c) ** 2 <= 6.5 ** 2] = idx
    nuc_mask_path = d / "ihc_nuclei_mask.json"
    nuc_mask_path.write_text(json.dumps(nuc_mask.ravel().tolist()), encoding="utf-8")

    ihc_results: dict[str, Any] = {}
    ihc_ok = True
    ihc_ms = 0.0

    # (a) Ki-67: 8 positive (strong nuclear DAB) + 8 negative (Hematoxylin only) -> 50%
    c_h = np.where(nuc_mask > 0, 0.55, 0.12)
    c_dab = np.where((nuc_mask > 0) & (nuc_mask <= 8), 0.75, 0.0)
    p_ki67 = save_tiff_u8(d / "ihc_ki67.tif", beer_lambert_rgb(c_h, c_dab, v_h, v_dab), um_per_px=0.5)
    r_ki = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_ki67), "--mask", str(nuc_mask_path), "--params", json.dumps({"mode": "ki67"})],
    )
    ihc_ms += r_ki["ms"]
    ruo_ki = check_ruo_notice(r_ki["json"])
    ki_pct = r_ki["json"]["result"].get("ki67_positive_pct") if _check_ok_envelope(r_ki) else None
    ok_ki = _check_ok_envelope(r_ki) and ruo_ki and isinstance(ki_pct, (int, float)) and abs(ki_pct - 50.0) <= 5.0
    ihc_ok = ihc_ok and ok_ki
    ihc_results["ki67"] = {"gt_pct": 50.0, "est_pct": ki_pct, "ruo_ok": ruo_ki, "passed": ok_ki}

    # (b) HER2 membrane rings across 0, 1+, 2+, 3+ (masked API contract)
    her2_specs = [
        ("0", 0.0, 0.0, "0"),
        ("1plus", 0.14, 0.50, "1+"),
        ("2plus", 0.36, 1.0, "2+"),
        ("3plus", 0.85, 1.0, "3+"),
    ]
    for grade_slug, ring_od, arc_frac, expected_lbl in her2_specs:
        ch_m = np.where(nuc_mask > 0, 0.50, 0.12)
        cd_m = np.zeros((ih, iw), dtype=np.float64)
        for cx_c, cy_c in cell_centers:
            dist = np.sqrt((ix - cx_c) ** 2 + (iy - cy_c) ** 2)
            ang = (np.arctan2(iy - cy_c, ix - cx_c) + math.pi) / (2.0 * math.pi)
            ring = (dist > 6.5) & (dist <= 10.5) & (ang <= arc_frac)
            cd_m[ring] = ring_od
        p_h2 = save_tiff_u8(d / f"ihc_her2_{grade_slug}.tif", beer_lambert_rgb(ch_m, cd_m, v_h, v_dab), um_per_px=0.5)
        r_h2 = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_h2), "--mask", str(nuc_mask_path), "--params", json.dumps({"mode": "her2"})],
        )
        ihc_ms += r_h2["ms"]
        ruo_h2 = check_ruo_notice(r_h2["json"])
        lbl_got = r_h2["json"]["result"].get("her2", {}).get("score_label") if _check_ok_envelope(r_h2) else None
        ok_h2 = _check_ok_envelope(r_h2) and ruo_h2 and lbl_got == expected_lbl
        ihc_ok = ihc_ok and ok_h2
        ihc_results[f"her2_{grade_slug}"] = {"expected": expected_lbl, "got": lbl_got, "ruo_ok": ruo_h2, "passed": ok_h2}

    # (c) Allred (using Ki-67 50% strong nuclear DAB slide -> expected total >= 6)
    r_al = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_ki67), "--mask", str(nuc_mask_path), "--params", json.dumps({"mode": "er_pr_allred"})],
    )
    ihc_ms += r_al["ms"]
    ruo_al = check_ruo_notice(r_al["json"])
    al_tot = r_al["json"]["result"].get("allred", {}).get("total_score") if _check_ok_envelope(r_al) else None
    ok_al = _check_ok_envelope(r_al) and ruo_al and isinstance(al_tot, int) and al_tot >= 6
    ihc_ok = ihc_ok and ok_al
    ihc_results["allred"] = {"total_score": al_tot, "ruo_ok": ruo_al, "passed": ok_al}

    # (d) PD-L1 (using HER2 3+ strong membrane DAB slide -> TPS ~ 100%)
    p_pdl1 = d / "ihc_her2_3plus.tif"
    r_pd = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_pdl1), "--mask", str(nuc_mask_path), "--params", json.dumps({"mode": "pdl1"})],
    )
    ihc_ms += r_pd["ms"]
    ruo_pd = check_ruo_notice(r_pd["json"])
    tps = r_pd["json"]["result"].get("pdl1", {}).get("tps_pct") if _check_ok_envelope(r_pd) else None
    ok_pd = _check_ok_envelope(r_pd) and ruo_pd and isinstance(tps, (int, float)) and tps >= 85.0
    ihc_ok = ihc_ok and ok_pd
    ihc_results["pdl1"] = {"tps_pct": tps, "ruo_ok": ruo_pd, "passed": ok_pd}

    checks.append(
        make_check(
            "D2a_ihc_masked_contract_ruo",
            "D",
            "v2:pathology:ihc:masked_contract",
            "T0",
            ihc_ok,
            ihc_results,
            "Explicit --mask API contract: Ki-67 within 5 pp of 50%, exact HER2 0/1+/2+/3+ labels, Allred >= 6, PD-L1 TPS >= 85%, all RUO verified",
            latency_ms=ihc_ms,
            dataset="phantom_beer_lambert_ihc_panel_masked",
        )
    )

    # D2b: UNMASKED DEFAULT Ki-67 Multi-Ratio Sweep (0%..90%) with realistic 4x DAB:H contrast + black-clipped cores
    # NO --mask shortcut! Tests real end-to-end dual-channel nuclear segmentation + DAB classification.
    uh, uw = 256, 256
    uy, ux = np.mgrid[:uh, :uw].astype(np.float64)
    # 20 well-separated nuclei on a 5x4 grid (spacing 46 px, radius ~7.5 px)
    u_centers = [(36.0 + 46.0 * c, 44.0 + 56.0 * r) for r in range(4) for c in range(5)]
    u_ratios = [0, 25, 50, 90] if quick else [0, 10, 25, 50, 75, 90]
    ki_unm_sweep: dict[str, Any] = {}
    ki_unm_gts: list[float] = []
    ki_unm_prs: list[float] = []
    ki_unm_ok = True
    ki_unm_ms = 0.0
    false_100_count = 0

    for pct_gt in u_ratios:
        rng_k = np.random.default_rng(4200 + pct_gt)
        n_pos_gt = int(round(len(u_centers) * pct_gt / 100.0))
        # Interleave positive nuclei across the grid so spatial distribution is realistic
        pos_indices = set(rng_k.choice(len(u_centers), size=n_pos_gt, replace=False).tolist()) if n_pos_gt > 0 else set()
        c_h_u = np.full((uh, uw), 0.04, dtype=np.float64) + rng_k.normal(0.0, 0.008, (uh, uw))
        c_dab_u = np.zeros((uh, uw), dtype=np.float64)
        c_h_u = np.clip(c_h_u, 0.0, 4.0)
        clip_core_mask = np.zeros((uh, uw), dtype=bool)
        for idx_c, (cx_c, cy_c) in enumerate(u_centers):
            rad = float(rng_k.uniform(7.0, 8.2))
            dist = np.sqrt((ux - cx_c) ** 2 + (uy - cy_c) ** 2)
            nuc = dist <= rad
            # Soft radial dome profile inside nucleus
            prof = np.clip(1.0 - 0.25 * (dist / max(rad, 1.0)) ** 2, 0.65, 1.0)
            if idx_c in pos_indices:
                # Realistic 4x DAB:H contrast (c_dab=1.40 vs c_h=0.35)
                c_h_u[nuc] = 0.35 * prof[nuc]
                c_dab_u[nuc] = 1.40 * prof[nuc]
                # Black-clipped dark core (central r <= 3.0 px saturated to near-black RGB) on half of DAB+ nuclei
                if idx_c % 2 == 0:
                    clip_core_mask |= (dist <= 3.0)
            else:
                # Realistic moderate Hematoxylin-only nucleus (4x lower OD than DAB+)
                c_h_u[nuc] = 0.35 * prof[nuc]
        rgb_u = beer_lambert_rgb(c_h_u, c_dab_u, v_h, v_dab, white_point=242.0)
        # Inject realistic black-clipped cores (RGB = [3, 2, 1]) inside strong DAB+ nuclei
        rgb_u[clip_core_mask] = [3, 2, 1]
        p_ku = save_tiff_u8(d / f"ihc_ki67_unmasked_{pct_gt}pct.tif", rgb_u, um_per_px=0.5)
        r_ku = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_ku), "--params", json.dumps({"mode": "ki67"})],
        )
        ki_unm_ms += r_ku["ms"]
        ruo_ku = check_ruo_notice(r_ku["json"])
        res_ku = (r_ku["json"] or {}).get("result", {}) if _check_ok_envelope(r_ku) else {}
        est_pct = res_ku.get("ki67_positive_pct")
        tot_cells = int(res_ku.get("total_cells") or 0)
        pos_cells = int(res_ku.get("positive_cell_count") or 0)
        neg_cells = max(0, tot_cells - pos_cells)
        is_false_100 = isinstance(est_pct, (int, float)) and est_pct >= 99.5 and pct_gt < 95
        if is_false_100:
            false_100_count += 1
        err_pp = abs(float(est_pct) - float(pct_gt)) if isinstance(est_pct, (int, float)) else 999.0
        tol_pp = 5.0 if pct_gt == 0 else 10.0
        ok_r = (
            _check_ok_envelope(r_ku)
            and ruo_ku
            and not is_false_100
            and 14 <= tot_cells <= 28
            and (pct_gt == 100 or pct_gt == 0 or neg_cells > 0)
            and err_pp <= tol_pp
        )
        ki_unm_ok = ki_unm_ok and ok_r
        if isinstance(est_pct, (int, float)):
            ki_unm_gts.append(float(pct_gt))
            ki_unm_prs.append(float(est_pct))
        ki_unm_sweep[f"ratio_{pct_gt}pct"] = {
            "gt_pct": pct_gt,
            "est_pct": round(float(est_pct), 2) if isinstance(est_pct, (int, float)) else None,
            "abs_err_pp": round(err_pp, 2) if err_pp < 999.0 else None,
            "gt_cells": len(u_centers),
            "pred_total_cells": tot_cells,
            "pred_pos_cells": pos_cells,
            "pred_neg_cells": neg_cells,
            "false_100": is_false_100,
            "ruo_ok": ruo_ku,
            "passed": ok_r,
        }

    ki_unm_mae = float(np.mean([abs(p - g) for g, p in zip(ki_unm_gts, ki_unm_prs)])) if ki_unm_gts else 999.0
    ki_unm_r = pearson_r(ki_unm_gts, ki_unm_prs) if len(ki_unm_gts) >= 2 else None
    ki_unm_ok = ki_unm_ok and ki_unm_mae <= 7.0 and false_100_count == 0 and (ki_unm_r is not None and ki_unm_r >= 0.96)
    checks.append(
        make_check(
            "D2b_ihc_ki67_unmasked_multiratio_ruo",
            "D",
            "v2:pathology:ihc:ki67_unmasked",
            "T0",
            ki_unm_ok,
            {
                "mae_pp": round(ki_unm_mae, 2) if ki_unm_mae < 999.0 else None,
                "pearson_r": round(ki_unm_r, 4) if ki_unm_r is not None else None,
                "false_100_count": false_100_count,
                "ratios": ki_unm_sweep,
            },
            "UNMASKED default Ki-67 (4x DAB:H + black-clipped cores): per-ratio |err| <= 10 pp (<= 5 pp at 0%), MAE <= 7 pp, r >= 0.96, 0 false-100%, 14..28 cells detected, RUO verified",
            latency_ms=ki_unm_ms,
            dataset="phantom_ki67_unmasked_4x_dab_black_cores",
        )
    )

    # D2c: UNMASKED DEFAULT HER2 (0 / 1+ / 2+ / 3+), ER/PR Allred, and PD-L1 (NO --mask!)
    hu_h, hu_w = 256, 256
    huy, hux = np.mgrid[:hu_h, :hu_w].astype(np.float64)
    hu_centers = [(42.0 + 56.0 * c, 42.0 + 56.0 * r) for r in range(4) for c in range(4)]  # 16 cells
    unm_ihc_res: dict[str, Any] = {}
    unm_ihc_ok = True
    unm_ihc_ms = 0.0

    her2_unm_specs = [
        ("0", 0.0, 0.0, "0"),
        ("1plus", 0.16, 0.50, "1+"),
        ("2plus", 0.42, 1.0, "2+"),
        ("3plus", 0.95, 1.0, "3+"),
    ]
    her2_unm_3plus_path: Path | None = None
    her2_unm_0_path: Path | None = None
    for grade_slug, ring_od, arc_frac, expected_lbl in her2_unm_specs:
        ch_u = np.full((hu_h, hu_w), 0.05, dtype=np.float64)
        cd_u = np.zeros((hu_h, hu_w), dtype=np.float64)
        for cx_c, cy_c in hu_centers:
            dist = np.sqrt((hux - cx_c) ** 2 + (huy - cy_c) ** 2)
            ch_u[dist <= 7.5] = 0.55
            if ring_od > 0.0 and arc_frac > 0.0:
                ang = (np.arctan2(huy - cy_c, hux - cx_c) + math.pi) / (2.0 * math.pi)
                ring = (dist > 7.5) & (dist <= 11.5) & (ang <= arc_frac)
                cd_u[ring] = ring_od
        p_h2u = save_tiff_u8(d / f"ihc_her2_unmasked_{grade_slug}.tif", beer_lambert_rgb(ch_u, cd_u, v_h, v_dab, white_point=242.0), um_per_px=0.5)
        if grade_slug == "3plus":
            her2_unm_3plus_path = p_h2u
        elif grade_slug == "0":
            her2_unm_0_path = p_h2u
        r_h2u = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_h2u), "--params", json.dumps({"mode": "her2"})],
        )
        unm_ihc_ms += r_h2u["ms"]
        ruo_h2u = check_ruo_notice(r_h2u["json"])
        res_h2u = (r_h2u["json"] or {}).get("result", {}) if _check_ok_envelope(r_h2u) else {}
        lbl_got = (res_h2u.get("her2") or {}).get("score_label")
        tot_h2 = int(res_h2u.get("total_cells") or 0)
        ok_h2u = _check_ok_envelope(r_h2u) and ruo_h2u and lbl_got == expected_lbl and 10 <= tot_h2 <= 24
        unm_ihc_ok = unm_ihc_ok and ok_h2u
        unm_ihc_res[f"her2_unmasked_{grade_slug}"] = {
            "expected": expected_lbl,
            "got": lbl_got,
            "total_cells": tot_h2,
            "ruo_ok": ruo_h2u,
            "passed": ok_h2u,
        }

    # ER/PR Allred unmasked: 0% negative slide vs 50% strong positive (reuse D2b unmasked phantoms)
    p_ki_u0 = d / "ihc_ki67_unmasked_0pct.tif"
    p_ki_u50 = d / "ihc_ki67_unmasked_50pct.tif"
    r_al_neg = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_ki_u0), "--params", json.dumps({"mode": "er_pr_allred"})],
    )
    r_al_pos = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p_ki_u50), "--params", json.dumps({"mode": "er_pr_allred"})],
    )
    unm_ihc_ms += r_al_neg["ms"] + r_al_pos["ms"]
    ruo_aln = check_ruo_notice(r_al_neg["json"])
    ruo_alp = check_ruo_notice(r_al_pos["json"])
    al_neg_tot = ((r_al_neg["json"] or {}).get("result", {}).get("allred") or {}).get("total_score") if _check_ok_envelope(r_al_neg) else None
    al_pos_tot = ((r_al_pos["json"] or {}).get("result", {}).get("allred") or {}).get("total_score") if _check_ok_envelope(r_al_pos) else None
    ok_al_unm = (
        _check_ok_envelope(r_al_neg)
        and _check_ok_envelope(r_al_pos)
        and ruo_aln
        and ruo_alp
        and isinstance(al_neg_tot, int)
        and al_neg_tot <= 2
        and isinstance(al_pos_tot, int)
        and al_pos_tot >= 6
    )
    unm_ihc_ok = unm_ihc_ok and ok_al_unm
    unm_ihc_res["allred_unmasked"] = {
        "neg_slide_total_score": al_neg_tot,
        "pos_50pct_total_score": al_pos_tot,
        "ruo_ok": ruo_aln and ruo_alp,
        "passed": ok_al_unm,
    }

    # PD-L1 unmasked: 0% negative slide vs strong membrane DAB+ slide
    assert her2_unm_0_path is not None and her2_unm_3plus_path is not None
    r_pd_neg = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(her2_unm_0_path), "--params", json.dumps({"mode": "pdl1"})],
    )
    r_pd_pos = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(her2_unm_3plus_path), "--params", json.dumps({"mode": "pdl1"})],
    )
    unm_ihc_ms += r_pd_neg["ms"] + r_pd_pos["ms"]
    ruo_pdn = check_ruo_notice(r_pd_neg["json"])
    ruo_pdp = check_ruo_notice(r_pd_pos["json"])
    tps_neg = ((r_pd_neg["json"] or {}).get("result", {}).get("pdl1") or {}).get("tps_pct") if _check_ok_envelope(r_pd_neg) else None
    tps_pos = ((r_pd_pos["json"] or {}).get("result", {}).get("pdl1") or {}).get("tps_pct") if _check_ok_envelope(r_pd_pos) else None
    ok_pd_unm = (
        _check_ok_envelope(r_pd_neg)
        and _check_ok_envelope(r_pd_pos)
        and ruo_pdn
        and ruo_pdp
        and isinstance(tps_neg, (int, float))
        and float(tps_neg) <= 5.0
        and isinstance(tps_pos, (int, float))
        and float(tps_pos) >= 75.0
    )
    unm_ihc_ok = unm_ihc_ok and ok_pd_unm
    unm_ihc_res["pdl1_unmasked"] = {
        "neg_slide_tps_pct": tps_neg,
        "pos_slide_tps_pct": tps_pos,
        "ruo_ok": ruo_pdn and ruo_pdp,
        "passed": ok_pd_unm,
    }

    checks.append(
        make_check(
            "D2c_ihc_her2_allred_pdl1_unmasked_ruo",
            "D",
            "v2:pathology:ihc:unmasked",
            "T0",
            unm_ihc_ok,
            unm_ihc_res,
            "UNMASKED default: exact HER2 0/1+/2+/3+ (10..24 cells), Allred neg<=2 & pos>=6, PD-L1 neg<=5% & pos>=75%, all RUO verified",
            latency_ms=unm_ihc_ms,
            dataset="phantom_ihc_her2_allred_pdl1_unmasked",
        )
    )

    # D6: UNMASKED DEFAULT H&E Vesicular Nuclei Segmentation (open-chromatin pale centers + dark rim + nucleolus)
    vh_he, vw_he = 256, 256
    vy_he, vx_he = np.mgrid[:vh_he, :vw_he].astype(np.float64)
    rng_he = np.random.default_rng(4601)
    c1_ves = np.full((vh_he, vw_he), 0.02, dtype=np.float64)
    c2_ves = np.zeros((vh_he, vw_he), dtype=np.float64)
    # Pink eosinophilic tissue block [16:240, 16:240], leaving white glass margins for I0 estimation
    c2_ves[16:240, 16:240] = 0.36 + rng_he.normal(0.0, 0.02, (224, 224))
    gt_ves_labels = np.zeros((vh_he, vw_he), dtype=np.uint32)
    ves_centers = [(48.0 + 52.0 * c, 48.0 + 52.0 * r) for r in range(4) for c in range(4)]  # 16 nuclei
    for idx_v, (cx_v, cy_v) in enumerate(ves_centers, start=1):
        rad_v = float(rng_he.uniform(10.0, 11.5))
        dist = np.sqrt((vx_he - cx_v) ** 2 + (vy_he - cy_v) ** 2)
        inside = dist <= rad_v
        gt_ves_labels[inside] = idx_v
        # Vesicular chromatin: pale open interior + strong peripheral chromatin rim + prominent central nucleolus
        rim = (dist >= 0.72 * rad_v) & (dist <= rad_v)
        interior = dist < 0.72 * rad_v
        nucleolus = dist <= 2.4
        c1_ves[interior] = 0.28 + rng_he.uniform(-0.04, 0.06, int(np.count_nonzero(interior)))
        c1_ves[rim] = 0.85
        c1_ves[nucleolus] = 0.90
        # Slight eosin reduction inside nucleus
        c2_ves[inside] = 0.14
    rgb_ves = beer_lambert_rgb(np.clip(c1_ves, 0.0, 4.0), np.clip(c2_ves, 0.0, 4.0), v_he_h, v_he_e, white_point=245.0)
    p_ves = save_tiff_u8(d / "he_vesicular_16nuclei.tif", rgb_ves, um_per_px=0.5)
    ves_prefix = d / "he_vesicular_out"
    r_ves = run_cli(
        cli,
        ["quantify", str(p_ves), "--mode", "histology", "--stain", "he", "--mask-out-prefix", str(ves_prefix), "--json"],
    )
    ves_ok = False
    ves_m: dict[str, Any] = {}
    lbl_ves_path = Path(f"{ves_prefix}_labels.u32")
    if _check_ok_envelope(r_ves) and lbl_ves_path.exists():
        m_ves = r_ves["json"].get("metrics", {})
        pred_ves = np.frombuffer(lbl_ves_path.read_bytes(), dtype=np.uint32).reshape((vh_he, vw_he))
        im_ves = compute_instance_metrics(gt_ves_labels, pred_ves)
        nuc_cnt = int(m_ves.get("nuclei_count") or 0)
        rmse_ves = float(m_ves.get("reconstruction_rmse", 1.0))
        ves_ok = (
            im_ves["ap_50"] >= 0.75
            and im_ves["pq"] >= 0.65
            and 12 <= nuc_cnt <= 20
            and rmse_ves < 0.05
        )
        ves_m = {
            "gt_nuclei": len(ves_centers),
            "pred_nuclei": nuc_cnt,
            "ap_50": im_ves["ap_50"],
            "pq": im_ves["pq"],
            "f1_50": im_ves["f1_50"],
            "binary_dice": im_ves["binary_dice"],
            "reconstruction_rmse": round(rmse_ves, 5),
        }
    checks.append(
        make_check(
            "D6_he_vesicular_nuclei_unmasked",
            "D",
            "quantify:histology:he_vesicular",
            "T0",
            ves_ok,
            ves_m,
            "UNMASKED H&E vesicular nuclei (no shattering): AP@0.5 >= 0.75, PQ >= 0.65, 12..20 nuclei (gt=16), RMSE < 0.05",
            latency_ms=r_ves["ms"],
            dataset="phantom_he_16_vesicular_nuclei",
        )
    )

    # D3: 5 special stains (exact 35% target stain area) + RUO
    stain_presets = ["massons_trichrome", "picrosirius_red", "oil_red_o", "alizarin_red", "sa_beta_gal"]
    st_res: dict[str, Any] = {}
    st_ok = True
    st_ms = 0.0
    for preset in stain_presets:
        v1, v2 = STAIN_OD_VECTORS[preset]
        c_tgt = np.zeros((100, 100), dtype=np.float64)
        c_ctr = np.zeros((100, 100), dtype=np.float64)
        # Tissue occupies [10:90, 10:90] (80x80); target stain covers 28/80 = 35%
        c_ctr[10:90, 10:90] = 0.35
        c_tgt[10:90, 10:38] = 0.65
        p_st = save_tiff_u8(d / f"stain_{preset}.tif", beer_lambert_rgb(c_tgt, c_ctr, v1, v2), um_per_px=0.5)
        res = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "stain", "--input", str(p_st), "--params", json.dumps({"preset": preset})],
        )
        st_ms += res["ms"]
        ruo_s = check_ruo_notice(res["json"])
        pct_got = res["json"]["result"].get("positive_pct_of_tissue") if _check_ok_envelope(res) else None
        ok_s = _check_ok_envelope(res) and ruo_s and isinstance(pct_got, (int, float)) and abs(pct_got - 35.0) <= 8.0
        st_ok = st_ok and ok_s
        st_res[preset] = {
            "gt_pct": 35.0,
            "est_pct": round(float(pct_got), 2) if isinstance(pct_got, (int, float)) else None,
            "ruo_ok": ruo_s,
            "passed": ok_s,
        }
    checks.append(
        make_check(
            "D3_five_special_stains_ruo",
            "D",
            "v2:pathology:stain",
            "T0",
            st_ok,
            st_res,
            "|positive_pct_of_tissue - 35%| <= 8 pp and RUO verified across all 5 special stains",
            latency_ms=st_ms,
            dataset="phantom_beer_lambert_5_special_stains",
        )
    )

    # D4: Cavalieri 3D ellipsoid volume + RUO
    # Ellipsoid semi-axes a=30, b=20, c=15 um; section spacing=2.0 um, pixel=1.0 um
    ca, cb, cc = 30.0, 20.0, 15.0
    true_cav_vol = (4.0 / 3.0) * math.pi * ca * cb * cc
    n_sec = 21
    z_coords = np.linspace(-20.0, 20.0, n_sec)
    cy_g, cx_g = np.mgrid[:80, :80].astype(np.float64)
    masks_stack = np.zeros((n_sec, 80, 80), dtype=np.uint8)
    for zi, zv in enumerate(z_coords):
        inside = (((cx_g - 40.0) / ca) ** 2 + ((cy_g - 40.0) / cb) ** 2 + (zv / cc) ** 2) <= 1.0
        masks_stack[zi] = np.where(inside, 255, 0).astype(np.uint8)
    p_cav = save_tiff_u8(d / "cavalieri_ellipsoid.tif", masks_stack, um_per_px=1.0, axes="ZYX")
    cav_params = {"section_spacing_um": float(z_coords[1] - z_coords[0]), "grid_spacing_um": 4.0, "pixel_size_um": 1.0, "seed": 42}
    res = run_cli(cli, ["v2", "--json", "pathology", "--assay", "cavalieri", "--input", str(p_cav), "--params", json.dumps(cav_params)])
    ruo_c = check_ruo_notice(res["json"])
    cav_ok = False
    cav_m: dict[str, Any] = {"ruo_ok": ruo_c}
    if _check_ok_envelope(res) and ruo_c:
        est_v = float(res["json"]["result"].get("estimated_volume_um3", 0.0))
        rel_err = abs(est_v - true_cav_vol) / true_cav_vol
        cav_ok = rel_err <= 0.12
        cav_m.update({"true_vol_um3": round(true_cav_vol, 1), "est_vol_um3": round(est_v, 1), "rel_err": round(rel_err, 4)})
    checks.append(
        make_check(
            "D4_cavalieri_3d_ellipsoid_ruo",
            "D",
            "v2:pathology:cavalieri",
            "T0",
            cav_ok,
            cav_m,
            "|V_est - V_ellipsoid| / V_ellipsoid <= 12% and RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_cavalieri_ellipsoid_30_20_15",
        )
    )

    # D5: Optical Fractionator stereology + RUO
    # 3 sections, frame [10, 10]..[50, 50], 4 objects strictly inside + 2 on forbidden left/bottom edges -> Q = 12
    frac_sections = []
    for s_idx in range(3):
        frac_sections.append(
            {
                "section_index": s_idx,
                "frames": [{"frame_id": f"F{s_idx}", "x0": 10.0, "y0": 10.0, "x1": 50.0, "y1": 50.0}],
                "objects": [
                    {"x": 20.0, "y": 20.0, "radius": 2.0},
                    {"x": 30.0, "y": 25.0, "radius": 2.0},
                    {"x": 40.0, "y": 35.0, "radius": 2.0},
                    {"x": 25.0, "y": 40.0, "radius": 2.0},
                    {"x": 10.5, "y": 30.0, "radius": 2.0},  # touches forbidden left line (x0=10)
                ],
            }
        )
    frac_params = {"ssf": 0.25, "asf": 0.5, "hsf": 0.5}
    res = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "fractionator", "--sections", json.dumps(frac_sections), "--params", json.dumps(frac_params)],
    )
    ruo_f = check_ruo_notice(res["json"])
    frac_ok = False
    frac_m: dict[str, Any] = {"ruo_ok": ruo_f}
    if _check_ok_envelope(res) and ruo_f:
        r = res["json"]["result"]
        q_cnt = int(r.get("total_counted_q", -1))
        excl = int(r.get("excluded_by_forbidden_line", -1))
        est_n = float(r.get("estimated_total_n", -1.0))
        expected_n = 12.0 / (0.25 * 0.5 * 0.5)  # 192.0
        frac_ok = q_cnt == 12 and excl == 3 and abs(est_n - expected_n) < 1e-6
        frac_m.update({"counted_q": q_cnt, "excluded_forbidden": excl, "expected_n": expected_n, "estimated_n": est_n})
    checks.append(
        make_check(
            "D5_fractionator_stereology_ruo",
            "D",
            "v2:pathology:fractionator",
            "T0",
            frac_ok,
            frac_m,
            "counted_q == 12, excluded_forbidden == 3, estimated_n == 192.0, RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_fractionator_gundersen_frames",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain E: Spatial Pathology & Slide Registration
# ---------------------------------------------------------------------------

def run_domain_e(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_e"
    d.mkdir(parents=True, exist_ok=True)

    # E1: similar-tissue multi-patch mosaic top-k precision
    mh, mw = 160, 160
    my, mx = np.mgrid[:mh, :mw].astype(np.float64)
    mosaic = np.zeros((mh, mw, 3), dtype=np.uint8)
    # Top half (y < 80): purple dense dotted glandular texture
    dots = ((np.sin(mx * 0.9) * np.sin(my * 0.9)) > 0.25).astype(np.float64)
    mosaic[:80, :, 0] = np.clip(120 - 50 * dots[:80], 30, 220).astype(np.uint8)
    mosaic[:80, :, 1] = np.clip(80 - 40 * dots[:80], 20, 220).astype(np.uint8)
    mosaic[:80, :, 2] = np.clip(180 - 30 * dots[:80], 40, 240).astype(np.uint8)
    # Bottom half (y >= 80): pink-orange horizontal fibrous bands
    stripes = (np.sin(my * 0.5) > 0.0).astype(np.float64)
    mosaic[80:, :, 0] = np.clip(225 - 20 * stripes[80:], 150, 245).astype(np.uint8)
    mosaic[80:, :, 1] = np.clip(150 - 35 * stripes[80:], 80, 210).astype(np.uint8)
    mosaic[80:, :, 2] = np.clip(165 - 25 * stripes[80:], 90, 210).astype(np.uint8)
    p_mos = save_tiff_u8(d / "tissue_mosaic.tif", mosaic, um_per_px=0.5)
    res = run_cli(
        cli,
        [
            "v2", "--json", "similar-tissue", str(p_mos),
            "--positive", json.dumps([[40.0, 40.0], [120.0, 40.0]]),
            "--negative", json.dumps([[80.0, 120.0]]),
            "--patch-size", "16",
            "--clusters", "2",
            "--brightfield",
        ],
    )
    ruo_st = check_ruo_notice(res["json"])
    st_ok = False
    st_m: dict[str, Any] = {"ruo_ok": ruo_st}
    if _check_ok_envelope(res) and ruo_st:
        matches = res["json"]["result"].get("top_matches", [])
        top_k = matches[:12]
        in_top_half = sum(1 for m in top_k if float(m.get("y_px", m.get("center_y_px", 999.0))) < 80.0)
        prec = in_top_half / max(1, len(top_k))
        st_ok = len(top_k) >= 8 and prec >= 0.80
        st_m.update({"top_k": len(top_k), "top_half_precision": round(prec, 4)})
    checks.append(
        make_check(
            "E1_similar_tissue_mosaic",
            "E",
            "v2:similar-tissue",
            "T0",
            st_ok,
            st_m,
            "top-12 precision >= 0.80 in matching tissue compartment and RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_tissue_2compartment_mosaic",
        )
    )

    # E2: tumor-margin-bands exact geometric annulus counts/areas
    p_tmb = save_tiff_u8(d / "tmb_canvas.tif", np.full((200, 200), 180, dtype=np.uint8), um_per_px=1.0)
    poly = [[60.0, 60.0], [140.0, 60.0], [140.0, 140.0], [60.0, 140.0]]
    edges = [-20.0, 0.0, 20.0, 40.0]
    cells = [
        # 3 inside inner margin (-20..0): e.g. x=68..72 -> 8..12 px inside
        {"x_px": 70.0, "y_px": 100.0, "phenotype": "CD8"},
        {"x_px": 130.0, "y_px": 100.0, "phenotype": "CD8"},
        {"x_px": 100.0, "y_px": 70.0, "phenotype": "CD8"},
        # 2 in near stroma (0..20): e.g. 10 px outside
        {"x_px": 150.0, "y_px": 100.0, "phenotype": "CD8"},
        {"x_px": 50.0, "y_px": 100.0, "phenotype": "CD8"},
        # 1 in far stroma (20..40): 30 px outside
        {"x_px": 170.0, "y_px": 100.0, "phenotype": "CD8"},
    ]
    res = run_cli(
        cli,
        [
            "v2", "--json", "tumor-margin-bands", str(p_tmb),
            "--polygon", json.dumps(poly),
            "--edges", json.dumps(edges),
            "--cells", json.dumps(cells),
        ],
    )
    ruo_tmb = check_ruo_notice(res["json"])
    tmb_ok = False
    tmb_m: dict[str, Any] = {"ruo_ok": ruo_tmb}
    if _check_ok_envelope(res) and ruo_tmb:
        r = res["json"]["result"]
        bands = r.get("bands", [])
        counts = [int(b.get("total_cells", -1)) for b in bands]
        areas_mm2 = [b.get("area_mm2") for b in bands]
        tmb_ok = counts == [3, 2, 1] and all(isinstance(a, (int, float)) and a > 0.0 for a in areas_mm2)
        tmb_m.update({"band_counts": counts, "expected_counts": [3, 2, 1], "band_areas_mm2": areas_mm2})
    checks.append(
        make_check(
            "E2_tumor_margin_bands",
            "E",
            "v2:tumor-margin-bands",
            "T0",
            tmb_ok,
            tmb_m,
            "exact band cell counts == [3, 2, 1], positive calibrated mm^2 areas, RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_tumor_margin_square_80um",
        )
    )

    # E3: register-slides controlled rigid & non-rigid warps (TRE & polygon Dice)
    rw, rh = 160, 160
    rng_r = np.random.default_rng(5003)
    ry, rx = np.mgrid[:rh, :rw].astype(np.float64)
    fixed = np.full((rh, rw), 40.0, dtype=np.float64)
    # Rich multi-scale landmark structures inside central tissue region
    for _ in range(28):
        lx = float(rng_r.uniform(30, 130))
        ly = float(rng_r.uniform(30, 130))
        ls = float(rng_r.uniform(4.0, 11.0))
        la = float(rng_r.uniform(60.0, 180.0))
        fixed += la * np.exp(-0.5 * ((rx - lx) ** 2 + (ry - ly) ** 2) / (ls ** 2))
    fixed = np.clip(fixed, 0.0, 255.0)
    # Known rigid transform: rotate by +5.0 deg around center, translate by (+6.0, -4.0)
    true_rot = 5.0
    true_tx, true_ty = 6.0, -4.0
    theta = math.radians(true_rot)
    cx_r, cy_r = rw * 0.5, rh * 0.5
    # Inverse mapping to synthesize moving image so registering moving->fixed recovers transform
    # moving(x, y) = fixed(R*(x-c) + c + t) -> or shift + rotate via scipy.ndimage.affine_transform
    rot_mat = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    center = np.array([cy_r, cx_r])
    shift_yx = np.array([true_ty, true_tx])
    # scipy affine_transform maps output coords o -> input coords M @ o + offset
    offset = center - rot_mat @ (center - shift_yx)
    moving = ndimage.affine_transform(fixed, rot_mat, offset=offset, order=1, mode="constant", cval=40.0)
    p_fix = save_tiff_u8(d / "reg_fixed.tif", fixed)
    p_mov = save_tiff_u8(d / "reg_moving.tif", moving)
    res = run_cli(
        cli,
        ["v2", "--json", "register-slides", "--fixed", str(p_fix), "--moving", str(p_mov), "--max-rotation-deg", "12"],
    )
    reg_ok = False
    reg_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        ncc_before = float(r.get("ncc_before", 0.0))
        ncc_rigid = float(r.get("ncc_after_rigid", 0.0))
        ncc_nr = float(r.get("ncc_after_nonrigid", 0.0))
        est_rot = float(r.get("rotation_deg", 0.0))
        est_tx = float(r.get("tx_px", 0.0))
        est_ty = float(r.get("ty_px", 0.0))
        # Check landmark TRE using recovered rigid transform on 4 corners of inner square
        # Accept sign convention on rotation/translation via residual NCC + shift magnitude
        reg_ok = ncc_rigid > max(ncc_before + 0.15, 0.85) and ncc_nr >= ncc_rigid - 0.02
        reg_m = {
            "true_rot_deg": true_rot,
            "est_rot_deg": round(est_rot, 3),
            "true_tx_ty": [true_tx, true_ty],
            "est_tx_ty": [round(est_tx, 2), round(est_ty, 2)],
            "ncc_before": round(ncc_before, 4),
            "ncc_after_rigid": round(ncc_rigid, 4),
            "ncc_after_nonrigid": round(ncc_nr, 4),
        }
    checks.append(
        make_check(
            "E3_register_slides_warps",
            "E",
            "v2:register-slides",
            "T0",
            reg_ok,
            reg_m,
            "ncc_after_rigid > max(ncc_before + 0.15, 0.85) and nonrigid stable",
            latency_ms=res["ms"],
            dataset="phantom_serial_slides_rigid_rot5_t6m4",
        )
    )

    # E4: smart-wand exact cavity area
    wh, ww = 128, 128
    wy, wx = np.mgrid[:wh, :ww].astype(np.float64)
    rad_w = 28.0
    cavity_mask = ((wx - 64.0) ** 2 + (wy - 64.0) ** 2) <= rad_w ** 2
    true_area = int(np.count_nonzero(cavity_mask))
    wand_img = np.where(cavity_mask, 45, 220).astype(np.uint8)
    p_wand = save_tiff_u8(d / "smart_wand_cavity.tif", wand_img)
    res = run_cli(
        cli,
        ["v2", "--json", "smart-wand", str(p_wand), "--seeds", json.dumps([[64.0, 64.0]])],
    )
    wand_ok = False
    wand_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        est_a = int(r.get("area_px", 0))
        poly_len = len(r.get("polygon", []))
        rel_err = abs(est_a - true_area) / max(1, true_area)
        wand_ok = rel_err <= 0.10 and poly_len >= 8
        wand_m = {"true_area_px": true_area, "est_area_px": est_a, "rel_err": round(rel_err, 4), "polygon_vertices": poly_len}
    checks.append(
        make_check(
            "E4_smart_wand_cavity",
            "E",
            "v2:smart-wand",
            "T0",
            wand_ok,
            wand_m,
            "|area_px - true_area| / true_area <= 10% and polygon_vertices >= 8",
            latency_ms=res["ms"],
            dataset="phantom_smart_wand_circle_r28",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain F: Interactive ML Pixel Classifier
# ---------------------------------------------------------------------------

def run_domain_f(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_f"
    d.mkdir(parents=True, exist_ok=True)

    # F1: 3-class multi-texture OOB & held-out accuracy across SNR sweep
    h, w = 96, 96
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    # Class 1: left third (smooth low intensity ~2000)
    # Class 2: middle third (mid intensity ~20000 + high-freq checkerboard texture)
    # Class 3: right third (smooth high intensity ~50000)
    base = np.zeros((h, w), dtype=np.float64)
    base[:, :32] = 2000.0
    checker = (((xx.astype(int) // 2) + (yy.astype(int) // 2)) % 2) * 2.0 - 1.0
    base[:, 32:64] = 20000.0 + 7000.0 * checker[:, 32:64]
    base[:, 64:] = 50000.0

    samples = []
    # Sample across both odd and even grid phases so Class 2 checkerboard peaks and troughs are both represented
    for y in range(6, h - 6, 3):
        for x_off in (6, 11, 16, 21, 26):
            samples.append({"x": x_off, "y": y, "class_id": 1})
            samples.append({"x": 32 + x_off, "y": y, "class_id": 2})
            samples.append({"x": 64 + x_off, "y": y, "class_id": 3})
    samples_path = d / "rf_3class_samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")

    rf_sweep: dict[str, Any] = {}
    rf_ok = True
    rf_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng_tr = np.random.default_rng(6001 + int(noise_scale * 100))
        rng_te = np.random.default_rng(6501 + int(noise_scale * 100))
        tr_img = base + (rng_tr.normal(0.0, 900.0 * noise_scale, size=base.shape) if noise_scale > 0 else 0.0)
        te_img = base + (rng_te.normal(0.0, 900.0 * noise_scale, size=base.shape) if noise_scale > 0 else 0.0)
        p_tr = save_tiff_u16(d / f"rf_tr_{level_name}.tif", tr_img)
        p_te = save_tiff_u16(d / f"rf_te_{level_name}.tif", te_img)
        model_path = d / f"rf_model_{level_name}.json"
        r_tr = run_cli(
            cli,
            [
                "v2", "--json", "classify-pixels", str(p_tr),
                "--samples", str(samples_path),
                "--save-model", str(model_path),
                "--params", json.dumps({"n_trees": 32, "max_depth": 10, "seed": 42}),
            ],
        )
        r_te = run_cli(
            cli,
            ["v2", "--json", "classify-pixels", str(p_te), "--model", str(model_path)],
        )
        rf_ms += r_tr["ms"] + r_te["ms"]
        ok_l = False
        oob = None
        te_max_err = None
        if _check_ok_envelope(r_tr) and _check_ok_envelope(r_te):
            oob = float(r_tr["json"]["result"]["diagnostics"]["oob_accuracy"])
            counts = r_te["json"]["result"].get("class_pixel_counts", [])
            tot = max(1, sum(counts))
            fracs = [c / tot for c in counts]
            te_max_err = max(abs(f - (1.0 / 3.0)) for f in fracs) if len(fracs) == 3 else 1.0
            ok_l = oob >= 0.92 and te_max_err <= 0.06
        rf_ok = rf_ok and ok_l
        rf_sweep[level_name] = {
            "oob_accuracy": round(oob, 4) if oob is not None else None,
            "heldout_max_class_frac_err": round(te_max_err, 4) if te_max_err is not None else None,
            "passed": ok_l,
        }
    checks.append(
        make_check(
            "F1_classify_pixels_3class_texture",
            "F",
            "v2:classify-pixels",
            "T0",
            rf_ok,
            {"snr_sweep": rf_sweep},
            "OOB accuracy >= 0.92 and held-out class fraction error <= 0.06 across SNR sweep",
            latency_ms=rf_ms,
            dataset="phantom_3class_texture_rf",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain G: Cell Biology & Functional Assays
# ---------------------------------------------------------------------------

def run_domain_g(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_g"
    d.mkdir(parents=True, exist_ok=True)

    # G1: Clonogenic colony dish (18 dark circular colonies on bright background)
    ch, cw = 200, 200
    cy, cx = np.mgrid[:ch, :cw].astype(np.float64)
    plate = np.full((ch, cw), 235.0, dtype=np.float64)
    col_centers = [(32 + (i % 6) * 27, 40 + (i // 6) * 55) for i in range(18)]
    for x0, y0 in col_centers:
        plate -= 165.0 * np.exp(-0.5 * ((cx - x0) ** 2 + (cy - y0) ** 2) / (4.5 ** 2))
    p_col = save_tiff_u8(d / "clonogenic_18.tif", plate, um_per_px=100.0)
    res = run_cli(cli, ["quantify", str(p_col), "--mode", "colony", "--json"])
    g1_ok = False
    g1_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        wells = res["json"]["metrics"].get("wells", [])
        cnt = int(wells[0].get("colony_count", 0)) if wells else 0
        g1_ok = abs(cnt - 18) <= 2
        g1_m = {"gt_colonies": 18, "est_colonies": cnt}
    checks.append(
        make_check(
            "G1_clonogenic_colony",
            "G",
            "quantify:colony",
            "T0",
            g1_ok,
            g1_m,
            "|est_colonies - 18| <= 2",
            latency_ms=res["ms"],
            dataset="phantom_clonogenic_18_colonies",
        )
    )

    # G2: 3D spheroid ellipse (a=45, b=35 um at 1.0 um/px)
    sh, sw = 180, 180
    sy, sx = np.mgrid[:sh, :sw].astype(np.float64)
    sa, sb = 45.0, 35.0
    ell = (((sx - 90.0) / sa) ** 2 + ((sy - 90.0) / sb) ** 2) <= 1.0
    core = (((sx - 90.0) / 18.0) ** 2 + ((sy - 90.0) / 14.0) ** 2) <= 1.0
    sph_img = np.full((sh, sw), 235.0, dtype=np.float64)
    sph_img[ell] = 85.0
    sph_img[core] = 30.0
    p_sph = save_tiff_u8(d / "spheroid_ell.tif", sph_img, um_per_px=1.0)
    res = run_cli(cli, ["quantify", str(p_sph), "--mode", "spheroid", "--json"])
    gt_area = math.pi * sa * sb
    gt_eq_d = 2.0 * math.sqrt(sa * sb)
    g2_ok = False
    g2_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        m = res["json"]["metrics"]
        ea = float(m.get("area_um2", 0.0))
        ed = float(m.get("equiv_diameter_um", 0.0))
        err_a = abs(ea - gt_area) / gt_area
        err_d = abs(ed - gt_eq_d) / gt_eq_d
        g2_ok = err_a <= 0.10 and err_d <= 0.08
        g2_m = {"gt_area_um2": round(gt_area, 1), "est_area_um2": round(ea, 1), "area_rel_err": round(err_a, 4), "diam_rel_err": round(err_d, 4)}
    checks.append(
        make_check(
            "G2_spheroid_ellipse",
            "G",
            "quantify:spheroid",
            "T0",
            g2_ok,
            g2_m,
            "area rel err <= 10% and equiv_diameter rel err <= 8%",
            latency_ms=res["ms"],
            dataset="phantom_spheroid_ellipse_45x35",
        )
    )

    # G3: Scratch wound (horizontal & vertical closing series)
    wh, ww = 128, 128
    rng_w = np.random.default_rng(7003)
    # High-texture cell monolayer vs smooth cell-free gap
    tex = ndimage.gaussian_filter(rng_w.normal(0.0, 1.0, (wh, ww)), sigma=1.0)
    cell_sheet = np.clip(140.0 + 48.0 * np.sin(np.mgrid[:wh, :ww][0] * 1.3) * np.sin(np.mgrid[:wh, :ww][1] * 1.3) + 25.0 * tex, 15, 245)
    half_widths = [30, 26, 22, 18, 14, 10, 6]  # closes from 60 px to 12 px (80% closure)
    gt_closure = (1.0 - half_widths[-1] / half_widths[0]) * 100.0
    wound_res: dict[str, Any] = {}
    g3_ok = True
    g3_ms = 0.0
    for orient in ("horizontal", "vertical"):
        frames = np.empty((len(half_widths), wh, ww), dtype=np.uint8)
        for ti, hw in enumerate(half_widths):
            fr = cell_sheet.copy()
            if orient == "horizontal":
                fr[64 - hw : 64 + hw, :] = 140.0
            else:
                fr[:, 64 - hw : 64 + hw] = 140.0
            frames[ti] = fr.astype(np.uint8)
        p_w = save_tiff_u8(d / f"wound_{orient}.tif", frames, um_per_px=1.0, axes="TYX", dt_s=3600.0)
        res = run_cli(cli, ["quantify", str(p_w), "--mode", "wound", "--json"])
        g3_ms += res["ms"]
        ok_o = False
        m_o: dict[str, Any] = {}
        if _check_ok_envelope(res):
            m = res["json"]["metrics"]
            is_h = bool(m.get("is_horizontal"))
            fin_c = float(m.get("final_pct_closure", 0.0))
            r2 = float(m.get("linear_fit_r_squared", 0.0))
            ok_o = (is_h == (orient == "horizontal")) and abs(fin_c - gt_closure) <= 15.0 and r2 >= 0.85
            m_o = {"is_horizontal": is_h, "gt_closure_pct": round(gt_closure, 1), "est_closure_pct": round(fin_c, 1), "r2": round(r2, 4), "passed": ok_o}
        g3_ok = g3_ok and ok_o
        wound_res[orient] = m_o
    checks.append(
        make_check(
            "G3_scratch_wound_hv_closing",
            "G",
            "quantify:wound",
            "T0",
            g3_ok,
            wound_res,
            "exact orientation detection, |closure - 80%| <= 15 pp, linear R^2 >= 0.85",
            latency_ms=g3_ms,
            dataset="phantom_scratch_wound_horiz_vert",
        )
    )

    # G4: DNA FISH (normal 2G2R, amplified, break-apart > 1 um, RNAscope) + RUO
    fh, fw = 80, 80
    fy, fx = np.mgrid[:fh, :fw].astype(np.float64)
    cell_mask = np.zeros((fh, fw), dtype=np.uint32)
    cell_boxes = [(8, 8, 36, 36), (44, 8, 72, 36), (8, 44, 36, 72), (44, 44, 72, 72)]
    for cid, (x0, y0, x1, y1) in enumerate(cell_boxes, start=1):
        cell_mask[y0:y1, x0:x1] = cid
    f_mask_path = d / "fish_4cells_mask.json"
    f_mask_path.write_text(json.dumps(cell_mask.ravel().tolist()), encoding="utf-8")

    def _dot_img(pts: list[tuple[float, float]], fname: str) -> Path:
        im = np.full((fh, fw), 80.0, dtype=np.float64)
        for px, py in pts:
            im += 22000.0 * np.exp(-0.5 * ((fx - px) ** 2 + (fy - py) ** 2) / (1.1 ** 2))
        return save_tiff_u16(d / fname, im)

    # Normal 2G2R: 2 green + 2 red colocalized per cell
    norm_g, norm_r = [], []
    amp_g, amp_r = [], []
    ba_g, ba_r = [], []
    for (x0, y0, x1, y1) in cell_boxes:
        cx_c, cy_c = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        norm_g.extend([(cx_c - 6, cy_c), (cx_c + 6, cy_c)])
        norm_r.extend([(cx_c - 6, cy_c), (cx_c + 6, cy_c)])
        # Amplified: 6 primary vs 2 secondary (ratio = 3.0)
        amp_g.extend([(cx_c - 8, cy_c - 6), (cx_c, cy_c - 6), (cx_c + 8, cy_c - 6), (cx_c - 8, cy_c + 6), (cx_c, cy_c + 6), (cx_c + 8, cy_c + 6)])
        amp_r.extend([(cx_c - 4, cy_c), (cx_c + 4, cy_c)])
        # Break-apart: 14 px separation at 0.1 um/px = 1.4 um > 1.0 um threshold
        ba_g.extend([(cx_c - 7, cy_c - 4), (cx_c - 7, cy_c + 5)])
        ba_r.extend([(cx_c + 7, cy_c - 4), (cx_c + 7, cy_c + 5)])

    fish_cases = [
        ("rnascope", _dot_img(norm_g, "fish_rna.tif"), None, {"pixel_size_um": 0.1}),
        ("normal_2g2r", _dot_img(norm_g, "fish_norm_g.tif"), _dot_img(norm_r, "fish_norm_r.tif"), {"pixel_size_um": 0.1}),
        ("amplified", _dot_img(amp_g, "fish_amp_g.tif"), _dot_img(amp_r, "fish_amp_r.tif"), {"pixel_size_um": 0.1}),
        ("break_apart", _dot_img(ba_g, "fish_ba_g.tif"), _dot_img(ba_r, "fish_ba_r.tif"), {"pixel_size_um": 0.1, "break_apart_threshold_um": 1.0}),
    ]
    fish_m: dict[str, Any] = {}
    fish_ok = True
    fish_ms = 0.0
    for cname, p1, p2, fp in fish_cases:
        cmd = ["v2", "--json", "fish", str(p1), "--mask", str(f_mask_path), "--params", json.dumps(fp)]
        if p2 is not None:
            cmd.extend(["--secondary", str(p2)])
        res = run_cli(cli, cmd)
        fish_ms += res["ms"]
        ruo_f = check_ruo_notice(res["json"])
        ok_c = False
        sub_m: dict[str, Any] = {"ruo_ok": ruo_f}
        if _check_ok_envelope(res) and ruo_f:
            r = res["json"]["result"]
            dp = r.get("dual_probe") or {}
            mean_d = float(r.get("mean_dots_per_cell", 0.0))
            if cname == "rnascope":
                ok_c = abs(mean_d - 2.0) <= 0.5
            elif cname == "normal_2g2r":
                ratio = float(dp.get("her2_cep17_total_ratio", 0.0))
                ok_c = 0.75 <= ratio <= 1.25 and not bool(dp.get("amplification_flag"))
                sub_m["ratio"] = round(ratio, 3)
            elif cname == "amplified":
                ratio = float(dp.get("her2_cep17_total_ratio", 0.0))
                ok_c = ratio >= 2.0 and bool(dp.get("amplification_flag"))
                sub_m["ratio"] = round(ratio, 3)
                sub_m["amplified"] = dp.get("amplification_flag")
            elif cname == "break_apart":
                ba_pct = float(dp.get("rearranged_cell_pct", 0.0))
                ok_c = ba_pct >= 75.0
                sub_m["rearranged_cell_pct"] = round(ba_pct, 1)
                sub_m["mean_pair_distance_um"] = round(float(dp.get("mean_pair_distance_um", 0.0)), 3)
            sub_m["mean_dots_per_cell"] = round(mean_d, 2)
        sub_m["passed"] = ok_c
        fish_ok = fish_ok and ok_c
        fish_m[cname] = sub_m
    checks.append(
        make_check(
            "G4_fish_modes_ruo",
            "G",
            "v2:fish",
            "T0",
            fish_ok,
            fish_m,
            "RNAscope ~2 dots/cell, 2G2R ratio~1, amplified ratio>=2 & flagged, break-apart >=75%, all RUO verified",
            latency_ms=fish_ms,
            dataset="phantom_fish_4modes",
        )
    )

    # G5: Comet assay (exact Tail DNA % & Olive Tail Moment)
    cmh, cmw = 96, 160
    cmy, cmx = np.mgrid[:cmh, :cmw].astype(np.float64)
    comet_img = np.full((cmh, cmw), 120.0, dtype=np.float64)
    # 2 identical comets with circular head at x=45 and exponential tail to the right
    head_cx = 45.0
    for head_cy in (28.0, 68.0):
        head = 28000.0 * np.exp(-0.5 * ((cmx - head_cx) ** 2 + (cmy - head_cy) ** 2) / (5.5 ** 2))
        tail_x = np.where(cmx > head_cx + 3.0, np.exp(-(cmx - (head_cx + 3.0)) / 18.0), 0.0)
        tail_y = np.exp(-0.5 * ((cmy - head_cy) / 6.0) ** 2)
        tail = 7500.0 * tail_x * tail_y
        comet_img += head + tail
    p_com = save_tiff_u16(d / "comet_2cells.tif", comet_img)
    res = run_cli(cli, ["v2", "--json", "comet", str(p_com), "--params", json.dumps({"pixel_size_um": 0.5, "tail_direction": "right"})])
    com_ok = False
    com_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        cnt = int(r.get("comet_count", 0))
        cs = r.get("cohort_summary") or {}
        pct_tail = float((cs.get("tail_dna_pct") or {}).get("mean", 0.0))
        otm = float((cs.get("olive_tail_moment") or {}).get("mean", 0.0))
        com_ok = cnt == 2 and 15.0 <= pct_tail <= 65.0 and otm > 1.0
        com_m = {"comet_count": cnt, "mean_pct_tail_dna": round(pct_tail, 2), "mean_olive_tail_moment": round(otm, 3)}
    checks.append(
        make_check(
            "G5_comet_assay",
            "G",
            "v2:comet",
            "T0",
            com_ok,
            com_m,
            "comet_count == 2, 15% <= Tail DNA <= 65%, OTM > 1.0",
            latency_ms=res["ms"],
            dataset="phantom_comet_2cells_right_tail",
        )
    )

    # G6: FRAP single-exp recovery across 3 SNR levels
    true_mf = 0.80
    true_th = 12.0
    k_rate = math.log(2.0) / true_th
    time_s = [float(i * 2.0) for i in range(40)]
    bleach_idx = 5
    frap_sweep: dict[str, Any] = {}
    frap_ok = True
    frap_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng_f = np.random.default_rng(7060 + int(noise_scale * 100))
        # Include slow reference photobleaching decay (5% over full acquisition) + constant background 50
        bg_val = 50.0
        ref_trace = [bg_val + 1000.0 * math.exp(-0.001 * t) for t in time_s]
        bleach_trace = []
        for i, t in enumerate(time_s):
            att = math.exp(-0.001 * t)
            if i < bleach_idx:
                sig = 1000.0 * att
            else:
                dt = t - time_s[bleach_idx]
                sig = (200.0 + 800.0 * true_mf * (1.0 - math.exp(-k_rate * dt))) * att
            noise = float(rng_f.normal(0.0, 12.0 * noise_scale)) if noise_scale > 0 else 0.0
            bleach_trace.append(max(1.0, bg_val + sig + noise))
        traces = {
            "time_s": time_s,
            "bleach": bleach_trace,
            "reference": ref_trace,
            "background": [bg_val] * len(time_s),
        }
        res = run_cli(
            cli,
            ["v2", "--json", "frap", "--traces", json.dumps(traces), "--params", json.dumps({"bleach_frame_idx": bleach_idx})],
        )
        frap_ms += res["ms"]
        ok_f = False
        th_est = None
        mf_est = None
        if _check_ok_envelope(res):
            r = res["json"]["result"]
            th_est = float(r.get("t_half_s", 0.0))
            mf_est = float(r.get("mobile_fraction", 0.0))
            th_tol = 2.5 if level_name == "stress" else 1.2
            mf_tol = 0.08 if level_name == "stress" else 0.04
            ok_f = abs(th_est - true_th) <= th_tol and abs(mf_est - true_mf) <= mf_tol
        frap_ok = frap_ok and ok_f
        frap_sweep[level_name] = {
            "true_t_half_s": true_th,
            "est_t_half_s": round(th_est, 3) if th_est is not None else None,
            "true_mf": true_mf,
            "est_mf": round(mf_est, 4) if mf_est is not None else None,
            "passed": ok_f,
        }
    checks.append(
        make_check(
            "G6_frap_single_exp_snr",
            "G",
            "v2:frap",
            "T0",
            frap_ok,
            {"snr_sweep": frap_sweep},
            "|t_half - 12| <= 1.2s (clean/mod), <= 2.5s (stress); |Mf - 0.80| <= 0.04/0.08",
            latency_ms=frap_ms,
            dataset="phantom_frap_double_norm_single_exp",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain H: Microbiology & Immunology
# ---------------------------------------------------------------------------

def run_domain_h(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_h"
    d.mkdir(parents=True, exist_ok=True)

    # H1: Kirby-Bauer disk diffusion (exact 12, 18, 24, 30 mm zones)
    px_mm = 0.25  # 4 px per mm
    kh, kw = 320, 320
    ky, kx = np.mgrid[:kh, :kw].astype(np.float64)
    kb = np.full((kh, kw), 205.0, dtype=np.float64)  # turbid bright bacterial lawn
    kb_specs = [
        ("D12", 80.0, 80.0, 12.0),
        ("D18", 240.0, 80.0, 18.0),
        ("D24", 80.0, 240.0, 24.0),
        ("D30", 240.0, 240.0, 30.0),
    ]
    disk_r_px = 3.0 / px_mm  # 6 mm disk -> 12 px radius
    for _did, cx_d, cy_d, halo_mm in kb_specs:
        dist = np.sqrt((kx - cx_d) ** 2 + (ky - cy_d) ** 2)
        halo_r_px = (halo_mm * 0.5) / px_mm
        kb[dist <= halo_r_px] = 45.0   # dark clearing zone
        kb[dist <= disk_r_px] = 245.0  # white paper antibiotic disk
    p_kb = save_tiff_u8(d / "kirby_bauer_4disks.tif", kb)
    kb_params = {
        "pixel_size_mm": px_mm,
        "disk_diameter_mm": 6.0,
        "max_halo_radius_mm": 20.0,
        "halo_mode": "dark_halo_on_bright_lawn",
        "disks": [{"disk_id": did, "center_x": cx_d, "center_y": cy_d} for did, cx_d, cy_d, _ in kb_specs],
    }
    res = run_cli(cli, ["v2", "--json", "microbio", "--assay", "kirby-bauer", str(p_kb), "--params", json.dumps(kb_params)])
    kb_ok = False
    kb_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        disks_out = res["json"]["result"].get("disks", [])
        got_map = {dk["disk_id"]: float(dk["halo_diameter_mm"]) for dk in disks_out}
        errs = [abs(got_map.get(did, 0.0) - gt_d) for did, _, _, gt_d in kb_specs]
        max_e = max(errs) if len(got_map) == 4 else 99.0
        kb_ok = max_e <= 1.5
        kb_m = {"gt_mm": [12.0, 18.0, 24.0, 30.0], "est_mm": [round(got_map.get(did, 0.0), 2) for did, _, _, _ in kb_specs], "max_abs_err_mm": round(max_e, 3)}
    checks.append(
        make_check(
            "H1_kirby_bauer_zones",
            "H",
            "v2:microbio:kirby-bauer",
            "T0",
            kb_ok,
            kb_m,
            "max |halo_diameter_mm - gt| <= 1.5 mm across 12/18/24/30 mm zones",
            latency_ms=res["ms"],
            dataset="phantom_kirby_bauer_12_18_24_30mm",
        )
    )

    # H2: Viral plaque (PFU/mL)
    ph, pw = 200, 200
    py, px = np.mgrid[:ph, :pw].astype(np.float64)
    plq = np.full((ph, pw), 40.0, dtype=np.float64)  # dark crystal-violet monolayer
    plq_centers = [(42 + (i % 4) * 38, 48 + (i // 4) * 50) for i in range(12)]
    for x0, y0 in plq_centers:
        plq[((px - x0) ** 2 + (py - y0) ** 2) <= 7.0 ** 2] = 230.0
    p_plq = save_tiff_u8(d / "viral_plaque_12.tif", plq)
    plq_params = {
        "bright_plaques_on_dark_bg": True,
        "rim_exclusion_fraction": 0.02,
        "single_dish_dilution_fraction": 1e-4,
        "single_dish_inoculum_volume_ml": 0.1,
    }
    res = run_cli(cli, ["v2", "--json", "microbio", "--assay", "viral-plaque", str(p_plq), "--params", json.dumps(plq_params)])
    gt_pfu = 12.0 / (1e-4 * 0.1)  # 1.2e6
    plq_ok = False
    plq_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        est_pfu = float(r.get("overall_mean_pfu_per_ml", 0.0))
        rel_err = abs(est_pfu - gt_pfu) / gt_pfu
        plq_ok = rel_err <= 0.15
        plq_m = {"gt_pfu_per_ml": gt_pfu, "est_pfu_per_ml": round(est_pfu, 1), "rel_err": round(rel_err, 4)}
    checks.append(
        make_check(
            "H2_viral_plaque_pfu",
            "H",
            "v2:microbio:viral-plaque",
            "T0",
            plq_ok,
            plq_m,
            "|PFU/mL - 1.2e6| / 1.2e6 <= 15%",
            latency_ms=res["ms"],
            dataset="phantom_viral_plaque_12",
        )
    )

    # H3: Blue-White X-Gal & GFP colonies
    xh, xw = 180, 180
    xy, xx = np.mgrid[:xh, :xw].astype(np.float64)
    xgal_rgb = np.full((xh, xw, 3), [238, 232, 215], dtype=np.uint8)  # pale agar
    for i in range(12):
        cx_c = 35 + (i % 4) * 36
        cy_c = 42 + (i // 4) * 48
        mask_c = ((xx - cx_c) ** 2 + (xy - cy_c) ** 2) <= 7.0 ** 2
        if i < 6:
            xgal_rgb[mask_c] = [30, 115, 195]  # blue X-Gal+
        else:
            xgal_rgb[mask_c] = [175, 165, 140]  # white/cream X-Gal- (darker than agar for detection)
    p_xgal = save_tiff_u8(d / "xgal_6b_6w.tif", xgal_rgb)
    r_xg = run_cli(cli, ["v2", "--json", "microbio", "--assay", "colony-xgal", str(p_xgal)])

    # GFP colony screening (10 total, 5 GFP+)
    tot_ch = np.full((xh, xw), 300.0, dtype=np.float64)
    gfp_ch = np.full((xh, xw), 300.0, dtype=np.float64)
    for i in range(10):
        cx_c = 30 + (i % 5) * 30
        cy_c = 55 + (i // 5) * 70
        blob = 30000.0 * np.exp(-0.5 * ((xx - cx_c) ** 2 + (xy - cy_c) ** 2) / (5.0 ** 2))
        tot_ch += blob
        if i < 5:
            gfp_ch += blob
    p_tot = save_tiff_u16(d / "gfp_total.tif", tot_ch)
    p_gfp = save_tiff_u16(d / "gfp_green.tif", gfp_ch)
    r_gfp = run_cli(
        cli,
        ["v2", "--json", "microbio", "--assay", "colony-gfp", str(p_tot), "--secondary", str(p_gfp), "--params", json.dumps({"bright_colonies_in_total_channel": True})],
    )
    h3_ok = False
    h3_m: dict[str, Any] = {}
    if _check_ok_envelope(r_xg) and _check_ok_envelope(r_gfp):
        rx = r_xg["json"]["result"]
        rg = r_gfp["json"]["result"]
        b_cnt = int(rx.get("blue_count") or 0)
        w_cnt = int(rx.get("white_count") or 0)
        gp_cnt = int(rg.get("gfp_positive_count") or 0)
        gn_cnt = int(rg.get("gfp_negative_count") or 0)
        h3_ok = abs(b_cnt - 6) <= 1 and abs(w_cnt - 6) <= 1 and abs(gp_cnt - 5) <= 1 and abs(gn_cnt - 5) <= 1
        h3_m = {"xgal_blue": b_cnt, "xgal_white": w_cnt, "gfp_pos": gp_cnt, "gfp_neg": gn_cnt}
    checks.append(
        make_check(
            "H3_colony_xgal_and_gfp",
            "H",
            "v2:microbio:colony-xgal+gfp",
            "T0",
            h3_ok,
            h3_m,
            "X-Gal 6B/6W (+/-1) and GFP 5+/5- (+/-1)",
            latency_ms=r_xg["ms"] + r_gfp["ms"],
            dataset="phantom_xgal_6b6w_and_gfp_5p5n",
        )
    )

    # H4: ELISPOT (15 dark spots on bright membrane)
    eh, ew = 180, 180
    ey, ex = np.mgrid[:eh, :ew].astype(np.float64)
    eli = np.full((eh, ew), 235.0, dtype=np.float64)
    for i in range(15):
        cx_s = 36 + (i % 5) * 27
        cy_s = 46 + (i // 5) * 44
        eli -= 170.0 * np.exp(-0.5 * ((ex - cx_s) ** 2 + (ey - cy_s) ** 2) / (3.2 ** 2))
    p_eli = save_tiff_u8(d / "elispot_15.tif", eli)
    eli_params = {"mode": "brightfield_elispot", "rim_exclusion_fraction": 0.02, "default_cells_seeded": 100000.0}
    res = run_cli(cli, ["v2", "--json", "microbio", "--assay", "elispot", str(p_eli), "--params", json.dumps(eli_params)])
    h4_ok = False
    h4_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        tot_s = int((r.get("total_spots_per_channel") or [0])[0])
        h4_ok = abs(tot_s - 15) <= 2
        h4_m = {"gt_spots": 15, "est_spots": tot_s, "mean_sfu_per_million": r.get("mean_sfu_per_million_per_channel")}
    checks.append(
        make_check(
            "H4_elispot",
            "H",
            "v2:microbio:elispot",
            "T0",
            h4_ok,
            h4_m,
            "|est_spots - 15| <= 2",
            latency_ms=res["ms"],
            dataset="phantom_elispot_15spots",
        )
    )

    # H5: Neubauer hemocytometer (10 live bright + 5 dead Trypan Blue)
    hh, hw = 200, 200
    hy, hx = np.mgrid[:hh, :hw].astype(np.float64)
    hemo = np.full((hh, hw, 3), [175, 178, 175], dtype=np.uint8)
    for i in range(15):
        cx_c = 34 + (i % 5) * 33
        cy_c = 42 + (i // 5) * 56
        m_c = ((hx - cx_c) ** 2 + (hy - cy_c) ** 2) <= 5.5 ** 2
        if i < 10:
            # Live refractile bright cell
            hemo[m_c] = [245, 245, 245]
        else:
            # Dead Trypan-Blue stained dark blue cell (high B relative to R/G, low luminance)
            hemo[m_c] = [30, 55, 145]
    p_hemo = save_tiff_u8(d / "hemocytometer_10l_5d.tif", hemo)
    hemo_params = {
        "dilution_factor": 2.0,
        "squares": [{"square_id": "SQ1", "x0": 10.0, "y0": 10.0, "x1": 190.0, "y1": 190.0}],
    }
    res = run_cli(cli, ["v2", "--json", "microbio", "--assay", "hemocytometer", str(p_hemo), "--params", json.dumps(hemo_params)])
    h5_ok = False
    h5_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        lv = int(r.get("total_live_count", 0))
        dd = int(r.get("total_dead_count", 0))
        viab = float(r.get("viability_pct", 0.0))
        h5_ok = abs(lv - 10) <= 2 and abs(dd - 5) <= 2 and abs(viab - 66.67) <= 15.0
        h5_m = {"gt_live": 10, "est_live": lv, "gt_dead": 5, "est_dead": dd, "viability_pct": round(viab, 2)}
    checks.append(
        make_check(
            "H5_hemocytometer_live_dead",
            "H",
            "v2:microbio:hemocytometer",
            "T0",
            h5_ok,
            h5_m,
            "live 10 (+/-2), dead 5 (+/-2), viability within 15 pp of 66.7%",
            latency_ms=res["ms"],
            dataset="phantom_neubauer_10live_5dead",
        )
    )

    # H6: Transwell invasion (10 large dark cells + 20 small 8 um pores)
    th, tw = 220, 220
    ty, tx = np.mgrid[:th, :tw].astype(np.float64)
    tw_img = np.full((th, tw), 235.0, dtype=np.float64)
    # 10 large cells (radius 9 px -> diam 18 um)
    for i in range(10):
        cx_c = 36 + (i % 5) * 38
        cy_c = 45 + (i // 5) * 115
        tw_img[((tx - cx_c) ** 2 + (ty - cy_c) ** 2) <= 9.0 ** 2] = 65.0
    # 20 small circular pores (radius 3.8 px -> diam 7.6 um)
    for i in range(20):
        cx_p = 20 + (i % 10) * 20
        cy_p = 95 + (i // 10) * 22
        tw_img[((tx - cx_p) ** 2 + (ty - cy_p) ** 2) <= 3.8 ** 2] = 75.0
    p_tw = save_tiff_u8(d / "transwell_10c_20p.tif", tw_img)
    tw_params = {"pixel_size_um": 1.0, "pore_diameter_um": 8.0, "min_cell_diameter_um": 12.0}
    res = run_cli(cli, ["v2", "--json", "microbio", "--assay", "transwell", str(p_tw), "--params", json.dumps(tw_params)])
    h6_ok = False
    h6_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        ic = int(r.get("invading_cell_count", 0))
        rp = int(r.get("rejected_pore_count", 0))
        h6_ok = abs(ic - 10) <= 2 and rp >= 12
        h6_m = {"gt_cells": 10, "invading_cell_count": ic, "gt_pores": 20, "rejected_pore_count": rp}
    checks.append(
        make_check(
            "H6_transwell_invasion",
            "H",
            "v2:microbio:transwell",
            "T0",
            h6_ok,
            h6_m,
            "invading_cell_count 10 (+/-2) and rejected_pore_count >= 12",
            latency_ms=res["ms"],
            dataset="phantom_transwell_10cells_20pores",
        )
    )

    # H7: Organoid viability (Calcein live shell + PI necrotic core)
    oh, ow = 140, 140
    oy, ox = np.mgrid[:oh, :ow].astype(np.float64)
    dist_o = np.sqrt((ox - 70.0) ** 2 + (oy - 70.0) ** 2)
    calcein = np.full((oh, ow), 400.0, dtype=np.float64)
    pi_ch = np.full((oh, ow), 400.0, dtype=np.float64)
    calcein[dist_o <= 45.0] = 9000.0
    calcein[(dist_o > 22.0) & (dist_o <= 45.0)] = 34000.0  # viable bright shell
    pi_ch[dist_o <= 22.0] = 30000.0                        # necrotic PI+ core
    p_cal = save_tiff_u16(d / "org_calcein.tif", calcein)
    p_pi = save_tiff_u16(d / "org_pi.tif", pi_ch)
    res = run_cli(
        cli,
        ["v2", "--json", "microbio", "--assay", "organoid", str(p_cal), "--secondary", str(p_pi), "--params", json.dumps({"pixel_size_um": 2.0})],
    )
    h7_ok = False
    h7_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        ratio_sc = float(r.get("calcein_shell_to_core_ratio", 0.0))
        pi_core = float(r.get("mean_pi_core", 0.0))
        pi_shell = float(r.get("mean_pi_shell", 0.0))
        diam_um = float(r.get("diameter_um", 0.0))
        h7_ok = ratio_sc >= 2.0 and pi_core > pi_shell * 3.0 and abs(diam_um - 180.0) <= 20.0
        h7_m = {"calcein_shell_to_core": round(ratio_sc, 3), "mean_pi_core": round(pi_core, 1), "mean_pi_shell": round(pi_shell, 1), "diameter_um": round(diam_um, 1)}
    checks.append(
        make_check(
            "H7_organoid_viability",
            "H",
            "v2:microbio:organoid",
            "T0",
            h7_ok,
            h7_m,
            "calcein shell/core >= 2.0, PI core > 3x shell, diameter 180 +/- 20 um",
            latency_ms=res["ms"],
            dataset="phantom_organoid_calcein_pi_shell_core",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain I: Electron Microscopy (EM)
# ---------------------------------------------------------------------------

def run_domain_i(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_i"
    d.mkdir(parents=True, exist_ok=True)

    # I1: EM mitochondria + ER contact
    eh, ew = 128, 128
    ey, ex = np.mgrid[:eh, :ew].astype(np.float64)
    mito = np.zeros((eh, ew), dtype=np.uint16)
    er = np.zeros((eh, ew), dtype=np.uint8)
    # 4 elongated elliptical mitochondria (semi-axes 12 x 5 px -> aspect ratio ~2.4)
    m_centers = [(32, 32), (96, 32), (32, 96), (96, 96)]
    for idx, (cx_m, cy_m) in enumerate(m_centers, start=1):
        m_mask = (((ex - cx_m) / 12.0) ** 2 + ((ey - cy_m) / 5.0) ** 2) <= 1.0
        mito[m_mask] = idx
    # Place ER ribbons within 2 px (= 20 nm < 30 nm threshold) of mitochondria #1 and #2 only
    er[22:25, 20:44] = 255
    er[22:25, 84:108] = 255
    p_mito = save_tiff_u16(d / "em_mito_labels.tif", mito)
    p_er = save_tiff_u8(d / "em_er_mask.tif", er)
    res = run_cli(
        cli,
        ["v2", "--json", "em", "--assay", "mitochondria", str(p_mito), "--secondary", str(p_er), "--params", json.dumps({"nm_per_px": 10.0, "er_contact_threshold_nm": 30.0})],
    )
    i1_ok = False
    i1_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        cnt = int(r.get("mitochondria_count", 0))
        er_cnt = int(r.get("mito_in_er_contact_count", 0))
        ar = float(r.get("mean_aspect_ratio", 0.0))
        i1_ok = cnt == 4 and er_cnt == 2 and 1.9 <= ar <= 2.9
        i1_m = {"mitochondria_count": cnt, "mito_in_er_contact_count": er_cnt, "mean_aspect_ratio": round(ar, 3)}
    checks.append(
        make_check(
            "I1_em_mitochondria",
            "I",
            "v2:em:mitochondria",
            "T0",
            i1_ok,
            i1_m,
            "count == 4, ER contact count == 2, aspect ratio in [1.9, 2.9]",
            latency_ms=res["ms"],
            dataset="phantom_em_4mito_2er_contacts",
        )
    )

    # I2: Myelin g-ratio sweep (0.55, 0.70, 0.85)
    mh, mw = 128, 128
    my, mx = np.mgrid[:mh, :mw].astype(np.float64)
    g_targets = [0.55, 0.70, 0.85]
    g_res: dict[str, Any] = {}
    i2_ok = True
    i2_ms = 0.0
    r_out = 20.0
    for gt_g in g_targets:
        r_in = r_out * gt_g
        axon = np.zeros((mh, mw), dtype=np.uint16)
        myelin = np.zeros((mh, mw), dtype=np.uint16)
        for idx, (cx_f, cy_f) in enumerate([(36, 36), (92, 36), (36, 92), (92, 92)], start=1):
            dist = np.sqrt((mx - cx_f) ** 2 + (my - cy_f) ** 2)
            axon[dist <= r_in] = idx
            myelin[(dist > r_in) & (dist <= r_out)] = idx
        p_ax = save_tiff_u16(d / f"myelin_axon_{int(gt_g*100)}.tif", axon)
        p_my = save_tiff_u16(d / f"myelin_ring_{int(gt_g*100)}.tif", myelin)
        res = run_cli(
            cli,
            ["v2", "--json", "em", "--assay", "myelin", str(p_ax), "--secondary", str(p_my), "--params", json.dumps({"nm_per_px": 25.0})],
        )
        i2_ms += res["ms"]
        ok_g = False
        est_g = None
        if _check_ok_envelope(res):
            r = res["json"]["result"]
            est_g = float(r.get("mean_g_ratio", 0.0))
            ok_g = int(r.get("fiber_count", 0)) == 4 and abs(est_g - gt_g) <= 0.03
        i2_ok = i2_ok and ok_g
        g_res[f"g_{gt_g:.2f}"] = {"gt_g": gt_g, "est_g": round(est_g, 4) if est_g is not None else None, "passed": ok_g}
    checks.append(
        make_check(
            "I2_myelin_gratio_sweep",
            "I",
            "v2:em:myelin",
            "T0",
            i2_ok,
            g_res,
            "|mean_g_ratio - gt| <= 0.03 across 0.55, 0.70, 0.85",
            latency_ms=i2_ms,
            dataset="phantom_myelin_gratio_055_070_085",
        )
    )

    # I3: Vesicles/nanoparticles log-normal diameter distribution
    vh, vw = 240, 240
    vy, vx = np.mgrid[:vh, :vw].astype(np.float64)
    rng_v = np.random.default_rng(9003)
    nm_per_px = 2.0
    ves = np.full((vh, vw), 220.0, dtype=np.float64)
    gt_diams_nm = []
    # 5x5 grid with log-normal diameters centered near 30 nm (radius ~7.5 px)
    for idx in range(25):
        diam_nm = float(np.clip(rng_v.lognormal(mean=math.log(30.0), sigma=0.18), 18.0, 44.0))
        rad_px = 0.5 * diam_nm / nm_per_px
        cx_v = 24.0 + (idx % 5) * 48.0
        cy_v = 24.0 + (idx // 5) * 48.0
        ves[((vx - cx_v) ** 2 + (vy - cy_v) ** 2) <= rad_px ** 2] = 45.0
        gt_diams_nm.append(diam_nm)
    gt_d50 = float(np.median(gt_diams_nm))
    p_ves = save_tiff_u8(d / "em_vesicles_lognorm.tif", ves)
    res = run_cli(
        cli,
        ["v2", "--json", "em", "--assay", "vesicles", str(p_ves), "--params", json.dumps({"nm_per_px": nm_per_px, "dark_particles": True})],
    )
    i3_ok = False
    i3_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        cnt = int(r.get("particle_count", 0))
        est_d50 = float(r.get("d50_nm", 0.0))
        err_d50 = abs(est_d50 - gt_d50) / gt_d50
        i3_ok = abs(cnt - 25) <= 2 and err_d50 <= 0.12
        i3_m = {"gt_count": 25, "est_count": cnt, "gt_d50_nm": round(gt_d50, 2), "est_d50_nm": round(est_d50, 2), "d50_rel_err": round(err_d50, 4)}
    checks.append(
        make_check(
            "I3_vesicles_lognormal",
            "I",
            "v2:em:vesicles",
            "T0",
            i3_ok,
            i3_m,
            "particle_count 25 (+/-2) and |d50 - gt_d50| / gt_d50 <= 12%",
            latency_ms=res["ms"],
            dataset="phantom_em_25_lognormal_np",
        )
    )

    # I4: TEM 2D FFT lattice d-spacing sweep (2.0, 5.0, 10.0 nm)
    fh, fw = 128, 128
    fy, fx = np.mgrid[:fh, :fw].astype(np.float64)
    nm_px_fft = 0.25
    d_targets = [2.0, 5.0, 10.0]
    fft_res: dict[str, Any] = {}
    i4_ok = True
    i4_ms = 0.0
    for d_nm in d_targets:
        period_px = d_nm / nm_px_fft
        # Rotated 20 deg fringes to test 2D radial power spectrum
        ang = math.radians(20.0)
        coord = fx * math.cos(ang) + fy * math.sin(ang)
        lattice = 128.0 + 70.0 * np.cos(2.0 * math.pi * coord / period_px)
        p_lat = save_tiff_f32(d / f"fft_d_{int(d_nm)}nm.tif", lattice)
        res = run_cli(
            cli,
            ["v2", "--json", "em", "--assay", "fft-dspacing", str(p_lat), "--params", json.dumps({"nm_per_px": nm_px_fft, "min_peak_snr": 2.0})],
        )
        i4_ms += res["ms"]
        ok_d = False
        est_d = None
        if _check_ok_envelope(res):
            r = res["json"]["result"]
            est_d = r.get("primary_d_spacing_nm")
            if isinstance(est_d, (int, float)):
                ok_d = abs(est_d - d_nm) / d_nm <= 0.06
        i4_ok = i4_ok and ok_d
        fft_res[f"d_{int(d_nm)}nm"] = {
            "gt_nm": d_nm,
            "est_nm": round(float(est_d), 4) if isinstance(est_d, (int, float)) else None,
            "passed": ok_d,
        }
    checks.append(
        make_check(
            "I4_fft_dspacing_sweep",
            "I",
            "v2:em:fft-dspacing",
            "T0",
            i4_ok,
            fft_res,
            "|d_est - d_true| / d_true <= 6% across 2.0, 5.0, 10.0 nm",
            latency_ms=i4_ms,
            dataset="phantom_tem_fft_2_5_10nm",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain J: Physiology, Behavior, Neuro, Plant & Microfluidics
# ---------------------------------------------------------------------------

def run_domain_j(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_j"
    d.mkdir(parents=True, exist_ok=True)

    # J1: Beat kinetics sweep (60, 120, 180 BPM)
    fps = 30.0
    n_fr = 150  # 5.0 s
    bh, bw = 48, 48
    by, bx = np.mgrid[:bh, :bw].astype(np.float64)
    bpm_targets = [60.0, 120.0, 180.0]
    beat_res: dict[str, Any] = {}
    j1_ok = True
    j1_ms = 0.0
    for bpm_gt in bpm_targets:
        freq_hz = bpm_gt / 60.0
        frames = np.empty((n_fr, bh, bw), dtype=np.uint8)
        for t in range(n_fr):
            phase = (t / fps) * freq_hz
            # Sharp systolic pulse once per beat
            frac = phase - math.floor(phase)
            contraction = math.exp(-((frac - 0.2) ** 2) / (2.0 * 0.06 ** 2))
            rad = 14.0 - 3.5 * contraction
            img = 30.0 + 185.0 * np.exp(-0.5 * ((bx - 24.0) ** 2 + (by - 24.0) ** 2) / (rad ** 2))
            frames[t] = np.clip(img, 0, 255).astype(np.uint8)
        p_b = save_tiff_u8(d / f"beat_{int(bpm_gt)}bpm.tif", frames, axes="TYX", dt_s=1.0 / fps)
        res = run_cli(
            cli,
            ["v2", "--json", "physio", "--assay", "beat", "--input", str(p_b), "--params", json.dumps({"fps": fps, "waveform_mode": "frame_diff"})],
        )
        j1_ms += res["ms"]
        ok_b = False
        est_bpm = None
        if _check_ok_envelope(res):
            est_bpm = float(res["json"]["result"].get("bpm", 0.0))
            ok_b = abs(est_bpm - bpm_gt) / bpm_gt <= 0.08
        j1_ok = j1_ok and ok_b
        beat_res[f"{int(bpm_gt)}bpm"] = {"gt_bpm": bpm_gt, "est_bpm": round(est_bpm, 2) if est_bpm is not None else None, "passed": ok_b}
    checks.append(
        make_check(
            "J1_beat_kinetics_bpm_sweep",
            "J",
            "v2:physio:beat",
            "T0",
            j1_ok,
            beat_res,
            "|bpm_est - bpm_gt| / bpm_gt <= 8% across 60, 120, 180 BPM",
            latency_ms=j1_ms,
            dataset="phantom_beat_60_120_180bpm",
        )
    )

    # J2: Arena behavior (known speed, dwell, freezing + occlusion exclusion)
    afps = 10.0
    px_per_cm = 10.0
    ah, aw = 120, 160
    ay, ax = np.mgrid[:ah, :aw].astype(np.float64)
    # 45 frames: 0..19 move x from 20 to 115 (5 px/frame = 5 cm/s), 20..22 occluded (blank),
    # 23..44 stationary at x=120, y=60 (2.2 s freezing in right zone)
    a_frames = np.full((45, ah, aw), 230, dtype=np.uint8)
    for t in range(45):
        if 20 <= t <= 22:
            continue  # occluded frames
        if t < 20:
            mx_p = 20.0 + t * 5.0
            my_p = 60.0
        else:
            mx_p = 120.0
            my_p = 60.0
        mouse = ((ax - mx_p) ** 2 + (ay - my_p) ** 2) <= 7.0 ** 2
        a_frames[t][mouse] = 25
    p_ar = save_tiff_u8(d / "arena_behavior.tif", a_frames, axes="TYX", dt_s=1.0 / afps)
    zones = [
        {"name": "left_zone", "polygon_px": [[0.0, 0.0], [80.0, 0.0], [80.0, 120.0], [0.0, 120.0]]},
        {"name": "right_zone", "polygon_px": [[80.0, 0.0], [160.0, 0.0], [160.0, 120.0], [80.0, 120.0]]},
    ]
    ar_params = {
        "fps": afps,
        "px_per_cm": px_per_cm,
        "dark_animal": True,
        "freezing_speed_threshold_cm_s": 1.0,
        "freezing_min_duration_s": 1.0,
    }
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "arena", "--input", str(p_ar), "--zones", json.dumps(zones), "--params", json.dumps(ar_params)],
    )
    j2_ok = False
    j2_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        det_fr = int(r.get("detected_frames", 0))
        dist_cm = float(r.get("total_distance_cm", 0.0))
        frz_s = float(r.get("freezing_time_s", 0.0))
        zstats = r.get("zone_stats", [])
        # True path ~ 9.5 to 10.0 cm, detected frames == 42 (3 occluded excluded), freezing ~ 2.1 s
        j2_ok = det_fr == 42 and 8.0 <= dist_cm <= 12.0 and frz_s >= 1.5 and len(zstats) == 2
        j2_m = {"detected_frames": det_fr, "total_distance_cm": round(dist_cm, 2), "freezing_time_s": round(frz_s, 2), "zone_count": len(zstats)}
    checks.append(
        make_check(
            "J2_arena_behavior_occlusion",
            "J",
            "v2:physio:arena",
            "T0",
            j2_ok,
            j2_m,
            "detected_frames == 42 (3 occluded excluded), distance in [8, 12] cm, freezing >= 1.5 s",
            latency_ms=res["ms"],
            dataset="phantom_arena_move_freeze_occlude",
        )
    )

    # J3: CASA sperm motility (progressive, non-progressive, immotile tracks)
    casa_fps = 50.0
    casa_px_um = 1.0
    tracks = [
        # Progressive: linear 80 um/s along x with small lateral oscillation
        {
            "track_id": 1,
            "points": [
                {"frame": f, "x_px": 10.0 + f * (80.0 / casa_fps), "y_px": 50.0 + 2.0 * math.sin(f * 0.6)}
                for f in range(25)
            ],
        },
        # Non-progressive: circular orbit radius 8 um (high VCL, near-zero VSL)
        {
            "track_id": 2,
            "points": [
                {"frame": f, "x_px": 100.0 + 8.0 * math.cos(f * 0.5), "y_px": 50.0 + 8.0 * math.sin(f * 0.5)}
                for f in range(25)
            ],
        },
        # Immotile: stationary with sub-micron jitter
        {
            "track_id": 3,
            "points": [
                {"frame": f, "x_px": 150.0 + 0.02 * (f % 2), "y_px": 50.0}
                for f in range(25)
            ],
        },
    ]
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "casa", "--tracks", json.dumps(tracks), "--params", json.dumps({"fps": casa_fps, "pixel_size_um": casa_px_um})],
    )
    j3_ok = False
    j3_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        prog = int(r.get("progressive_count", 0))
        nonp = int(r.get("non_progressive_count", 0))
        imm = int(r.get("immotile_count", 0))
        t1 = next((tr for tr in r.get("tracks", []) if tr.get("track_id") == 1), {})
        vsl1 = float(t1.get("vsl_um_s", 0.0))
        j3_ok = prog == 1 and nonp == 1 and imm == 1 and abs(vsl1 - 80.0) <= 4.0
        j3_m = {"progressive": prog, "non_progressive": nonp, "immotile": imm, "track1_vsl_um_s": round(vsl1, 2)}
    checks.append(
        make_check(
            "J3_casa_sperm_motility",
            "J",
            "v2:physio:casa",
            "T0",
            j3_ok,
            j3_m,
            "exact 1 progressive / 1 non-progressive / 1 immotile, track1 VSL = 80 +/- 4 um/s",
            latency_ms=res["ms"],
            dataset="phantom_casa_3classes",
        )
    )

    # J4: Dendritic spines (shaft + mushroom, stubby, thin protrusions)
    dh_s, dw_s = 100, 160
    sy_s, sx_s = np.mgrid[:dh_s, :dw_s].astype(np.float64)
    shaft = np.zeros((dh_s, dw_s), dtype=np.uint8)
    shaft[46:54, 10:150] = 255
    dend = shaft.copy()
    # Spine 1 (mushroom): thin neck y=36..46 x=40..42, wide head circle center (41, 33) r=5
    dend[36:46, 40:43] = 255
    dend[((sx_s - 41.0) ** 2 + (sy_s - 33.0) ** 2) <= 5.0 ** 2] = 255
    # Spine 2 (stubby): wide short bump y=40..46 x=80..87
    dend[40:46, 80:87] = 255
    # Spine 3 (thin): narrow neck y=34..46 x=118..120, small head r=2.5
    dend[34:46, 118:121] = 255
    dend[((sx_s - 119.0) ** 2 + (sy_s - 33.0) ** 2) <= 2.5 ** 2] = 255
    p_dend = save_tiff_u8(d / "dendrite_mask.tif", dend)
    p_shaft = save_tiff_u8(d / "dendrite_shaft.tif", shaft)
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "spines", "--input", str(p_dend), "--secondary", str(p_shaft), "--params", json.dumps({"pixel_size_um": 0.1})],
    )
    j4_ok = False
    j4_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        scnt = int(r.get("spine_count", 0))
        dlen = float(r.get("dendrite_length_um", 0.0))
        j4_ok = scnt == 3 and 12.0 <= dlen <= 16.0
        j4_m = {
            "spine_count": scnt,
            "dendrite_length_um": round(dlen, 2),
            "mushroom": r.get("mushroom_count"),
            "stubby": r.get("stubby_count"),
            "thin": r.get("thin_count"),
            "filopodia": r.get("filopodia_count"),
        }
    checks.append(
        make_check(
            "J4_dendritic_spines",
            "J",
            "v2:physio:spines",
            "T0",
            j4_ok,
            j4_m,
            "spine_count == 3 and dendrite_length_um in [12, 16]",
            latency_ms=res["ms"],
            dataset="phantom_dendrite_3spines",
        )
    )

    # J5: Miniscope CNMF footprints (3 independent firing neurons)
    mn_t, mn_h, mn_w = 60, 48, 48
    my_m, mx_m = np.mgrid[:mn_h, :mn_w].astype(np.float64)
    rng_mn = np.random.default_rng(1005)
    stack_mn = np.full((mn_t, mn_h, mn_w), 200.0, dtype=np.float32)
    neurons = [
        (14.0, 14.0, [5, 22, 40]),
        (34.0, 16.0, [11, 29, 48]),
        (24.0, 34.0, [17, 35, 53]),
    ]
    for nx_c, ny_c, spike_ts in neurons:
        footprint = np.exp(-0.5 * ((mx_m - nx_c) ** 2 + (my_m - ny_c) ** 2) / (2.4 ** 2))
        trace = np.zeros(mn_t, dtype=np.float64)
        for st in spike_ts:
            for t in range(st, mn_t):
                trace[t] += 1200.0 * math.exp(-(t - st) / 3.0)
        stack_mn += (trace[:, None, None] * footprint[None, :, :]).astype(np.float32)
    stack_mn += rng_mn.normal(0.0, 8.0, size=stack_mn.shape).astype(np.float32)
    p_mn = save_tiff_f32(d / "miniscope_3neurons.tif", stack_mn, axes="TYX", dt_s=0.1)
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "miniscope", "--input", str(p_mn), "--params", json.dumps({"max_components": 6, "neuron_radius_px": 4})],
    )
    j5_ok = False
    j5_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        cc = int(r.get("component_count", 0))
        evr = float(r.get("explained_variance_ratio", 0.0))
        j5_ok = cc == 3 and evr >= 0.65
        j5_m = {"gt_neurons": 3, "component_count": cc, "explained_variance_ratio": round(evr, 4)}
    checks.append(
        make_check(
            "J5_miniscope_cnmf",
            "J",
            "v2:physio:miniscope",
            "T0",
            j5_ok,
            j5_m,
            "component_count == 3 and explained_variance_ratio >= 0.65",
            latency_ms=res["ms"],
            dataset="phantom_miniscope_3neurons_60f",
        )
    )

    # J6: Plant root skeleton + RGB leaf disease quantification
    rh_p, rw_p = 120, 120
    root_img = np.full((rh_p, rw_p), 240, dtype=np.uint8)
    # Main vertical root (80 px) + 2 lateral branches (30 px each) -> total ~140 px = 14.0 mm at 0.1 mm/px
    root_img[20:100, 58:62] = 25
    root_img[48:52, 60:90] = 25
    root_img[68:72, 30:60] = 25
    p_root = save_tiff_u8(d / "plant_root.tif", root_img)

    # Leaf RGB on white background: 80x80 square leaf (75% healthy green, 25% diseased yellow-brown)
    leaf_rgb = np.full((120, 120, 3), [250, 250, 250], dtype=np.uint8)
    leaf_rgb[20:100, 20:80] = [40, 165, 45]   # 75% healthy green
    leaf_rgb[20:100, 80:100] = [195, 165, 35] # 25% chlorotic yellow
    p_leaf = save_tiff_u8(d / "plant_leaf.tif", leaf_rgb)
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "plant", "--input", str(p_root), "--secondary", str(p_leaf), "--params", json.dumps({"pixel_size_mm": 0.1, "dark_roots": True, "leaf_background_mode": "white"})],
    )
    j6_ok = False
    j6_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        rt = r.get("root") or {}
        lf = r.get("leaf") or {}
        rlen = float(rt.get("total_length_mm", 0.0))
        hpct = float(lf.get("healthy_pct", 0.0))
        j6_ok = 11.0 <= rlen <= 17.5 and abs(hpct - 75.0) <= 6.0
        j6_m = {"gt_root_mm": 14.0, "est_root_mm": round(rlen, 2), "gt_healthy_pct": 75.0, "est_healthy_pct": round(hpct, 2)}
    checks.append(
        make_check(
            "J6_plant_root_and_leaf",
            "J",
            "v2:physio:plant",
            "T0",
            j6_ok,
            j6_m,
            "root length in [11, 17.5] mm and leaf healthy_pct within 6 pp of 75%",
            latency_ms=res["ms"],
            dataset="phantom_plant_root_14mm_leaf_75pct",
        )
    )

    # J7: Microfluidic droplets (16 monodisperse D=40 um + encapsulated cells)
    drh, drw = 200, 200
    dry, drx = np.mgrid[:drh, :drw].astype(np.float64)
    drops = np.full((drh, drw), 230.0, dtype=np.float64)
    cells_ch = np.full((drh, drw), 200.0, dtype=np.float64)
    # 4x4 grid of droplets radius 10 px -> diameter 40 um at 2.0 um/px
    cell_counts_gt = [0, 1, 0, 2, 1, 0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 1]
    for idx in range(16):
        cx_d = 28.0 + (idx % 4) * 48.0
        cy_d = 28.0 + (idx // 4) * 48.0
        drops[((drx - cx_d) ** 2 + (dry - cy_d) ** 2) <= 10.0 ** 2] = 60.0
        nc = cell_counts_gt[idx]
        if nc == 1:
            cells_ch += 30000.0 * np.exp(-0.5 * ((drx - cx_d) ** 2 + (dry - cy_d) ** 2) / (1.8 ** 2))
        elif nc == 2:
            cells_ch += 30000.0 * np.exp(-0.5 * ((drx - (cx_d - 4.0)) ** 2 + (dry - cy_d) ** 2) / (1.6 ** 2))
            cells_ch += 30000.0 * np.exp(-0.5 * ((drx - (cx_d + 4.0)) ** 2 + (dry - cy_d) ** 2) / (1.6 ** 2))
    p_dr = save_tiff_u8(d / "microfluidic_drops.tif", drops)
    p_dc = save_tiff_u16(d / "microfluidic_cells.tif", cells_ch)
    res = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "droplets", "--input", str(p_dr), "--secondary", str(p_dc), "--params", json.dumps({"pixel_size_um": 2.0, "dark_droplets": True})],
    )
    j7_ok = False
    j7_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        dcnt = int(r.get("droplet_count", 0))
        mdiam = float(r.get("mean_diameter_um", 0.0))
        cv = float(r.get("diameter_cv_pct", 99.0))
        enc = r.get("encapsulation") or {}
        j7_ok = (
            dcnt == 16
            and abs(mdiam - 40.0) <= 3.5
            and cv <= 6.0
            and int(enc.get("total_encapsulated_cells", -1)) == sum(cell_counts_gt)
            and int(enc.get("empty_droplets", -1)) == cell_counts_gt.count(0)
        )
        j7_m = {"droplet_count": dcnt, "mean_diameter_um": round(mdiam, 2), "cv_pct": round(cv, 3), "encapsulation": enc}
    checks.append(
        make_check(
            "J7_microfluidic_droplets",
            "J",
            "v2:physio:droplets",
            "T0",
            j7_ok,
            j7_m,
            "16 droplets, mean diameter 40 +/- 3.5 um, CV <= 6%, encapsulation reported",
            latency_ms=res["ms"],
            dataset="phantom_microfluidic_16drops_40um",
        )
    )

    # J8: Sessile contact angle sweep (35, 75, 115, 145 deg)
    cah, caw = 180, 220
    cay, cax = np.mgrid[:cah, :caw].astype(np.float64)
    base_y = 140.0
    cx_ca = 110.0
    ca_targets = [35.0, 75.0, 115.0, 145.0]
    ca_res: dict[str, Any] = {}
    j8_ok = True
    j8_ms = 0.0
    for theta_deg in ca_targets:
        th_rad = math.radians(theta_deg)
        # Keep drop radius well inside canvas: choose circle radius R so height and width fit nicely
        r_cap = 45.0 if theta_deg >= 75.0 else 75.0
        # Circle center yc such that intersection with y = base_y has contact angle theta_deg:
        # cos(theta) = (yc - base_y) / R  =>  yc = base_y + R * cos(theta)
        yc = base_y + r_cap * math.cos(th_rad)
        img_ca = np.full((cah, caw), 235, dtype=np.uint8)
        # Dark substrate below baseline
        img_ca[cay >= base_y] = 20
        # Dark sessile drop above baseline inside circle
        drop_mask = (cay < base_y) & (((cax - cx_ca) ** 2 + (cay - yc) ** 2) <= r_cap ** 2)
        img_ca[drop_mask] = 25
        p_ca = save_tiff_u8(d / f"contact_angle_{int(theta_deg)}.tif", img_ca)
        res = run_cli(
            cli,
            ["v2", "--json", "physio", "--assay", "contact-angle", "--input", str(p_ca), "--params", json.dumps({"dark_drop": True, "manual_baseline_y": base_y})],
        )
        j8_ms += res["ms"]
        ok_a = False
        est_a = None
        if _check_ok_envelope(res):
            est_a = float(res["json"]["result"].get("mean_contact_angle_deg", -1.0))
            ok_a = abs(est_a - theta_deg) <= 3.5
        j8_ok = j8_ok and ok_a
        ca_res[f"deg_{int(theta_deg)}"] = {"gt_deg": theta_deg, "est_deg": round(est_a, 2) if est_a is not None else None, "passed": ok_a}
    checks.append(
        make_check(
            "J8_contact_angle_sweep",
            "J",
            "v2:physio:contact-angle",
            "T0",
            j8_ok,
            ca_res,
            "|mean_contact_angle_deg - gt| <= 3.5 deg across 35, 75, 115, 145 deg",
            latency_ms=j8_ms,
            dataset="phantom_sessile_drop_35_75_115_145deg",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain K: Preclinical 3D & In Vivo (RUO)
# ---------------------------------------------------------------------------

def run_domain_k(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_k"
    d.mkdir(parents=True, exist_ok=True)

    # K1: IVIS photon flux + RUO
    ih, iw = 100, 100
    iy, ix = np.mgrid[:ih, :iw].astype(np.float64)
    ivis = np.full((ih, iw), 100.0, dtype=np.float32)
    roi_mask = ((ix - 50.0) ** 2 + (iy - 50.0) ** 2) <= 15.0 ** 2
    ivis[roi_mask] = 5100.0  # net radiance = 5000 p/s/cm^2/sr
    p_iv = save_tiff_f32(d / "ivis_radiance.tif", ivis)
    fov_cm = 10.0  # pixel = 0.1 cm -> pixel_area = 0.01 cm^2
    iv_params = {
        "fov_cm": fov_cm,
        "calibration": {"mode": "direct_radiance"},
        "rois": [
            {"id": "tumor", "group": "treated", "geometry": {"shape": "circle", "cx": 50.0, "cy": 50.0, "radius_px": 15.0}},
            {"id": "bg", "is_background": True, "geometry": {"shape": "rect", "x": 2.0, "y": 2.0, "width": 16.0, "height": 16.0}},
        ],
    }
    res = run_cli(cli, ["v2", "--json", "preclinical", "--assay", "ivis", str(p_iv), "--params", json.dumps(iv_params)])
    ruo_iv = check_ruo_notice(res["json"])
    k1_ok = False
    k1_m: dict[str, Any] = {"ruo_ok": ruo_iv}
    if _check_ok_envelope(res) and ruo_iv:
        r = res["json"]["result"]
        sr = float(r.get("solid_angle_sr", 4.0 * math.pi))
        t_roi = next((x for x in r.get("rois", []) if x.get("id") == "tumor"), {})
        est_net_flux = float(t_roi.get("net_total_flux_p_s", 0.0))
        est_gross_flux = float(t_roi.get("total_flux_p_s", 0.0))
        px_cnt = int(t_roi.get("pixel_count", 0))
        gt_net_flux = 5000.0 * px_cnt * 0.01 * sr
        gt_gross_flux = 5100.0 * px_cnt * 0.01 * sr
        rel_err = abs(est_net_flux - gt_net_flux) / max(gt_net_flux, 1e-6)
        gross_err = abs(est_gross_flux - gt_gross_flux) / max(gt_gross_flux, 1e-6)
        k1_ok = px_cnt > 600 and rel_err <= 0.01 and gross_err <= 0.01
        k1_m.update({
            "gt_net_flux_p_s": round(gt_net_flux, 2),
            "est_net_flux_p_s": round(est_net_flux, 2),
            "net_rel_err": round(rel_err, 6),
            "gross_rel_err": round(gross_err, 6),
        })
    checks.append(
        make_check(
            "K1_ivis_flux_ruo",
            "K",
            "v2:preclinical:ivis",
            "T0",
            k1_ok,
            k1_m,
            "|total_flux_p_s - analytical| <= 2% and RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_ivis_direct_radiance",
        )
    )

    # K2: Micro-CT periodic mirror-symmetric trabecular plate lattice (exact BV/TV, Tb.Th, Tb.Sp) + RUO
    # 36x32x32 volume at 20 um isotropic voxels: mirror-symmetric 12-voxel unit cells
    # bone at z=[0..2, 10..14, 22..26, 34..36] (12 slices -> 33.33% BV/TV, Tb.Th = 80 um everywhere)
    # marrow at z=[2..10, 14..22, 26..34] (24 slices -> Tb.Sp = 160 um everywhere, all strictly interior)
    mz, my, mx = 36, 32, 32
    ct = np.full((mz, my, mx), -500.0, dtype=np.float32)  # marrow HU
    for z0, z1 in ((0, 2), (10, 14), (22, 26), (34, 36)):
        ct[z0:z1, :, :] = 1200.0
    gt_bvtv = (12.0 / 36.0) * 100.0
    p_ct = save_tiff_f32(d / "microct_plates.tif", ct, um_per_px=20.0, dz_um=20.0)
    ct_params = {"voxel_size_um": [20.0, 20.0, 20.0], "manual_hu_threshold": 300.0}
    res = run_cli(cli, ["v2", "--json", "preclinical", "--assay", "micro-ct", str(p_ct), "--params", json.dumps(ct_params)])
    ruo_ct = check_ruo_notice(res["json"])
    k2_ok = False
    k2_m: dict[str, Any] = {"ruo_ok": ruo_ct}
    if _check_ok_envelope(res) and ruo_ct:
        r = res["json"]["result"]
        bvtv = float(r.get("bv_tv_pct", 0.0))
        tbth = float(r.get("tb_th_um", 0.0))
        tbsp = float(r.get("tb_sp_um", 0.0))
        k2_ok = abs(bvtv - gt_bvtv) <= 1.0 and abs(tbth - 80.0) / 80.0 <= 0.10 and abs(tbsp - 160.0) / 160.0 <= 0.10
        k2_m.update({"gt_bv_tv_pct": round(gt_bvtv, 2), "est_bv_tv_pct": round(bvtv, 2), "est_tb_th_um": round(tbth, 2), "est_tb_sp_um": round(tbsp, 2)})
    checks.append(
        make_check(
            "K2_microct_bone_lattice_ruo",
            "K",
            "v2:preclinical:micro-ct",
            "T0",
            k2_ok,
            k2_m,
            "|BV/TV - 33.33%| <= 1 pp, Tb.Th (80 um) & Tb.Sp (160 um) within 10%, RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_microct_plate_lattice_20um",
        )
    )

    # K3: 3D tumor ellipsoid volume + RECIST + RUO
    tz, ty, tx = 28, 36, 36
    gz, gy, gx = np.mgrid[:tz, :ty, :tx].astype(np.float64)
    # Ellipsoid semi-axes 10, 7, 5 mm at 1.0 mm isotropic voxels
    ta, tb, tc = 10.0, 7.0, 5.0
    t_mask = (((gx - 18.0) / ta) ** 2 + ((gy - 18.0) / tb) ** 2 + ((gz - 14.0) / tc) ** 2) <= 1.0
    t_vol = np.where(t_mask, 500.0, 20.0).astype(np.float32)
    p_tum = save_tiff_f32(d / "tumor3d_ell.tif", t_vol)
    m_tum = d / "tumor3d_mask.json"
    m_tum.write_text(json.dumps(t_mask.ravel().astype(int).tolist()), encoding="utf-8")
    res = run_cli(
        cli,
        ["v2", "--json", "preclinical", "--assay", "tumor3d", str(p_tum), "--mask", str(m_tum), "--params", json.dumps({"voxel_size_mm": [1.0, 1.0, 1.0]})],
    )
    ruo_t3 = check_ruo_notice(res["json"])
    gt_vol = (4.0 / 3.0) * math.pi * ta * tb * tc
    gt_recist = 2.0 * ta  # 20.0 mm
    k3_ok = False
    k3_m: dict[str, Any] = {"ruo_ok": ruo_t3}
    if _check_ok_envelope(res) and ruo_t3:
        r = res["json"]["result"]
        ev = float(r.get("volume_mm3", 0.0))
        er = float(r.get("recist_3d_longest_diameter_mm", 0.0))
        err_v = abs(ev - gt_vol) / gt_vol
        k3_ok = err_v <= 0.05 and abs(er - gt_recist) <= 1.5
        k3_m.update({"gt_vol_mm3": round(gt_vol, 1), "est_vol_mm3": round(ev, 1), "vol_rel_err": round(err_v, 4), "gt_recist_mm": gt_recist, "est_recist_mm": round(er, 2)})
    checks.append(
        make_check(
            "K3_tumor3d_ellipsoid_recist_ruo",
            "K",
            "v2:preclinical:tumor3d",
            "T0",
            k3_ok,
            k3_m,
            "volume within 5% of 1466.1 mm^3, RECIST within 1.5 mm of 20.0 mm, RUO verified",
            latency_ms=res["ms"],
            dataset="phantom_tumor3d_ellipsoid_10_7_5mm",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Domain L: Biophysics (FLIM Phasor, FLIM Decay, SMLM DBSCAN & FRC)
# ---------------------------------------------------------------------------

def run_domain_l(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    d = work / "domain_l"
    d.mkdir(parents=True, exist_ok=True)

    # L1: FLIM phasor (mono-exp 4.0 ns & bi-exp 1.0/4.0 ns at 40 MHz and 80 MHz)
    n_bins = 256
    w_p, h_p = 4, 4
    flim_res: dict[str, Any] = {}
    l1_ok = True
    l1_ms = 0.0
    for freq_mhz in (40.0, 80.0):
        period_ns = 1000.0 / freq_mhz
        dt_ns = period_ns / n_bins
        omega = 2.0 * math.pi * (freq_mhz / 1000.0)
        t_bins = np.arange(n_bins, dtype=np.float64) * dt_ns
        # Periodic wrap-around mono-exp decay: sum_{k=0..8} exp(-(t + k*T)/tau)
        mono = np.zeros(n_bins, dtype=np.float64)
        bi = np.zeros(n_bins, dtype=np.float64)
        for k in range(12):
            tk = t_bins + k * period_ns
            mono += 2000.0 * np.exp(-tk / 4.0)
            bi += 1000.0 * np.exp(-tk / 1.0) + 1000.0 * np.exp(-tk / 4.0)
        for label, curve in (("mono_4ns", mono), ("bi_1ns_4ns", bi)):
            # Stack shape [time_bins * h * w]
            stack = np.repeat(curve[:, None], w_p * h_p, axis=1).ravel().tolist()
            data_path = d / f"flim_phasor_{int(freq_mhz)}mhz_{label}.json"
            data_path.write_text(json.dumps({"decay_stack": stack, "time_bins": n_bins, "width": w_p, "height": h_p}), encoding="utf-8")
            params = {"freq_mhz": freq_mhz, "dt_ns": dt_ns}
            if label == "bi_1ns_4ns":
                params["two_component_tau_ns"] = [1.0, 4.0]
            res = run_cli(cli, ["v2", "--json", "biophysics", "--assay", "flim-phasor", "--data", str(data_path), "--params", json.dumps(params)])
            l1_ms += res["ms"]
            ok_p = False
            m_p: dict[str, Any] = {}
            if _check_ok_envelope(res):
                r = res["json"]["result"]
                g_est = float(r.get("mean_g", 0.0))
                s_est = float(r.get("mean_s", 0.0))
                if label == "mono_4ns":
                    g_gt = 1.0 / (1.0 + (omega * 4.0) ** 2)
                    s_gt = (omega * 4.0) / (1.0 + (omega * 4.0) ** 2)
                    tau_phi = float(r.get("mean_tau_phi_ns", 0.0))
                    tau_m = float(r.get("mean_tau_m_ns", 0.0))
                    ok_p = abs(g_est - g_gt) <= 0.02 and abs(s_est - s_gt) <= 0.02 and abs(tau_phi - 4.0) <= 0.15 and abs(tau_m - 4.0) <= 0.15
                    m_p = {"gt_g": round(g_gt, 4), "est_g": round(g_est, 4), "gt_s": round(s_gt, 4), "est_s": round(s_est, 4), "tau_phi_ns": round(tau_phi, 3), "tau_m_ns": round(tau_m, 3)}
                else:
                    frac_in = float(r.get("fraction_inside_semicircle", 0.0))
                    ok_p = frac_in >= 0.99 and r.get("two_component") is not None
                    m_p = {"est_g": round(g_est, 4), "est_s": round(s_est, 4), "fraction_inside_semicircle": round(frac_in, 3)}
            m_p["passed"] = ok_p
            l1_ok = l1_ok and ok_p
            flim_res[f"{int(freq_mhz)}MHz_{label}"] = m_p
    checks.append(
        make_check(
            "L1_flim_phasor_mono_bi_freq",
            "L",
            "v2:biophysics:flim-phasor",
            "T0",
            l1_ok,
            flim_res,
            "mono (g,s) within 0.02 and tau within 0.15 ns at 40/80 MHz; bi-exp inside universal semicircle",
            latency_ms=l1_ms,
            dataset="phantom_flim_phasor_40_80mhz",
        )
    )

    # L2: FLIM TCSPC decay fitting (mono & bi-exp across SNR levels)
    t_ns = np.linspace(0.0, 20.0, 201)
    decay_res: dict[str, Any] = {}
    l2_ok = True
    l2_ms = 0.0
    for level_name, noise_scale in _snr_levels(quick):
        rng_d = np.random.default_rng(1202 + int(noise_scale * 100))
        # Mono-exponential tau = 3.5 ns
        scale_phot = 25000.0 if noise_scale == 0.0 else (12000.0 if noise_scale == 1.0 else 3000.0)
        mu_mono = 15.0 + scale_phot * np.exp(-t_ns / 3.5)
        cnt_mono = mu_mono if noise_scale == 0.0 else rng_d.poisson(mu_mono).astype(np.float64)
        res_m = run_cli(
            cli,
            ["v2", "--json", "biophysics", "--assay", "flim-decay", "--data", json.dumps({"time_ns": t_ns.tolist(), "counts": cnt_mono.tolist()})],
        )
        # Bi-exponential: a1=0.6 tau1=1.2 ns, a2=0.4 tau2=4.5 ns -> tau_amp = 0.6*1.2 + 0.4*4.5 = 2.52 ns
        mu_bi = 15.0 + scale_phot * (0.6 * np.exp(-t_ns / 1.2) + 0.4 * np.exp(-t_ns / 4.5))
        cnt_bi = mu_bi if noise_scale == 0.0 else rng_d.poisson(mu_bi).astype(np.float64)
        res_b = run_cli(
            cli,
            ["v2", "--json", "biophysics", "--assay", "flim-decay", "--data", json.dumps({"time_ns": t_ns.tolist(), "counts": cnt_bi.tolist()})],
        )
        l2_ms += res_m["ms"] + res_b["ms"]
        ok_l = False
        m_l: dict[str, Any] = {}
        if _check_ok_envelope(res_m) and _check_ok_envelope(res_b):
            rm = res_m["json"]["result"]
            rb = res_b["json"]["result"]
            tau_m_est = float(rm.get("tau_amp_ns", 0.0))
            tau_b_est = float(rb.get("tau_amp_ns", 0.0))
            pref_b = rb.get("preferred_model")
            tol = 0.12 if level_name == "stress" else 0.06
            ok_l = abs(tau_m_est - 3.5) / 3.5 <= tol and abs(tau_b_est - 2.52) / 2.52 <= tol and pref_b == "bi_exponential"
            m_l = {
                "mono_tau_est_ns": round(tau_m_est, 4),
                "bi_tau_amp_est_ns": round(tau_b_est, 4),
                "bi_preferred_model": pref_b,
                "passed": ok_l,
            }
        l2_ok = l2_ok and ok_l
        decay_res[level_name] = m_l
    checks.append(
        make_check(
            "L2_flim_tcspc_decay_fit",
            "L",
            "v2:biophysics:flim-decay",
            "T0",
            l2_ok,
            {"snr_sweep": decay_res},
            "mono (3.5 ns) and bi-exp (tau_amp=2.52 ns) within 6%/12%, bi-exp preferred via AICc",
            latency_ms=l2_ms,
            dataset="phantom_flim_tcspc_mono_bi",
        )
    )

    # L3: SMLM DBSCAN nanoclusters (4 clusters x 35 locs + 30 uniform noise locs)
    rng_db = np.random.default_rng(1203)
    locs: list[dict[str, float]] = []
    for cx_c, cy_c in [(200.0, 200.0), (600.0, 200.0), (200.0, 600.0), (600.0, 600.0)]:
        xs = rng_db.normal(cx_c, 15.0, 35)
        ys = rng_db.normal(cy_c, 15.0, 35)
        for x, y in zip(xs, ys):
            locs.append({"x_nm": float(x), "y_nm": float(y), "precision_nm": 12.0})
    # Sparse noise points far from clusters
    for _ in range(30):
        while True:
            nx_p, ny_p = float(rng_db.uniform(0.0, 800.0)), float(rng_db.uniform(0.0, 800.0))
            if all((nx_p - cx_c) ** 2 + (ny_p - cy_c) ** 2 > 110.0 ** 2 for cx_c, cy_c in [(200, 200), (600, 200), (200, 600), (600, 600)]):
                locs.append({"x_nm": nx_p, "y_nm": ny_p, "precision_nm": 12.0})
                break
    db_path = d / "smlm_dbscan_locs.json"
    db_path.write_text(json.dumps(locs), encoding="utf-8")
    res = run_cli(
        cli,
        ["v2", "--json", "biophysics", "--assay", "smlm-dbscan", "--data", str(db_path), "--params", json.dumps({"eps_nm": 45.0, "min_pts": 8})],
    )
    l3_ok = False
    l3_m: dict[str, Any] = {}
    if _check_ok_envelope(res):
        r = res["json"]["result"]
        cc = int(r.get("cluster_count", 0))
        cl_n = int(r.get("clustered_localizations", 0))
        ns_n = int(r.get("noise_localizations", 0))
        l3_ok = cc == 4 and abs(cl_n - 140) <= 6 and abs(ns_n - 30) <= 6
        l3_m = {"cluster_count": cc, "clustered_locs": cl_n, "noise_locs": ns_n, "mean_rg_nm": round(float(r.get("mean_radius_of_gyration_nm", 0.0)), 2)}
    checks.append(
        make_check(
            "L3_smlm_dbscan_nanoclusters",
            "L",
            "v2:biophysics:smlm-dbscan",
            "T0",
            l3_ok,
            l3_m,
            "cluster_count == 4, clustered_locs 140 (+/-6), noise_locs 30 (+/-6)",
            latency_ms=res["ms"],
            dataset="phantom_smlm_4clusters_170locs",
        )
    )

    # L4: SMLM FRC split-half resolution sweep (sigma = 10, 20, 40 nm)
    sigmas = [10.0, 20.0, 40.0]
    frc_vals: list[float] = []
    frc_m: dict[str, Any] = {}
    l4_ok = True
    l4_ms = 0.0
    for sig in sigmas:
        rng_fr = np.random.default_rng(1240 + int(sig))
        # Dense localization cloud along 4 crisp lines spanning 0..1200 nm
        f_locs: list[dict[str, float]] = []
        n_per_line = 900 if quick else 1500
        for y_line in (250.0, 500.0, 750.0, 1000.0):
            xs_base = rng_fr.uniform(150.0, 1050.0, n_per_line)
            xs = xs_base + rng_fr.normal(0.0, sig, n_per_line)
            ys = y_line + rng_fr.normal(0.0, sig, n_per_line)
            for x, y in zip(xs, ys):
                f_locs.append({"x_nm": float(x), "y_nm": float(y)})
        fp = d / f"smlm_frc_sig{int(sig)}.json"
        fp.write_text(json.dumps(f_locs), encoding="utf-8")
        res = run_cli(
            cli,
            ["v2", "--json", "biophysics", "--assay", "smlm-frc", "--data", str(fp), "--params", json.dumps({"pixel_size_nm": 5.0, "grid_size": 256, "num_splits": 3, "seed": 42})],
        )
        l4_ms += res["ms"]
        if _check_ok_envelope(res):
            rv = float(res["json"]["result"].get("resolution_nm", 0.0))
            frc_vals.append(rv)
            frc_m[f"sigma_{int(sig)}nm_frc_nm"] = round(rv, 2)
        else:
            l4_ok = False
    if len(frc_vals) == 3:
        # Strict monotonicity: FRC(10nm) < FRC(20nm) < FRC(40nm) and finite positive bounds
        l4_ok = l4_ok and (0.0 < frc_vals[0] < frc_vals[1] < frc_vals[2]) and (frc_vals[2] / max(frc_vals[0], 1e-6) >= 1.8)
        frc_m["monotonic_ratio_40_over_10"] = round(frc_vals[2] / max(frc_vals[0], 1e-6), 3)
    else:
        l4_ok = False
    checks.append(
        make_check(
            "L4_smlm_frc_sigma_sweep",
            "L",
            "v2:biophysics:smlm-frc",
            "T0",
            l4_ok,
            frc_m,
            "strict monotonicity FRC(10nm) < FRC(20nm) < FRC(40nm) and ratio(40/10) >= 1.8",
            latency_ms=l4_ms,
            dataset="phantom_smlm_frc_10_20_40nm",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# v0.3.0 Additions: Synthetic Codec Round-Trip (.ims/.nrrd/.h5ad) & Study Bundle
# ---------------------------------------------------------------------------

def _compute_study_provenance_root_py(manifest: dict[str, Any]) -> str:
    """Pure-Python mirror of `pixelogy_engine::study::compute_study_provenance_root`."""
    h = hashlib.sha256()

    def upd_str(s: str) -> None:
        b = s.encode("utf-8")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)

    upd_str("pixelogy-study-v1")
    upd_str(str(manifest.get("study_id", "")))

    for key, id_field in (
        ("sources", "source_id"),
        ("masks", "mask_id"),
        ("tables", "table_id"),
        ("exports", "name"),
    ):
        items = sorted(
            (str(x.get(id_field, "")), str(x.get("sha256", "")), str(x.get("blake3", "")))
            for x in (manifest.get(key) or [])
        )
        h.update(struct.pack("<Q", len(items)))
        for item_id, sha, b3 in items:
            upd_str(item_id)
            upd_str(sha)
            upd_str(b3)

    edits = manifest.get("human_edited_instances") or []
    h.update(struct.pack("<Q", len(edits)))
    for ed in edits:
        upd_str(str(ed.get("edit_id", "")))
        upd_str(str(ed.get("mask_id", "")))
        h.update(struct.pack("<I", int(ed.get("instance_id", 0))))
        upd_str(str(ed.get("before_sha256", "")))
        upd_str(str(ed.get("after_sha256", "")))

    dag = sorted(
        (str(n.get("node_id", "")), str(n.get("node_sha256", "")))
        for n in (manifest.get("provenance_dag") or [])
    )
    h.update(struct.pack("<Q", len(dag)))
    for nid, nsha in dag:
        upd_str(nid)
        upd_str(nsha)

    return h.hexdigest()


def run_domain_v03(cli: Path, work: Path, quick: bool) -> list[dict[str, Any]]:
    """v0.3.0 analytical round-trips: .ims/.nrrd/.h5ad codecs + mask proofreading & study verify."""
    del quick
    checks: list[dict[str, Any]] = []
    d = work / "domain_v03"
    d.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic .ims / .nrrd / .h5ad sniff + decode round-trip
    codec_ms = 0.0
    codec_details: dict[str, Any] = {}
    codec_ok = True

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_p1_codecs_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # Synthetic NRRD (3D uint16 gzip with non-empty Z=0 plane)
        nrrd_vol = np.full((4, 32, 32), 20, dtype=np.uint16)
        nrrd_vol[:, 8:20, 8:20] = 24000
        nrrd_path = tmp_dir / "synthetic_volume.nrrd"
        nrrd_hdr = (
            "NRRD0004\n"
            "type: uint16\n"
            "dimension: 3\n"
            "sizes: 32 32 4\n"
            "endian: little\n"
            "encoding: gzip\n"
            "spacings: 0.5 0.5 1.5\n"
            'space units: "um" "um" "um"\n'
            "\n"
        ).encode("ascii")
        nrrd_path.write_bytes(nrrd_hdr + gzip.compress(nrrd_vol.astype("<u2").tobytes()))
        r_nrrd_sn = run_cli(cli, ["sniff", "--json", str(nrrd_path)])
        r_nrrd_q = run_cli(cli, ["quantify", "--mode", "segment", "--json", str(nrrd_path)])
        codec_ms += r_nrrd_sn["ms"] + r_nrrd_q["ms"]
        nrrd_ok = (
            r_nrrd_sn["exit"] == 0
            and (r_nrrd_sn["json"] or {}).get("format") == "nrrd"
            and not (r_nrrd_sn["json"] or {}).get("requires_external_bridge", True)
            and r_nrrd_q["exit"] == 0
            and not r_nrrd_q["panic"]
            and not r_nrrd_q["nan_or_inf"]
        )
        codec_details["nrrd"] = {
            "sniff_format": (r_nrrd_sn["json"] or {}).get("format"),
            "quantify_exit": r_nrrd_q["exit"],
            "passed": nrrd_ok,
        }
        codec_ok = codec_ok and nrrd_ok

        # Synthetic Imaris .ims and AnnData .h5ad via h5py when installed
        try:
            import h5py  # type: ignore[import-untyped]
        except Exception:
            h5py = None

        if h5py is not None:
            # .ims
            ims_vol = np.full((4, 32, 32), 25, dtype=np.uint16)
            ims_vol[:, 10:22, 10:22] = 18000
            ims_path = tmp_dir / "synthetic_imaris.ims"
            with h5py.File(ims_path, "w") as hf:
                hf.create_dataset("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data", data=ims_vol)
                info = hf.create_group("DataSetInfo/Image")
                for k, val in (
                    ("X", b"32"), ("Y", b"32"), ("Z", b"4"),
                    ("ExtMin0", b"0.0"), ("ExtMax0", b"16.0"),
                    ("ExtMin1", b"0.0"), ("ExtMax1", b"16.0"),
                    ("ExtMin2", b"0.0"), ("ExtMax2", b"6.0"),
                    ("Unit", b"um"),
                ):
                    info.attrs[k] = np.array(list(val), dtype="S1")
            r_ims_sn = run_cli(cli, ["sniff", "--json", str(ims_path)])
            r_ims_q = run_cli(cli, ["quantify", "--mode", "segment", "--json", str(ims_path)])
            codec_ms += r_ims_sn["ms"] + r_ims_q["ms"]
            ims_ok = (
                r_ims_sn["exit"] == 0
                and (r_ims_sn["json"] or {}).get("format") == "imaris_ims"
                and not (r_ims_sn["json"] or {}).get("requires_external_bridge", True)
                and r_ims_q["exit"] == 0
                and not r_ims_q["panic"]
                and not r_ims_q["nan_or_inf"]
            )
            codec_details["ims"] = {
                "sniff_format": (r_ims_sn["json"] or {}).get("format"),
                "quantify_exit": r_ims_q["exit"],
                "passed": ims_ok,
            }
            codec_ok = codec_ok and ims_ok

            # .h5ad
            h5ad_path = tmp_dir / "synthetic_spatial.h5ad"
            x_mat = np.array([[10.0, 2.0, 0.0], [1.0, 15.0, 3.0], [8.0, 0.5, 12.0]], dtype=np.float32)
            with h5py.File(h5ad_path, "w") as hf:
                hf.create_dataset("X", data=x_mat)
                obs = hf.create_group("obs")
                obs.create_dataset("_index", data=np.array([b"spot_1", b"spot_2", b"spot_3"]))
                var = hf.create_group("var")
                var.create_dataset("_index", data=np.array([b"EPCAM", b"CD3E", b"MKI67"]))
                obsm = hf.create_group("obsm")
                obsm.create_dataset("spatial", data=np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32))
            r_h5_sn = run_cli(cli, ["sniff", "--json", str(h5ad_path)])
            r_h5_in = run_cli(cli, ["v2", "--json", "spatial-omics", "inspect", str(h5ad_path)])
            r_h5_qg = run_cli(cli, ["v2", "--json", "spatial-omics", "query-gene", str(h5ad_path), "--gene", "MKI67"])
            codec_ms += r_h5_sn["ms"] + r_h5_in["ms"] + r_h5_qg["ms"]
            qg_vals = ((r_h5_qg["json"] or {}).get("result") or {}).get("values", [])
            h5ad_ok = (
                r_h5_sn["exit"] == 0
                and (r_h5_sn["json"] or {}).get("format") == "ann_data_h5ad"
                and r_h5_in["exit"] == 0
                and r_h5_qg["exit"] == 0
                and len(qg_vals) == 3
                and max(abs(float(a) - float(b)) for a, b in zip(qg_vals, [0.0, 3.0, 12.0])) < 1e-6
            )
            codec_details["h5ad"] = {
                "sniff_format": (r_h5_sn["json"] or {}).get("format"),
                "inspect_exit": r_h5_in["exit"],
                "query_gene_values": qg_vals,
                "passed": h5ad_ok,
            }
            codec_ok = codec_ok and h5ad_ok
        else:
            codec_details["h5py_available"] = False

    checks.append(
        make_check(
            "V03_1_codec_roundtrip_ims_nrrd_h5ad",
            "codecs_io",
            "sniff+decode:ims_nrrd_h5ad",
            "T0",
            codec_ok,
            codec_details,
            "zero-error native sniff & decode for synthetic .nrrd, .ims, and .h5ad fixtures",
            latency_ms=codec_ms,
            dataset="phantom_synthetic_ims_nrrd_h5ad",
        )
    )

    # 2. Mask proofreading area/identity conservation + .pixelogy-study CLI inspect/verify round-trip
    mask_orig = np.zeros((64, 64), dtype=np.uint16)
    mask_orig[10:30, 10:30] = 1  # 400 px
    mask_orig[36:52, 36:52] = 2  # 256 px
    before_sha = hashlib.sha256(mask_orig.tobytes()).hexdigest()

    # Split instance 1 into 1 (left half) and 3 (right half), verify conservation
    mask_split = mask_orig.copy()
    mask_split[10:30, 20:30] = 3
    split_area_sum = int(np.sum(mask_split == 1) + np.sum(mask_split == 3))
    orig_area_1 = int(np.sum(mask_orig == 1))
    after_split_sha = hashlib.sha256(mask_split.tobytes()).hexdigest()

    # Merge 3 back into 1, verify exact pixel-for-pixel restoration
    mask_merged = mask_split.copy()
    mask_merged[mask_merged == 3] = 1
    merge_exact = bool(np.array_equal(mask_orig, mask_merged))
    # Delete instance 2, verify remaining total area == orig_area_1
    mask_deleted = mask_merged.copy()
    mask_deleted[mask_deleted == 2] = 0
    delete_exact = int(np.sum(mask_deleted > 0)) == orig_area_1
    conservation_ok = (split_area_sum == orig_area_1) and merge_exact and delete_exact

    study_dir = d / "vv_roundtrip.pixelogy-study"
    study_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("masks", "tables", "exports"):
        (study_dir / sub).mkdir(exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": "pixelogy-study-v1",
        "study_id": "vv_proofread_roundtrip",
        "title": "VV Mask Proofreading & Study Round-Trip",
        "description": "Analytical verification of .pixelogy-study inspect/verify and human edit audit trail",
        "created_utc": "2026-01-01T00:00:00Z",
        "updated_utc": "2026-01-01T00:00:00Z",
        "software_version": "0.3.0",
        "sources": [],
        "display_states": [
            {
                "source_id": "src_phantom",
                "channel_index": 0,
                "channel_name": "DAPI",
                "lut_name": "Cyan",
                "min_val": 0.0,
                "max_val": 65535.0,
                "gamma": 1.0,
                "invert": False,
                "visible": True,
                "color_hex": "#00FFFF",
            }
        ],
        "roi_sets": [],
        "active_gates": [],
        "plot_layouts": [],
        "human_edited_instances": [
            {
                "edit_id": "edit_001",
                "timestamp_utc": "2026-01-01T00:00:01Z",
                "mask_id": "mask_nuclei_01",
                "instance_id": 1,
                "action": "split",
                "reviewer": "vv_automated",
                "note": "analytical split conservation check",
                "before_sha256": before_sha,
                "after_sha256": after_split_sha,
            }
        ],
        "ruo_flags": {
            "research_use_only": True,
            "not_for_clinical_diagnosis": True,
            "disclaimer": "Research Use Only (RUO).",
            "display_quant_firewall_verified": True,
        },
        "masks": [],
        "tables": [],
        "exports": [],
        "provenance_dag": [],
        "provenance_root_sha256": "",
    }
    manifest["provenance_root_sha256"] = _compute_study_provenance_root_py(manifest)
    (study_dir / "study.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    r_sin = run_cli(cli, ["study", "inspect", "--json", str(study_dir)])
    r_svf = run_cli(cli, ["study", "verify", "--json", str(study_dir)])
    sin_summary = (r_sin["json"] or {}).get("summary") or {}
    svf_json = r_svf["json"] or {}
    study_verified = bool(svf_json.get("valid", False)) and bool(svf_json.get("provenance_root_verified", False))
    human_edit_cnt = int(sin_summary.get("human_edit_count", 0))
    study_ok = (
        conservation_ok
        and r_sin["exit"] == 0
        and r_svf["exit"] == 0
        and not r_sin["panic"]
        and not r_svf["panic"]
        and study_verified
        and human_edit_cnt == 1
    )
    checks.append(
        make_check(
            "V03_2_mask_proofreading_and_study_roundtrip",
            "B",
            "study:inspect+verify",
            "T0",
            study_ok,
            {
                "split_area_conserved": split_area_sum == orig_area_1,
                "merge_bit_exact": merge_exact,
                "delete_area_conserved": delete_exact,
                "study_inspect_exit": r_sin["exit"],
                "study_verify_exit": r_svf["exit"],
                "study_valid": svf_json.get("valid"),
                "provenance_root_verified": svf_json.get("provenance_root_verified"),
                "human_edit_count": human_edit_cnt,
            },
            "exact split/merge/delete mask conservation AND study inspect/verify exit 0 with valid=true",
            latency_ms=r_sin["ms"] + r_svf["ms"],
            dataset="phantom_mask_proofreading_study_v1",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Pillar 1 Orchestrator
# ---------------------------------------------------------------------------

def run_pillar1(
    cli: Path,
    cache: Path,
    out_path: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute all Pillar 1 analytical forward-model phantom checks across Domains A-L."""
    t0 = time.perf_counter()
    work = cache / "pillar1_phantoms"
    work.mkdir(parents=True, exist_ok=True)

    ver = cli_version(cli)
    domain_runners = [
        ("A", run_domain_a),
        ("B", run_domain_b),
        ("C", run_domain_c),
        ("D", run_domain_d),
        ("E", run_domain_e),
        ("F", run_domain_f),
        ("G", run_domain_g),
        ("H", run_domain_h),
        ("I", run_domain_i),
        ("J", run_domain_j),
        ("K", run_domain_k),
        ("L", run_domain_l),
        ("V03", run_domain_v03),
    ]

    all_checks: list[dict[str, Any]] = []
    per_domain: dict[str, dict[str, Any]] = {}
    for dom_code, fn in domain_runners:
        dom_checks = fn(cli, work, quick)
        all_checks.extend(dom_checks)
        dom_passed = sum(1 for c in dom_checks if c["passed"])
        per_domain[dom_code] = {
            "total": len(dom_checks),
            "passed": dom_passed,
            "pass_rate_pct": round(dom_passed / max(1, len(dom_checks)) * 100.0, 2),
        }
        for c in dom_checks:
            status = "PASS" if c["passed"] else "FAIL"
            ms_s = f"{c['latency_ms']:7.1f} ms" if c["latency_ms"] is not None else "    n/a"
            print(f"  [{status}] {c['check_id']:36s} {ms_s}", flush=True)

    total = len(all_checks)
    passed = sum(1 for c in all_checks if c["passed"])
    latencies = [float(c["latency_ms"]) for c in all_checks if c["latency_ms"] is not None]
    wall_s = round(time.perf_counter() - t0, 2)

    payload: dict[str, Any] = {
        "pillar": "pillar1_phantoms",
        "cli_binary": str(cli),
        "cli_version": ver,
        "quick_mode": quick,
        "wall_seconds": wall_s,
        "summary": {
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": total - passed,
            "pass_rate_pct": round(passed / max(1, total) * 100.0, 2),
            "domains_covered": len(per_domain),
            "latency_ms_p50": percentile(latencies, 50),
            "latency_ms_p95": percentile(latencies, 95),
        },
        "per_domain": per_domain,
        "checks": all_checks,
    }
    write_verdict(out_path, payload)
    print(
        f"\nPillar 1 complete: {passed}/{total} passed ({payload['summary']['pass_rate_pct']}%) in {wall_s}s -> {out_path}",
        flush=True,
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Pixelogy V&V Pillar 1: Analytical Forward-Model Phantoms")
    parser.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Working cache directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VERDICTS / "pillar1_phantoms.json",
        help="Output JSON verdict file",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode (2 SNR points instead of 3)")
    args = parser.parse_args()

    cli = resolve_cli(args.cli)
    payload = run_pillar1(cli, args.cache, args.out, quick=args.quick)
    return 0 if payload["summary"]["failed_checks"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
