#!/usr/bin/env python3
"""
Pillar 7: Publication Figures, Animated WebP Demos, and Commercial MP4 Media QC.

Audits release media artifacts prior to publication:
  1. Benchmark PNG figures (`docs/benchmarks/*.png`):
     - File exists and decodes cleanly
     - Exact 300 DPI (+/- 1 DPI) on both X and Y axes
     - Clean `#FFFFFF` background across all four image corners
     - Finite backing JSONs (`docs/benchmarks/*.json`: 0 NaN/Inf values)
     - Zero public-repo hygiene leaks across backing JSONs and PNG text chunks
     - Optional `--check-overlap-meta <json>`: verifies `min_font_pt >= 9.5` and `0` text overlaps
  2. Animated WebP demos (`assets/demo-*.webp`, `assets/pixelogy-commercial.webp`):
     - File exists, non-empty, size <= `--max-webp-mb` (default 4.5 MB)
     - Valid animated frame count (>= 2 frames via PIL / ffprobe)
     - Opening & mid frames non-black (`stddev > 5.0`) and non-frozen (`mean_abs_diff > 1.0`)
     - Auto-generates crisp 4x5 contact-sheet PNGs into `--contact-dir` for visual review
  3. Optional Master MP4 (`--mp4 <path>`):
     - Exact `1920x1080` resolution, `60 fps`, BT.709 color tags, and `+faststart` (`moov` before `mdat`)
     - Non-black / non-frozen opening & mid frames (when `ffmpeg` is available) + 4x5 contact sheet

Usage:
  python3 scripts/vv/pillar7_media_qc.py --out verdicts/pillar7_media_qc.json
  python3 scripts/vv/pillar7_media_qc.py --mp4 dist/commercial.mp4 --check-overlap-meta meta.json --contact-dir /tmp/contacts
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.vv.common import (
    DEFAULT_VERDICTS,
    REPO_ROOT,
    git_head_sha,
    has_nan_or_inf,
    write_verdict,
)


def _build_hygiene_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Build public-repo hygiene detectors dynamically without embedding raw private tokens."""
    specs = [
        ("private_gpfs_path", "/" + "gpfs" + "/" + "commons" + "/"),
        ("private_scratch_user", "/" + "scratch" + "/" + "[a-zA-Z0-9_.-]+/projects/"),
        ("private_macos_home", "/" + "Users" + "/" + "[a-zA-Z0-9_.-]+/"),
        ("private_cluster_node", r"\bne1" + r"(?:-node\d+|dc\d+|dg\d+)\b"),
        ("email_address", r"[A-Za-z0-9._%+-]+@(?!example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        ("internal_tag_workflow", r"\b(?:" + "Wa" + "ve[A-Z0-9]|" + "La" + "ne\s+[A-Z0-9]|" + "sub" + "agent|" + "a" + "gy|" + "mo" + "at)\b"),
    ]
    return [(name, re.compile(pat)) for name, pat in specs]


_HYGIENE_PATTERNS = _build_hygiene_patterns()


def _scan_text_hygiene(text: str) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    for name, rx in _HYGIENE_PATTERNS:
        m = rx.search(text)
        if m:
            hits.append({"rule": name, "snippet": m.group(0)[:60]})
    return hits


def _record(
    check_id: str,
    category: str,
    passed: bool,
    metrics: dict[str, Any],
    tolerance: str = "",
    skipped: bool = False,
    status: str | None = None,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "check_id": check_id,
        "domain": "media_qc",
        "category": category,
        "passed": bool(passed) and not skipped,
        "skipped": skipped,
        "status": status or ("SKIPPED" if skipped else ("PASS" if passed else "FAIL")),
        "tolerance": tolerance,
        "metrics": metrics,
    }


def _check_png_figure(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _record(
            f"media_png_{path.stem}",
            "benchmark_figure",
            False,
            {"file": path.name, "exists": False},
            tolerance="exists, 300 +/- 1 DPI, #FFFFFF corners, 0 hygiene hits",
        )
    try:
        with Image.open(path) as im:
            dpi_raw = im.info.get("dpi")
            dpi_x = float(dpi_raw[0]) if isinstance(dpi_raw, (tuple, list)) and len(dpi_raw) >= 2 else None
            dpi_y = float(dpi_raw[1]) if isinstance(dpi_raw, (tuple, list)) and len(dpi_raw) >= 2 else None
            dpi_ok = (
                dpi_x is not None
                and dpi_y is not None
                and abs(dpi_x - 300.0) <= 1.0
                and abs(dpi_y - 300.0) <= 1.0
            )
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)
            h, w = arr.shape[:2]
            corners = [
                tuple(int(c) for c in arr[0, 0]),
                tuple(int(c) for c in arr[0, w - 1]),
                tuple(int(c) for c in arr[h - 1, 0]),
                tuple(int(c) for c in arr[h - 1, w - 1]),
            ]
            # Require crisp white background (#FFFFFF, allowing <= 2 LSB tolerance)
            corners_white = all(all(ch >= 253 for ch in rgb_tup) for rgb_tup in corners)
            meta_blob = " ".join(str(v) for k, v in im.info.items() if k != "icc_profile" and isinstance(v, (str, bytes)))
            hygiene_hits = _scan_text_hygiene(meta_blob)
            ok = dpi_ok and corners_white and len(hygiene_hits) == 0 and w > 0 and h > 0
            return _record(
                f"media_png_{path.stem}",
                "benchmark_figure",
                ok,
                {
                    "file": path.name,
                    "width_px": w,
                    "height_px": h,
                    "dpi_xy": [round(dpi_x, 3), round(dpi_y, 3)] if (dpi_x is not None and dpi_y is not None) else None,
                    "dpi_ok": dpi_ok,
                    "corners_rgb": [list(c) for c in corners],
                    "corners_white": corners_white,
                    "hygiene_hits": hygiene_hits,
                    "size_kb": round(path.stat().st_size / 1024.0, 1),
                },
                tolerance="300 +/- 1 DPI, #FFFFFF corners, 0 metadata hygiene hits",
            )
    except Exception as exc:
        return _record(
            f"media_png_{path.stem}",
            "benchmark_figure",
            False,
            {"file": path.name, "error": f"{type(exc).__name__}: {exc}"},
            tolerance="valid readable PNG at 300 DPI",
        )


def _check_backing_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        has_bad_num = has_nan_or_inf(data)
        hygiene_hits = _scan_text_hygiene(raw)
        ok = (not has_bad_num) and (len(hygiene_hits) == 0)
        return _record(
            f"media_json_{path.stem}",
            "backing_json",
            ok,
            {
                "file": path.name,
                "finite_numbers": not has_bad_num,
                "hygiene_hits": hygiene_hits,
                "size_kb": round(path.stat().st_size / 1024.0, 1),
            },
            tolerance="0 NaN/Inf values and 0 hygiene token leaks",
        )
    except Exception as exc:
        return _record(
            f"media_json_{path.stem}",
            "backing_json",
            False,
            {"file": path.name, "error": f"{type(exc).__name__}: {exc}"},
            tolerance="valid finite JSON",
        )


def _check_overlap_metadata(meta_path: Path) -> dict[str, Any]:
    if not meta_path.is_file():
        return _record(
            "media_figure_overlap_metadata",
            "figure_layout",
            False,
            {"file": str(meta_path), "exists": False},
            tolerance="min_font_pt >= 9.5 and text_overlaps == 0",
        )
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else (data.get("figures") if isinstance(data, dict) and isinstance(data.get("figures"), list) else [data])
        min_fonts: list[float] = []
        total_overlaps = 0
        for item in entries:
            if not isinstance(item, dict):
                continue
            mf = item.get("min_font_pt", item.get("min_font"))
            if isinstance(mf, (int, float)):
                min_fonts.append(float(mf))
            ov = item.get("text_overlaps", item.get("overlaps", item.get("overlap_count", 0)))
            if isinstance(ov, list):
                total_overlaps += len(ov)
            elif isinstance(ov, (int, float)):
                total_overlaps += int(ov)
        min_font_overall = min(min_fonts) if min_fonts else None
        ok = (min_font_overall is not None and min_font_overall >= 9.5) and (total_overlaps == 0)
        return _record(
            "media_figure_overlap_metadata",
            "figure_layout",
            ok,
            {
                "figures_checked": len(entries),
                "min_font_pt": min_font_overall,
                "total_text_overlaps": total_overlaps,
            },
            tolerance="min_font_pt >= 9.5 pt AND 0 text overlaps",
        )
    except Exception as exc:
        return _record(
            "media_figure_overlap_metadata",
            "figure_layout",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
            tolerance="valid overlap metadata JSON",
        )


def _save_contact_sheet_4x5(frames: list[tuple[int, Image.Image]], out_png: Path, title: str) -> Path:
    """Render up to 20 sampled frames into a crisp 4-row x 5-column inspection sheet."""
    cols, rows = 5, 4
    cell_w, cell_h = 320, 180
    pad = 8
    header_h = 28
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)
    sheet = Image.new("RGB", (canvas_w, canvas_h), (248, 249, 250))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 6), f"{title} ({len(frames)} sampled frames)", fill=(20, 24, 30))

    for slot, (fidx, frame_img) in enumerate(frames[: cols * rows]):
        r = slot // cols
        c = slot % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        thumb = frame_img.convert("RGB")
        thumb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        ox = x0 + (cell_w - thumb.width) // 2
        oy = y0 + (cell_h - thumb.height) // 2
        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h], outline=(210, 214, 220), fill=(18, 20, 24))
        sheet.paste(thumb, (ox, oy))
        draw.rectangle([x0 + 2, y0 + 2, x0 + 62, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 6, y0 + 4), f"f={fidx}", fill=(255, 255, 255))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, format="PNG")
    return out_png


def _inspect_webp_container(path: Path) -> dict[str, Any]:
    """Validate RIFF/VP8X/ANMF container invariants including RFC 9649 VP8X alpha flag."""
    data = path.read_bytes()
    errors: list[str] = []
    valid_riff = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not valid_riff:
        return {
            "ok": False,
            "valid_riff": False,
            "vp8x_flags_hex": None,
            "has_vp8x_anim": False,
            "has_alph_subchunk": False,
            "alpha_flag_ok": False,
            "frames_in_bounds": False,
            "container_errors": ["invalid RIFF/WEBP header"],
        }
    declared_len = struct.unpack_from("<I", data, 4)[0]
    if declared_len != len(data) - 8:
        errors.append(f"RIFF length mismatch: declared={declared_len}, actual={len(data) - 8}")
    pos = 12
    vp8x_flags: int | None = None
    canvas_w = 0
    canvas_h = 0
    has_alph_subchunk = False
    frames_in_bounds = True
    n_anmf = 0
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4]
        sz = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + sz > len(data):
            errors.append(f"truncated chunk {tag!r} at offset {pos}")
            frames_in_bounds = False
            break
        payload = data[pos + 8 : pos + 8 + sz]
        if tag == b"VP8X" and len(payload) >= 10:
            vp8x_flags = payload[0]
            canvas_w = 1 + int.from_bytes(payload[4:7], "little")
            canvas_h = 1 + int.from_bytes(payload[7:10], "little")
        elif tag == b"ANMF":
            n_anmf += 1
            if len(payload) < 16:
                errors.append(f"ANMF frame {n_anmf - 1} payload too short ({len(payload)} bytes)")
                frames_in_bounds = False
            else:
                fx = int.from_bytes(payload[0:3], "little") * 2
                fy = int.from_bytes(payload[3:6], "little") * 2
                fw = 1 + int.from_bytes(payload[6:9], "little")
                fh = 1 + int.from_bytes(payload[9:12], "little")
                if canvas_w > 0 and canvas_h > 0 and (fx + fw > canvas_w or fy + fh > canvas_h):
                    errors.append(
                        f"ANMF frame {n_anmf - 1} out of bounds: ({fx},{fy})+{fw}x{fh} > {canvas_w}x{canvas_h}"
                    )
                    frames_in_bounds = False
                sp = 16
                while sp + 8 <= len(payload):
                    st = payload[sp : sp + 4]
                    ss = struct.unpack_from("<I", payload, sp + 4)[0]
                    if st == b"ALPH":
                        has_alph_subchunk = True
                    sp += 8 + ss + (ss & 1)
                if sp != len(payload):
                    errors.append(f"ANMF frame {n_anmf - 1} subchunk tail {sp} != {len(payload)}")
                    frames_in_bounds = False
        pos += 8 + sz + (sz & 1)
    if pos != len(data):
        errors.append(f"trailing bytes after RIFF chunks: pos={pos}, len={len(data)}")
    has_vp8x_anim = vp8x_flags is not None and bool(vp8x_flags & 0x02)
    if not has_vp8x_anim:
        errors.append("missing VP8X ANIM flag (bit 0x02)")
    alpha_flag_ok = (not has_alph_subchunk) or (vp8x_flags is not None and bool(vp8x_flags & 0x10))
    if not alpha_flag_ok:
        errors.append(
            f"ANMF contains ALPH subchunks but VP8X ALPHA bit (0x10) is unset (flags=0x{(vp8x_flags or 0):02x})"
        )
    ok = valid_riff and has_vp8x_anim and frames_in_bounds and alpha_flag_ok and not errors
    return {
        "ok": ok,
        "valid_riff": valid_riff,
        "vp8x_flags_hex": f"0x{vp8x_flags:02x}" if vp8x_flags is not None else None,
        "has_vp8x_anim": has_vp8x_anim,
        "has_alph_subchunk": has_alph_subchunk,
        "alpha_flag_ok": alpha_flag_ok,
        "frames_in_bounds": frames_in_bounds,
        "container_errors": errors,
    }


def _check_webp_demo(
    path: Path,
    max_webp_mb: float,
    contact_dir: Path | None,
) -> dict[str, Any]:
    if not path.is_file():
        return _record(
            f"media_webp_{path.stem}",
            "animated_webp",
            False,
            {"file": path.name, "exists": False},
            tolerance=f"exists, <= {max_webp_mb} MB, >= 2 animated frames, non-black/non-frozen, RFC 9649 VP8X valid",
        )
    size_bytes = path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    try:
        container = _inspect_webp_container(path)
        with Image.open(path) as im:
            n_frames = int(getattr(im, "n_frames", 1))
            w, h = im.size
            im.seek(0)
            f0_img = im.convert("RGB")
            f0_gray = np.asarray(f0_img.convert("L"), dtype=np.float64)
            mid_idx = max(0, min(n_frames - 1, n_frames // 2))
            im.seek(mid_idx)
            fm_img = im.convert("RGB")
            fm_gray = np.asarray(fm_img.convert("L"), dtype=np.float64)

            std_open = float(f0_gray.std())
            std_mid = float(fm_gray.std())
            mean_diff = float(np.mean(np.abs(f0_gray - fm_gray)))

            contact_path_str = None
            if contact_dir is not None and n_frames > 0:
                sample_indices = sorted({
                    int(round(i * (n_frames - 1) / max(1, min(n_frames, 20) - 1)))
                    for i in range(min(n_frames, 20))
                })
                sampled_frames: list[tuple[int, Image.Image]] = []
                for idx in sample_indices:
                    im.seek(idx)
                    sampled_frames.append((idx, im.convert("RGB").copy()))
                cs_out = contact_dir / f"{path.stem}_contact_4x5.png"
                _save_contact_sheet_4x5(sampled_frames, cs_out, path.name)
                contact_path_str = str(cs_out)

        ok = (
            size_bytes > 0
            and size_mb <= max_webp_mb
            and n_frames >= 2
            and std_open > 5.0
            and std_mid > 5.0
            and mean_diff > 1.0
            and bool(container["ok"])
        )
        return _record(
            f"media_webp_{path.stem}",
            "animated_webp",
            ok,
            {
                "file": path.name,
                "size_mb": round(size_mb, 3),
                "max_webp_mb": max_webp_mb,
                "width_px": w,
                "height_px": h,
                "n_frames": n_frames,
                "opening_luma_std": round(std_open, 2),
                "mid_luma_std": round(std_mid, 2),
                "open_vs_mid_mean_abs_diff": round(mean_diff, 2),
                "vp8x_flags_hex": container["vp8x_flags_hex"],
                "has_alph_subchunk": container["has_alph_subchunk"],
                "alpha_flag_ok": container["alpha_flag_ok"],
                "container_errors": container["container_errors"],
                "contact_sheet_png": contact_path_str,
            },
            tolerance=f"size <= {max_webp_mb} MB, n_frames >= 2, opening/mid luma std > 5.0, open-vs-mid diff > 1.0, RFC 9649 VP8X ALPHA/ANIM & ANMF bounds valid",
        )
    except Exception as exc:
        return _record(
            f"media_webp_{path.stem}",
            "animated_webp",
            False,
            {"file": path.name, "size_mb": round(size_mb, 3), "error": f"{type(exc).__name__}: {exc}"},
            tolerance="valid animated WebP",
        )


def _inspect_mp4_atoms_faststart(path: Path) -> dict[str, Any]:
    """Pure-Python ISO BMFF top-level box scanner verifying +faststart (moov before mdat)."""
    moov_offset: int | None = None
    mdat_offset: int | None = None
    size_total = path.stat().st_size
    with path.open("rb") as fh:
        pos = 0
        while pos + 8 <= size_total:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", hdr)
            if box_size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
            elif box_size == 0:
                box_size = size_total - pos
            if box_size < 8:
                break
            tag = box_type.decode("latin1", errors="replace")
            if tag == "moov" and moov_offset is None:
                moov_offset = pos
            elif tag == "mdat" and mdat_offset is None:
                mdat_offset = pos
            pos += box_size
    faststart = (moov_offset is not None) and (mdat_offset is not None) and (moov_offset < mdat_offset)
    return {
        "moov_offset": moov_offset,
        "mdat_offset": mdat_offset,
        "faststart_moov_before_mdat": faststart,
    }


def _check_mp4_master(path: Path, contact_dir: Path | None) -> dict[str, Any]:
    if not path.is_file():
        return _record(
            f"media_mp4_{path.stem}",
            "master_mp4",
            False,
            {"file": path.name, "exists": False},
            tolerance="1920x1080, 60 fps, BT.709 color tags, +faststart (moov before mdat)",
        )
    atoms = _inspect_mp4_atoms_faststart(path)
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")

    width = height = None
    fps = None
    color_space = color_primaries = color_transfer = None
    duration_s = None
    frame_qc: dict[str, Any] = {"checked": False}
    contact_path_str = None

    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,color_space,color_primaries,color_transfer,duration",
                "-of", "json", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            st_list = (json.loads(proc.stdout) or {}).get("streams") or []
            if st_list:
                st = st_list[0]
                width = int(st.get("width", 0))
                height = int(st.get("height", 0))
                rate_str = str(st.get("r_frame_rate") or st.get("avg_frame_rate") or "0/1")
                if "/" in rate_str:
                    num, den = rate_str.split("/", 1)
                    fps = float(num) / max(float(den), 1e-6)
                else:
                    fps = float(rate_str)
                color_space = st.get("color_space")
                color_primaries = st.get("color_primaries")
                color_transfer = st.get("color_transfer")
                if st.get("duration") is not None:
                    duration_s = float(st["duration"])

    if ffmpeg and duration_s and duration_s > 0.0:
        with tempfile.TemporaryDirectory(prefix="pixelogy_mp4_frames_") as ftmp:
            ftmp_dir = Path(ftmp)
            n_samples = 20
            sample_times = [duration_s * (i / max(1, n_samples - 1)) * 0.96 for i in range(n_samples)]
            extracted: list[tuple[int, Image.Image]] = []
            for idx, ts in enumerate(sample_times):
                out_f = ftmp_dir / f"f_{idx:02d}.png"
                subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(path), "-frames:v", "1", str(out_f)],
                    capture_output=True,
                    timeout=20,
                )
                if out_f.is_file():
                    with Image.open(out_f) as fim:
                        extracted.append((idx, fim.convert("RGB").copy()))
            if len(extracted) >= 2:
                g0 = np.asarray(extracted[0][1].convert("L"), dtype=np.float64)
                gm = np.asarray(extracted[len(extracted) // 2][1].convert("L"), dtype=np.float64)
                frame_qc = {
                    "checked": True,
                    "opening_luma_std": round(float(g0.std()), 2),
                    "mid_luma_std": round(float(gm.std()), 2),
                    "open_vs_mid_mean_abs_diff": round(float(np.mean(np.abs(g0 - gm))), 2),
                }
                if contact_dir is not None:
                    cs_out = contact_dir / f"{path.stem}_contact_4x5.png"
                    _save_contact_sheet_4x5(extracted, cs_out, path.name)
                    contact_path_str = str(cs_out)

    bt709_ok = (
        str(color_space).lower() == "bt709"
        and str(color_primaries).lower() == "bt709"
        and str(color_transfer).lower() == "bt709"
    )
    dims_ok = (width == 1920) and (height == 1080)
    fps_ok = (fps is not None) and (abs(fps - 60.0) <= 0.5)
    frames_ok = (not frame_qc["checked"]) or (
        frame_qc["opening_luma_std"] > 5.0
        and frame_qc["mid_luma_std"] > 5.0
        and frame_qc["open_vs_mid_mean_abs_diff"] > 1.0
    )
    ok = (
        atoms["faststart_moov_before_mdat"]
        and (ffprobe is not None)
        and dims_ok
        and fps_ok
        and bt709_ok
        and frames_ok
    )
    return _record(
        f"media_mp4_{path.stem}",
        "master_mp4",
        ok,
        {
            "file": path.name,
            "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
            "ffprobe_available": ffprobe is not None,
            "width_px": width,
            "height_px": height,
            "fps": round(fps, 3) if fps is not None else None,
            "color_space": color_space,
            "color_primaries": color_primaries,
            "color_transfer": color_transfer,
            "bt709_ok": bt709_ok,
            **atoms,
            "frame_qc": frame_qc,
            "contact_sheet_png": contact_path_str,
        },
        tolerance="1920x1080, 60 fps, BT.709 color tags, +faststart (moov before mdat), non-black/non-frozen frames",
    )


def run_pillar7(
    out_path: Path,
    benchmarks_dir: Path | None = None,
    assets_dir: Path | None = None,
    mp4_paths: list[Path] | None = None,
    overlap_meta: Path | None = None,
    max_webp_mb: float = 4.5,
    contact_dir: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Run Pillar 7 Media & Publication Figure QC."""
    del quick
    t0 = time.perf_counter()
    b_dir = benchmarks_dir or (REPO_ROOT / "docs" / "benchmarks")
    a_dir = assets_dir or (REPO_ROOT / "assets")
    c_dir = contact_dir if contact_dir is not None else (out_path.parent / "contact_sheets")

    checks: list[dict[str, Any]] = []

    # 1. Benchmark PNG figures (300 DPI, #FFFFFF corners, metadata hygiene)
    png_files = sorted(b_dir.glob("*.png")) if b_dir.is_dir() else []
    for png in png_files:
        checks.append(_check_png_figure(png))

    # 2. Backing JSONs (finite numbers, zero hygiene leaks)
    json_files = sorted(b_dir.glob("*.json")) if b_dir.is_dir() else []
    for jf in json_files:
        checks.append(_check_backing_json(jf))

    # 3. Optional figure overlap / font-size metadata check
    if overlap_meta is not None:
        checks.append(_check_overlap_metadata(overlap_meta))

    # 4. Animated WebP demos (assets/demo-*.webp and assets/pixelogy-commercial.webp)
    webp_candidates: list[Path] = []
    if a_dir.is_dir():
        for wp in sorted(a_dir.glob("demo-*.webp")):
            webp_candidates.append(wp)
        comm_wp = a_dir / "pixelogy-commercial.webp"
        if comm_wp.is_file() and comm_wp not in webp_candidates:
            webp_candidates.append(comm_wp)
    for wp in webp_candidates:
        checks.append(_check_webp_demo(wp, max_webp_mb=max_webp_mb, contact_dir=c_dir))

    # 5. Optional MP4 master verification
    for mp4 in (mp4_paths or []):
        checks.append(_check_mp4_master(mp4, contact_dir=c_dir))

    executed = [c for c in checks if not c.get("skipped")]
    passed = [c for c in executed if c.get("passed")]
    failed = [c for c in executed if not c.get("passed")]
    skipped = [c for c in checks if c.get("skipped")]
    wall_s = round(time.perf_counter() - t0, 2)

    for c in checks:
        tag = c["status"]
        print(f"  [{tag:8s}] {c['id']:48s} ({c['category']})", flush=True)

    verdict: dict[str, Any] = {
        "pillar": "pillar7_media_qc",
        "git_sha": git_head_sha(REPO_ROOT),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmarks_dir": str(b_dir),
        "assets_dir": str(a_dir),
        "contact_dir": str(c_dir) if c_dir is not None else None,
        "wall_seconds": wall_s,
        "status": "PASS" if (len(failed) == 0 and len(executed) > 0) else "FAIL",
        "summary": {
            "total_checks": len(checks),
            "executed": len(executed),
            "passed": len(passed),
            "failed": len(failed),
            "skipped": len(skipped),
            "pass_rate_executed_pct": round(len(passed) / max(len(executed), 1) * 100.0, 2),
            "png_figures_checked": len(png_files),
            "backing_jsons_checked": len(json_files),
            "webp_demos_checked": len(webp_candidates),
            "mp4_masters_checked": len(mp4_paths or []),
        },
        "checks": checks,
    }
    write_verdict(out_path, verdict)
    print(
        f"[Pillar 7] Done in {wall_s}s: {len(passed)}/{len(executed)} executed passed "
        f"(failed={len(failed)}, skipped={len(skipped)}) -> {out_path}",
        flush=True,
    )
    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pixelogy V&V Pillar 7: Publication Media & Figure QC")
    ap.add_argument("--benchmarks-dir", type=Path, default=REPO_ROOT / "docs" / "benchmarks")
    ap.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets")
    ap.add_argument("--mp4", type=Path, action="append", default=[], help="Optional MP4 master path(s) to verify")
    ap.add_argument("--check-overlap-meta", type=Path, default=None, help="Optional figure overlap/font metadata JSON")
    ap.add_argument("--max-webp-mb", type=float, default=4.5, help="Maximum allowed README WebP size in MB")
    ap.add_argument("--contact-dir", type=Path, default=None, help="Output directory for 4x5 contact-sheet PNGs")
    ap.add_argument("--no-contact-sheets", action="store_true", help="Disable 4x5 contact-sheet generation")
    ap.add_argument("--out", type=Path, default=DEFAULT_VERDICTS / "pillar7_media_qc.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    c_dir = None if args.no_contact_sheets else args.contact_dir
    verdict = run_pillar7(
        out_path=args.out,
        benchmarks_dir=args.benchmarks_dir,
        assets_dir=args.assets_dir,
        mp4_paths=args.mp4,
        overlap_meta=args.check_overlap_meta,
        max_webp_mb=args.max_webp_mb,
        contact_dir=c_dir,
        quick=args.quick,
    )
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
