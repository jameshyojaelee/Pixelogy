"""Shared utilities for the Pixelogy Comprehensive V&V Suite.

Provides strict license-validated dataset manifest loading, safe downloads,
Zenodo REST API retrieval, CLI execution with panic/NaN guards, exact
Hungarian instance segmentation metrics (AP@0.5, F1@0.75, PQ, AJI, Dice),
statistical agreement helpers, and calibrated TIFF writers.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy import stats as scipy_stats
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE = Path(
    os.environ.get("PIXELOLOGY_VV_CACHE", str(Path(tempfile.gettempdir()) / "pixelogy-vv-cache"))
)
DEFAULT_VERDICTS = Path(
    os.environ.get(
        "PIXELOLOGY_VV_VERDICTS", str(Path(tempfile.gettempdir()) / "pixelogy-vv-verdicts")
    )
)
EXPECTED_RUO_NOTICE = "Research Use Only \u2014 Not for Clinical Diagnosis (RUO)"

PERMISSIVE_LICENSES: set[str] = {
    "CC0-1.0",
    "Public-Domain",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "MIT",
    "BSD-3-Clause",
    "Apache-2.0",
}

_DISALLOWED_TERMS: tuple[str, ...] = (
    "cc-by-nc",
    "livecell",
    "tissuenet",
    "pannuke",
    "monuseg",
)

_ZENODO_PERMISSIVE_LICENSE_IDS: set[str] = {
    "cc0",
    "cc0-1.0",
    "cc-zero",
    "public-domain",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "apache-2.0",
}


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load and strictly validate datasets_manifest.json against PERMISSIVE_LICENSES."""
    path = manifest_path or (Path(__file__).resolve().parent / "datasets_manifest.json")
    raw = path.read_text(encoding="utf-8")
    raw_lower = raw.lower()
    for banned in _DISALLOWED_TERMS:
        if banned in raw_lower:
            raise ValueError(
                f"Manifest {path} contains disallowed dataset or license term '{banned}'"
            )

    data = json.loads(raw)
    datasets = data.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"Manifest {path} must contain a non-empty 'datasets' list")

    seen_ids: set[str] = set()
    for idx, entry in enumerate(datasets):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry[{idx}] must be a JSON object")
        ds_id = entry.get("id")
        lic = entry.get("license")
        if not isinstance(ds_id, str) or not ds_id:
            raise ValueError(f"Manifest entry[{idx}] missing valid 'id'")
        if ds_id in seen_ids:
            raise ValueError(f"Duplicate dataset id '{ds_id}' in {path}")
        seen_ids.add(ds_id)
        if lic not in PERMISSIVE_LICENSES:
            raise ValueError(
                f"Dataset '{ds_id}' has non-permissive license '{lic}'. "
                f"Allowed: {sorted(PERMISSIVE_LICENSES)}"
            )
    return data


def resolve_cli(explicit: str | None = None) -> Path:
    """Resolve the release pixelogy-hpc executable path."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            REPO_ROOT / "target" / "release" / "pixelogy-hpc",
            Path.home() / ".cargo" / "bin" / "pixelogy-hpc",
        ]
    )
    which = shutil.which("pixelogy-hpc")
    if which:
        candidates.append(Path(which))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise FileNotFoundError(
        "pixelogy-hpc binary not found. Build with `cargo build --release -p pixelogy-cli`."
    )


def cli_version(cli: Path) -> str:
    """Return the stdout version string from `pixelogy-hpc --version`."""
    proc = subprocess.run(
        [str(cli), "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.stdout.strip() or proc.stderr.strip()


def git_head_sha(repo_root: Path | None = None) -> str | None:
    """Return the current git HEAD commit SHA (40-hex) or None if unavailable."""
    root = repo_root or REPO_ROOT
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except Exception:
        pass
    return None


def cohen_kappa_quadratic(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int = 4,
) -> float | None:
    """Compute exact Quadratic Weighted Cohen's Kappa (QWK) for ordinal classes 0..num_classes-1."""
    if len(y_true) != len(y_pred) or len(y_true) < 2 or num_classes < 2:
        return None
    n = len(y_true)
    conf = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf[t, p] += 1.0
    total = float(conf.sum())
    if total <= 0.0:
        return None
    idx = np.arange(num_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)
    hist_true = conf.sum(axis=1)
    hist_pred = conf.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / total
    obs_disagreement = float(np.sum(weights * conf))
    exp_disagreement = float(np.sum(weights * expected))
    if exp_disagreement <= 1e-12:
        return 1.0 if obs_disagreement <= 1e-12 else 0.0
    return float(1.0 - (obs_disagreement / exp_disagreement))


_PHYSICAL_EXACT_KEYS: set[str] = {
    "um_per_px",
    "pixel_size_um",
    "voxel_size_um",
    "voxel_size_mm",
    "nm_per_px",
    "pixel_size_nm",
    "pixel_size_mm",
    "px_per_cm",
    "physical_size_x",
    "physical_size_y",
    "physical_size_z",
    "spacing_um",
}

_PHYSICAL_SUFFIXES: tuple[str, ...] = (
    "_um",
    "_um2",
    "_um3",
    "_mm",
    "_mm2",
    "_mm3",
    "_nm",
    "_nm2",
    "_cm",
    "_cm2",
    "_per_mm2",
    "_per_um2",
    "_um_s",
    "_cm_s",
)


def find_non_null_physical_fields(obj: Any, prefix: str = "") -> list[str]:
    """Recursively locate any non-null physical-unit metric fields in an uncalibrated output dict."""
    leaks: list[str] = []
    if isinstance(obj, dict):
        # Skip refused physical_metrics sentinel envelopes where physical values are explicitly null
        if prefix.endswith("physical_metrics") and obj.get("status") == "refused":
            for k, v in obj.items():
                if k in ("status", "reason"):
                    continue
                if v is not None:
                    leaks.append(f"{prefix}.{k}")
            return leaks
        for k, v in obj.items():
            key_str = str(k)
            full_path = f"{prefix}.{key_str}" if prefix else key_str
            low = key_str.lower()
            is_phys_key = (
                low in _PHYSICAL_EXACT_KEYS
                or any(low.endswith(sfx) for sfx in _PHYSICAL_SUFFIXES)
            )
            if is_phys_key:
                if v is not None:
                    if isinstance(v, (list, tuple)):
                        if any(item is not None for item in v):
                            leaks.append(full_path)
                    elif isinstance(v, dict):
                        if any(val is not None for val in v.values()):
                            leaks.append(full_path)
                    else:
                        leaks.append(full_path)
            elif isinstance(v, (dict, list)):
                leaks.extend(find_non_null_physical_fields(v, full_path))
    elif isinstance(obj, list):
        # Sample up to first 25 elements for large cell/object arrays to stay fast
        for idx, item in enumerate(obj[:25]):
            if isinstance(item, (dict, list)):
                leaks.extend(find_non_null_physical_fields(item, f"{prefix}[{idx}]"))
    return leaks


def has_nan_or_inf(obj: Any) -> bool:
    """Recursively check if a JSON-decoded Python object contains NaN or Inf."""
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, (np.floating,)):
        return bool(np.isnan(obj) or np.isinf(obj))
    if isinstance(obj, dict):
        return any(has_nan_or_inf(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(has_nan_or_inf(v) for v in obj)
    return False


def check_ruo_notice(payload: Any) -> bool:
    """Verify the permanent RUO notice on top-level, result, and nested clinical reports."""
    if not isinstance(payload, dict):
        return False
    top = payload.get("ruo_notice")
    res = payload.get("result")
    if top != EXPECTED_RUO_NOTICE:
        return False
    if not isinstance(res, dict):
        return False
    if "ruo_notice" in res:
        res_ruo = res.get("ruo_notice")
        if res_ruo != EXPECTED_RUO_NOTICE:
            # spatial.rs TumorMarginBandsReport uses a slightly shorter phrasing inside result.ruo_notice
            # while the CLI top-level envelope carries EXPECTED_RUO_NOTICE verbatim.
            if not (
                payload.get("assay") == "tumor-margin-bands"
                and isinstance(res_ruo, str)
                and "research use only" in res_ruo.lower()
                and "not for clinical diagnosis" in res_ruo.lower()
            ):
                return False
    elif payload.get("assay") != "similar-tissue":
        return False

    for subkey in ("her2", "allred", "pdl1", "dual_probe"):
        sub = res.get(subkey)
        if isinstance(sub, dict) and sub.get("ruo_notice") != EXPECTED_RUO_NOTICE:
            return False
    return True


def run_cli(
    cli: Path,
    args: list[str],
    timeout_s: int = 180,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute pixelogy-hpc and capture exit code, latency, JSON output, panic, and NaN/Inf flags."""
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(cli)] + args,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=run_env,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stdout = proc.stdout
        stderr = proc.stderr
        parsed: Any = None
        if stdout.strip():
            try:
                parsed = json.loads(stdout)
            except Exception:
                parsed = None
        panic = (proc.returncode < 0) or ("panicked at" in stderr.lower()) or ("rust_backtrace" in stderr.lower()) or ("panic" in stderr.lower())
        return {
            "exit": proc.returncode,
            "ms": ms,
            "json": parsed,
            "stdout": stdout,
            "stderr": stderr.strip(),
            "panic": panic,
            "nan_or_inf": has_nan_or_inf(parsed) if parsed is not None else False,
        }
    except subprocess.TimeoutExpired as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_str = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_str = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "exit": -1,
            "ms": ms,
            "json": None,
            "stdout": out_str,
            "stderr": f"TIMEOUT after {timeout_s}s; {err_str}".strip(),
            "panic": False,
            "nan_or_inf": False,
        }


def curl_download(url: str, dest: Path, timeout_s: int = 180, connect_timeout_s: int = 45) -> bool:
    """Download a URL to dest with caching and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_name(dest.name + ".part")
    cmd = [
        "curl",
        "-fsSL",
        "-A",
        "Pixelogy-VV/1.0",
        "--retry",
        "3",
        "--retry-delay",
        "3",
        "--connect-timeout",
        str(connect_timeout_s),
        "--max-time",
        str(timeout_s),
        "-o",
        str(tmp),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(dest)
        return True
    if tmp.exists():
        tmp.unlink()
    return False


def _is_within_directory(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def extract_zip_safe(
    zip_path: Path,
    out_dir: Path,
    max_files: int | None = None,
) -> bool:
    """Safely extract a zip archive with path-traversal and symlink guards."""
    marker = out_dir / ".extracted"
    if marker.exists():
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = out_dir.resolve()
    extracted = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                name = member.filename
                if not name or name.startswith("/") or name.startswith("\\"):
                    continue
                parts = Path(name).parts
                if ".." in parts or "__MACOSX" in parts:
                    continue
                if Path(name).name.startswith("._"):
                    continue
                # Skip symlinks inside zip archives (Unix mode 0o120000)
                mode = (member.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    continue
                target = (out_dir / name).resolve()
                if not _is_within_directory(base_resolved, target):
                    continue
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if max_files is not None and extracted >= max_files:
                    break
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted += 1
        marker.write_text("ok\n", encoding="utf-8")
        return True
    except Exception:
        return False


def _extract_tar_safe(
    tar_path: Path,
    out_dir: Path,
    max_files: int | None = None,
) -> bool:
    """Safely extract a tar/tar.gz archive with path-traversal and symlink guards."""
    marker = out_dir / ".extracted"
    if marker.exists():
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = out_dir.resolve()
    extracted = 0
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                name = member.name
                if not name or name.startswith("/") or name.startswith("\\"):
                    continue
                parts = Path(name).parts
                if ".." in parts or "__MACOSX" in parts:
                    continue
                if Path(name).name.startswith("._"):
                    continue
                if member.issym() or member.islnk():
                    continue
                target = (out_dir / name).resolve()
                if not _is_within_directory(base_resolved, target):
                    continue
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    continue
                if max_files is not None and extracted >= max_files:
                    break
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted += 1
        marker.write_text("ok\n", encoding="utf-8")
        return True
    except Exception:
        return False


def _zenodo_license_is_permissive(record_meta: dict[str, Any]) -> tuple[bool, str]:
    """Re-verify open permissive license from live Zenodo record metadata."""
    meta = record_meta.get("metadata", {})
    access = str(meta.get("access_right", "open")).strip().lower()
    if access not in ("open", ""):
        return False, f"access_right={access}"
    lic_obj = meta.get("license")
    lic_id = ""
    if isinstance(lic_obj, dict):
        lic_id = str(lic_obj.get("id", "")).strip().lower()
    elif isinstance(lic_obj, str):
        lic_id = lic_obj.strip().lower()
    if not lic_id:
        return False, "missing_license"
    if "nc" in lic_id.split("-") or "nd" in lic_id.split("-") or "gpl" in lic_id:
        return False, lic_id
    if lic_id in _ZENODO_PERMISSIVE_LICENSE_IDS:
        return True, lic_id
    return False, lic_id


def download_zenodo_record(
    record_id: int,
    out_dir: Path,
    filename_patterns: list[str] | None = None,
    max_files: int = 5,
    max_file_mb: float = 250.0,
    timeout_s: int = 180,
) -> list[Path]:
    """Query Zenodo REST API, live-verify permissive license, and download matching files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"zenodo_{record_id}_meta.json"
    record_meta: dict[str, Any] | None = None
    if meta_path.exists() and meta_path.stat().st_size > 0:
        try:
            record_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            record_meta = None

    if record_meta is None:
        api_url = f"https://zenodo.org/api/records/{record_id}"
        req = urllib.request.Request(
            api_url,
            headers={"Accept": "application/json", "User-Agent": "Pixelogy-VV/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=min(timeout_s, 45)) as resp:
                body = resp.read().decode("utf-8")
            record_meta = json.loads(body)
            meta_path.write_text(json.dumps(record_meta, indent=2) + "\n", encoding="utf-8")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return []

    ok_lic, lic_desc = _zenodo_license_is_permissive(record_meta)
    if not ok_lic:
        raise ValueError(
            f"Zenodo record {record_id} failed live permissive license check: {lic_desc}"
        )

    files_list = record_meta.get("files") or []
    max_bytes = int(max_file_mb * 1024 * 1024)

    def _matches(fname: str) -> bool:
        if not filename_patterns:
            return True
        low = fname.lower()
        for pat in filename_patterns:
            pat_low = pat.lower()
            if fnmatch.fnmatch(low, pat_low) or pat_low in low:
                return True
            if pat_low == "*.jpg" and low.endswith(".jpeg"):
                return True
            if pat_low == "*.zip" and (low.endswith(".tar.gz") or low.endswith(".tgz")):
                return True
        return False

    candidates: list[tuple[int, str, str]] = []
    for fobj in files_list:
        if not isinstance(fobj, dict):
            continue
        key = str(fobj.get("key") or fobj.get("filename") or "")
        size = int(fobj.get("size") or 0)
        links = fobj.get("links") or {}
        dl_url = str(links.get("self") or links.get("download") or "")
        if not key or not dl_url:
            continue
        if size > max_bytes and max_bytes > 0:
            continue
        if _matches(key):
            candidates.append((size, key, dl_url))

    # Prefer smallest matching files first to stay fast and representative
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected = candidates[: max(0, max_files)]

    result_paths: list[Path] = []
    for _size, key, dl_url in selected:
        safe_name = Path(key).name
        dest = out_dir / safe_name
        if not curl_download(dl_url, dest, timeout_s=timeout_s):
            continue
        lower = safe_name.lower()
        if lower.endswith(".zip"):
            ex_dir = out_dir / dest.stem
            if extract_zip_safe(dest, ex_dir):
                for p in sorted(ex_dir.rglob("*")):
                    if p.is_file() and not p.name.startswith("."):
                        result_paths.append(p)
            else:
                result_paths.append(dest)
        elif lower.endswith(".tar.gz") or lower.endswith(".tgz") or lower.endswith(".tar"):
            stem = safe_name[:-7] if lower.endswith(".tar.gz") else dest.stem
            ex_dir = out_dir / stem
            if _extract_tar_safe(dest, ex_dir):
                for p in sorted(ex_dir.rglob("*")):
                    if p.is_file() and not p.name.startswith("."):
                        result_paths.append(p)
            else:
                result_paths.append(dest)
        else:
            result_paths.append(dest)

    return result_paths


def compute_instance_metrics(
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
) -> dict[str, float]:
    """Compute exact Hungarian-matched instance segmentation metrics (AP@0.5, F1@0.75, PQ, AJI, Dice)."""
    gt = np.asarray(gt_labels, dtype=np.int64)
    pr = np.asarray(pred_labels, dtype=np.int64)
    if gt.shape != pr.shape:
        raise ValueError(f"Label shape mismatch: gt={gt.shape} vs pred={pr.shape}")

    gt_fg = gt > 0
    pr_fg = pr > 0
    inter_bin = int(np.count_nonzero(gt_fg & pr_fg))
    denom_bin = int(np.count_nonzero(gt_fg)) + int(np.count_nonzero(pr_fg))
    binary_dice = (2.0 * inter_bin / denom_bin) if denom_bin > 0 else 1.0

    gt_ids, gt_inv, gt_areas = np.unique(gt, return_inverse=True, return_counts=True)
    pr_ids, pr_inv, pr_areas = np.unique(pr, return_inverse=True, return_counts=True)

    # Filter out background ID 0
    gt_nonzero = gt_ids > 0
    pr_nonzero = pr_ids > 0
    gt_valid_ids = gt_ids[gt_nonzero]
    pr_valid_ids = pr_ids[pr_nonzero]
    n_gt = int(len(gt_valid_ids))
    n_pr = int(len(pr_valid_ids))

    if n_gt == 0 and n_pr == 0:
        return {
            "tp_50": 0.0,
            "fp_50": 0.0,
            "fn_50": 0.0,
            "precision_50": 1.0,
            "recall_50": 1.0,
            "f1_50": 1.0,
            "ap_50": 1.0,
            "f1_75": 1.0,
            "pq": 1.0,
            "sq": 1.0,
            "rq": 1.0,
            "aji": 1.0,
            "binary_dice": round(binary_dice, 6),
            "gt_count": 0.0,
            "pred_count": 0.0,
        }
    if n_gt == 0 or n_pr == 0:
        return {
            "tp_50": 0.0,
            "fp_50": float(n_pr),
            "fn_50": float(n_gt),
            "precision_50": 0.0,
            "recall_50": 0.0,
            "f1_50": 0.0,
            "ap_50": 0.0,
            "f1_75": 0.0,
            "pq": 0.0,
            "sq": 0.0,
            "rq": 0.0,
            "aji": 0.0,
            "binary_dice": round(binary_dice, 6),
            "gt_count": float(n_gt),
            "pred_count": float(n_pr),
        }

    # Build fast intersection matrix of shape (len(gt_ids), len(pr_ids)) via bincount
    n_pr_all = len(pr_ids)
    pair_idx = gt_inv.ravel() * n_pr_all + pr_inv.ravel()
    counts = np.bincount(pair_idx, minlength=len(gt_ids) * n_pr_all).reshape(len(gt_ids), n_pr_all)

    gt_sel = np.nonzero(gt_nonzero)[0]
    pr_sel = np.nonzero(pr_nonzero)[0]
    inter = counts[np.ix_(gt_sel, pr_sel)].astype(np.float64)
    a_gt = gt_areas[gt_sel].astype(np.float64)[:, None]
    a_pr = pr_areas[pr_sel].astype(np.float64)[None, :]
    union = a_gt + a_pr - inter
    iou = np.where(union > 0.0, inter / union, 0.0)

    # Optimal one-to-one matching via Hungarian algorithm maximizing IoU
    row_ind, col_ind = linear_sum_assignment(-iou)
    matched_ious = iou[row_ind, col_ind]

    tp_50_mask = matched_ious >= 0.5
    tp_50 = int(np.count_nonzero(tp_50_mask))
    fp_50 = n_pr - tp_50
    fn_50 = n_gt - tp_50
    precision_50 = tp_50 / (tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0.0
    recall_50 = tp_50 / (tp_50 + fn_50) if (tp_50 + fn_50) > 0 else 0.0
    f1_50 = (2.0 * tp_50) / (2.0 * tp_50 + fp_50 + fn_50) if (2 * tp_50 + fp_50 + fn_50) > 0 else 0.0
    ap_50 = tp_50 / (tp_50 + fp_50 + fn_50) if (tp_50 + fp_50 + fn_50) > 0 else 0.0

    tp_75 = int(np.count_nonzero(matched_ious >= 0.75))
    fp_75 = n_pr - tp_75
    fn_75 = n_gt - tp_75
    f1_75 = (2.0 * tp_75) / (2.0 * tp_75 + fp_75 + fn_75) if (2 * tp_75 + fp_75 + fn_75) > 0 else 0.0

    sq = float(matched_ious[tp_50_mask].mean()) if tp_50 > 0 else 0.0
    rq = f1_50
    pq = sq * rq

    # Aggregated Jaccard Index (Kumar et al., IEEE TMI 2017)
    overall_inter = 0.0
    overall_union = 0.0
    used_pr: set[int] = set()
    for gi in range(n_gt):
        row = iou[gi]
        best_pi = int(np.argmax(row))
        if row[best_pi] > 0.0:
            overall_inter += float(inter[gi, best_pi])
            overall_union += float(union[gi, best_pi])
            used_pr.add(best_pi)
        else:
            overall_union += float(a_gt[gi, 0])
    for pi in range(n_pr):
        if pi not in used_pr:
            overall_union += float(a_pr[0, pi])
    aji = (overall_inter / overall_union) if overall_union > 0.0 else 0.0

    return {
        "tp_50": float(tp_50),
        "fp_50": float(fp_50),
        "fn_50": float(fn_50),
        "precision_50": round(precision_50, 6),
        "recall_50": round(recall_50, 6),
        "f1_50": round(f1_50, 6),
        "ap_50": round(ap_50, 6),
        "f1_75": round(f1_75, 6),
        "pq": round(pq, 6),
        "sq": round(sq, 6),
        "rq": round(rq, 6),
        "aji": round(aji, 6),
        "binary_dice": round(binary_dice, 6),
        "gt_count": float(n_gt),
        "pred_count": float(n_pr),
    }


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    """Compute Pearson correlation coefficient r, returning None if undefined."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    r, _ = scipy_stats.pearsonr(x, y)
    return float(r) if math.isfinite(float(r)) else None


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation coefficient rho, returning None if undefined."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    rho, _ = scipy_stats.spearmanr(x, y)
    return float(rho) if math.isfinite(float(rho)) else None


def bland_altman(ref: list[float], pred: list[float]) -> dict[str, float | None]:
    """Compute Bland-Altman agreement statistics (pred - ref) plus MAE, RMSE, and max_abs_diff."""
    empty: dict[str, float | None] = {
        "bias": None,
        "sd": None,
        "loa_low": None,
        "loa_high": None,
        "mae": None,
        "rmse": None,
        "max_abs_diff": None,
    }
    if len(ref) != len(pred) or not ref:
        return empty
    r_arr = np.asarray(ref, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(r_arr) & np.isfinite(p_arr)
    r_arr = r_arr[mask]
    p_arr = p_arr[mask]
    if len(r_arr) == 0:
        return empty
    diff = p_arr - r_arr
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    loa_low = bias - 1.96 * sd
    loa_high = bias + 1.96 * sd
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "bias": round(bias, 6),
        "sd": round(sd, 6),
        "loa_low": round(loa_low, 6),
        "loa_high": round(loa_high, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "max_abs_diff": round(max_abs, 6),
    }


def percentile(vals: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile p in [0, 100]."""
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return None
    s = sorted(clean)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def make_check(
    check_id: str,
    domain: str,
    assay: str,
    tier: str,
    passed: bool,
    metrics: dict[str, Any],
    tolerance: str,
    latency_ms: float | None = None,
    dataset: str | None = None,
    note: str | None = None,
    skipped: bool = False,
    status: str | None = None,
) -> dict[str, Any]:
    """Construct a standardized V&V check record (skipped checks are NEVER passed=True)."""
    eff_passed = bool(passed) and not bool(skipped)
    eff_status = status or ("SKIPPED" if skipped else ("PASS" if eff_passed else "FAIL"))
    rec: dict[str, Any] = {
        "check_id": check_id,
        "domain": domain,
        "assay": assay,
        "tier": tier,
        "passed": eff_passed,
        "skipped": bool(skipped),
        "status": eff_status,
        "metrics": metrics,
        "tolerance": tolerance,
        "latency_ms": round(float(latency_ms), 2) if latency_ms is not None else None,
        "dataset": dataset,
    }
    if note is not None:
        rec["note"] = note
    return rec


def write_verdict(path: Path, payload: dict[str, Any]) -> None:
    """Write a formatted JSON verdict file atomically, adding generated_at_utc and git_sha if absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(payload)
    out.setdefault("generated_at_utc", datetime.now(timezone.utc).isoformat())
    if "git_sha" not in out:
        sha = git_head_sha()
        if sha is not None:
            out["git_sha"] = sha
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_calibrated_tiff(
    path: Path,
    arr: np.ndarray,
    um_per_px: float | None = None,
    dz_um: float | None = None,
    axes: str | None = None,
    dt_s: float | None = None,
) -> Path:
    """Write a TIFF with ImageJ or standard TIFF physical calibration metadata readable by Pixelogy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_rgb = arr.ndim == 3 and arr.shape[-1] in (3, 4) and axes is None

    if is_rgb:
        kwargs: dict[str, Any] = {"photometric": "rgb"}
        if um_per_px is not None and um_per_px > 0.0:
            px_per_cm = 10_000.0 / float(um_per_px)
            kwargs["resolution"] = (px_per_cm, px_per_cm)
            kwargs["resolutionunit"] = "CENTIMETER"
        tifffile.imwrite(str(path), arr, **kwargs)
        return path

    if arr.ndim == 2 and dz_um is None and dt_s is None and axes is None:
        kwargs = {"photometric": "minisblack"}
        if um_per_px is not None and um_per_px > 0.0:
            px_per_cm = 10_000.0 / float(um_per_px)
            kwargs["resolution"] = (px_per_cm, px_per_cm)
            kwargs["resolutionunit"] = "CENTIMETER"
        tifffile.imwrite(str(path), arr, **kwargs)
        return path

    # Multi-dimensional stack (ZYX, TYX, CYX, etc.) -> ImageJ hyperstack tags
    resolved_axes = axes or ("ZYX" if arr.ndim == 3 else "YX")
    meta: dict[str, Any] = {"axes": resolved_axes}
    kwargs = {"imagej": True}
    if um_per_px is not None and um_per_px > 0.0:
        px_per_um = 1.0 / float(um_per_px)
        kwargs["resolution"] = (px_per_um, px_per_um)
        meta["unit"] = "um"
    if dz_um is not None and dz_um > 0.0:
        meta["spacing"] = float(dz_um)
    if dt_s is not None and dt_s > 0.0:
        meta["finterval"] = float(dt_s)
    kwargs["metadata"] = meta
    tifffile.imwrite(str(path), arr, **kwargs)
    return path


def save_tiff_u8(
    path: Path,
    arr: np.ndarray,
    um_per_px: float | None = None,
    *,
    axes: str | None = None,
    dt_s: float | None = None,
) -> Path:
    """Save an 8-bit unsigned integer TIFF with optional physical pixel calibration (um/px)."""
    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8) if np.issubdtype(arr.dtype, np.floating) else np.asarray(arr, dtype=np.uint8)
    return _write_calibrated_tiff(path, u8, um_per_px=um_per_px, axes=axes, dt_s=dt_s)


def save_tiff_u16(
    path: Path,
    arr: np.ndarray,
    um_per_px: float | None = None,
    *,
    dz_um: float | None = None,
    axes: str | None = None,
    dt_s: float | None = None,
) -> Path:
    """Save a 16-bit unsigned integer TIFF with optional physical pixel calibration (um/px)."""
    u16 = np.clip(np.rint(arr), 0, 65535).astype(np.uint16) if np.issubdtype(arr.dtype, np.floating) else np.asarray(arr, dtype=np.uint16)
    return _write_calibrated_tiff(path, u16, um_per_px=um_per_px, dz_um=dz_um, axes=axes, dt_s=dt_s)


def save_tiff_f32(
    path: Path,
    arr: np.ndarray,
    um_per_px: float | None = None,
    dz_um: float | None = None,
    *,
    axes: str | None = None,
    dt_s: float | None = None,
) -> Path:
    """Save a 32-bit float TIFF with optional lateral (um/px) and axial (dz_um) calibration."""
    f32 = np.asarray(arr, dtype=np.float32)
    return _write_calibrated_tiff(path, f32, um_per_px=um_per_px, dz_um=dz_um, axes=axes, dt_s=dt_s)
