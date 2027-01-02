"""Local manuscript duplication & Western blot splice-seam forensics scanner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import _pixelogy_native
from .io import PathLike

_SCANNABLE_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".btf",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".gel",
    ".czi",
    ".lsm",
    ".nd2",
    ".lif",
    ".oir",
    ".vsi",
    ".oib",
    ".qptiff",
    ".svs",
    ".ndpi",
    ".scn",
}


class ManuscriptScanReport(dict):
    """Structured JSON-serializable report returned by `pixelogy.scan_manuscript()`."""

    @property
    def scanner_version(self) -> str:
        return str(self.get("scanner_version", ""))

    @property
    def summary(self) -> Dict[str, Any]:
        return dict(self.get("summary", {}))

    @property
    def matches(self) -> List[Dict[str, Any]]:
        return list(self.get("matches", []))

    @property
    def splice_seams(self) -> List[Dict[str, Any]]:
        return list(self.get("splice_seams", []))

    @property
    def provenance_sha256(self) -> str:
        return str(self.get("provenance_sha256", ""))

    @property
    def clean(self) -> bool:
        return bool(self.get("summary", {}).get("clean", False))

    def to_dict(self) -> Dict[str, Any]:
        return dict(self)

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self, indent=indent, sort_keys=True)


def _discover_image_paths(root: Path) -> List[Path]:
    found: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in _SCANNABLE_EXTENSIONS:
            found.append(p)
    return found


def _to_gray_2d_f64(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return np.ascontiguousarray(a)
    if a.ndim == 3 and a.shape[2] >= 3:
        return np.ascontiguousarray(
            0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
        )
    if a.ndim == 3 and a.shape[0] >= 3:
        return np.ascontiguousarray(
            0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]
        )
    if a.ndim == 5:
        return np.ascontiguousarray(a[0, 0, 0])
    return np.ascontiguousarray(np.squeeze(a))


def scan_manuscript(
    paths: Union[
        PathLike,
        Sequence[PathLike],
        Sequence[Tuple[str, np.ndarray]],
        Sequence[Tuple[str, np.ndarray, Optional[str]]],
        Mapping[str, Union[np.ndarray, PathLike]],
    ],
    *,
    min_ncc: Optional[float] = None,
    tile_sizes: Optional[Sequence[int]] = None,
    check_splice_seams: bool = True,
    check_intra_panel: bool = True,
    folder_groups: Optional[Sequence[Optional[str]]] = None,
) -> ManuscriptScanReport:
    """Scan local manuscript panels for dihedral duplications and Western blot splice seams.

    Runs 100% locally in pure Rust with zero cloud upload and returns a cryptographically
    sealed `ManuscriptScanReport` (JSON-serializable dict subclass).
    """
    ts = [int(t) for t in tile_sizes] if tile_sizes is not None else None

    # Mapping of panel_id -> array or path
    if isinstance(paths, Mapping):
        items = list(paths.items())
        if items and isinstance(items[0][1], np.ndarray):
            panels = [(str(k), _to_gray_2d_f64(v), None) for k, v in items]
            raw = _pixelogy_native.scan_manuscript_arrays(
                panels,
                min_ncc,
                ts,
                bool(check_splice_seams),
                bool(check_intra_panel),
            )
            return ManuscriptScanReport(json.loads(raw))
        path_list = [os.fspath(v) for _, v in items]
        groups = [str(Path(p).parent) for p in path_list]
        raw = _pixelogy_native.scan_manuscript_paths(
            path_list,
            groups,
            min_ncc,
            ts,
            bool(check_splice_seams),
            bool(check_intra_panel),
        )
        return ManuscriptScanReport(json.loads(raw))

    # Single directory or file path
    if isinstance(paths, (str, os.PathLike)):
        p = Path(paths)
        if p.is_dir():
            discovered = _discover_image_paths(p)
            path_list = [os.fspath(x) for x in discovered]
            groups = [str(x.parent) for x in discovered]
        else:
            path_list = [os.fspath(p)]
            groups = [str(p.parent)]
        raw = _pixelogy_native.scan_manuscript_paths(
            path_list,
            list(folder_groups) if folder_groups is not None else groups,
            min_ncc,
            ts,
            bool(check_splice_seams),
            bool(check_intra_panel),
        )
        return ManuscriptScanReport(json.loads(raw))

    seq = list(paths)
    if not seq:
        raise ValueError("scan_manuscript requires at least one path or panel array")

    # Sequence of (panel_id, ndarray[, folder_group]) tuples
    if isinstance(seq[0], tuple):
        panels_in = []
        for entry in seq:
            if len(entry) == 2:
                pid, arr = entry
                grp = None
            elif len(entry) == 3:
                pid, arr, grp = entry
            else:
                raise ValueError("Panel tuple must be (panel_id, array) or (panel_id, array, folder)")
            panels_in.append((str(pid), _to_gray_2d_f64(arr), grp))
        raw = _pixelogy_native.scan_manuscript_arrays(
            panels_in,
            min_ncc,
            ts,
            bool(check_splice_seams),
            bool(check_intra_panel),
        )
        return ManuscriptScanReport(json.loads(raw))

    # Sequence of file paths (expanding any directories cleanly)
    resolved_paths: List[str] = []
    resolved_groups: List[Optional[str]] = []
    for idx, item in enumerate(seq):
        p = Path(item)
        if p.is_dir():
            for child in _discover_image_paths(p):
                resolved_paths.append(os.fspath(child))
                resolved_groups.append(str(child.parent))
        else:
            resolved_paths.append(os.fspath(p))
            if folder_groups is not None and idx < len(folder_groups):
                resolved_groups.append(folder_groups[idx])
            else:
                resolved_groups.append(str(p.parent))

    raw = _pixelogy_native.scan_manuscript_paths(
        resolved_paths,
        resolved_groups,
        min_ncc,
        ts,
        bool(check_splice_seams),
        bool(check_intra_panel),
    )
    return ManuscriptScanReport(json.loads(raw))
