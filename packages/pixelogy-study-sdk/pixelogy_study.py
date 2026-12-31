"""Python SDK for reading, verifying, and analyzing `.pixelogy-study` workspaces.

Supports the `pixelogy-study-v1` schema with zero mandatory third-party dependencies
(Python 3.9+ stdlib only) and optional integrations for `pandas`, `numpy`, `tifffile`,
and `anndata`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

STUDY_SCHEMA_VERSION = "pixelogy-study-v1"
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}$")


class StudyError(ValueError):
    """Raised when a `.pixelogy-study` bundle is malformed, unsafe, or fails verification."""


@dataclass
class StudyIntegrityResult:
    """Result of `verify_study()`."""

    valid: bool
    schema_version: str
    study_id: str
    checked_masks: int = 0
    checked_tables: int = 0
    checked_exports: int = 0
    checked_dag_nodes: int = 0
    provenance_root_verified: bool = False
    errors: List[str] = field(default_factory=list)


def sanitize_component(name: str) -> str:
    """Validate a single study identifier or filename component."""
    if not isinstance(name, str) or not name:
        raise StudyError("study path component must be a non-empty string")
    if (
        name in (".", "..")
        or name.startswith(".")
        or ".." in name
        or "/" in name
        or "\\" in name
        or ":" in name
        or not _SAFE_COMPONENT_RE.match(name)
    ):
        raise StudyError(f"unsafe study path component rejected: {name!r}")
    return name


def validate_relative_path(rel_path: str, expected_subdir: str) -> str:
    """Ensure a manifest relative path stays strictly inside `<expected_subdir>/<safe_file>`."""
    if (
        not isinstance(rel_path, str)
        or rel_path.startswith("/")
        or rel_path.startswith("\\")
        or "\\" in rel_path
        or ".." in rel_path
    ):
        raise StudyError(f"bundle relative path failed traversal check: {rel_path!r}")
    prefix = f"{expected_subdir}/"
    if not rel_path.startswith(prefix):
        raise StudyError(
            f"bundle relative path {rel_path!r} must reside directly under {prefix!r}"
        )
    filename = sanitize_component(rel_path[len(prefix) :])
    return f"{expected_subdir}/{filename}"


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise StudyError(f"symlink refused inside .pixelogy-study bundle: {path}")


def _read_regular_bytes(path: Path) -> bytes:
    _refuse_symlink(path)
    if not path.exists():
        raise StudyError(f"missing required file inside .pixelogy-study bundle: {path}")
    if not path.is_file():
        raise StudyError(f"expected regular file inside .pixelogy-study bundle: {path}")
    return path.read_bytes()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _update_len_prefixed(hasher: "hashlib._Hash", text: str) -> None:
    encoded = text.encode("utf-8")
    hasher.update(struct.pack("<Q", len(encoded)))
    hasher.update(encoded)


def compute_provenance_node_sha256(node: Dict[str, Any]) -> str:
    """Recompute the canonical SHA-256 hash of a `StudyProvenanceNode` (matches Rust kernel)."""
    h = hashlib.sha256()
    _update_len_prefixed(h, "pixelogy-study-node-v1")
    _update_len_prefixed(h, str(node["node_id"]))
    _update_len_prefixed(h, str(node["kind"]))
    parent_ids = list(node.get("parent_ids", []))
    h.update(struct.pack("<Q", len(parent_ids)))
    for pid in parent_ids:
        _update_len_prefixed(h, str(pid))
    _update_len_prefixed(h, str(node.get("params_json", "")))
    _update_len_prefixed(h, str(node["output_sha256"]))
    return h.hexdigest()


def compute_study_provenance_root(manifest: Dict[str, Any]) -> str:
    """Recompute the canonical SHA-256 `provenance_root_sha256` (matches Rust kernel)."""
    h = hashlib.sha256()
    _update_len_prefixed(h, STUDY_SCHEMA_VERSION)
    _update_len_prefixed(h, str(manifest["study_id"]))

    sources = sorted(
        (str(s["source_id"]), str(s["sha256"]), str(s["blake3"]))
        for s in manifest.get("sources", [])
    )
    h.update(struct.pack("<Q", len(sources)))
    for sid, sha, b3 in sources:
        _update_len_prefixed(h, sid)
        _update_len_prefixed(h, sha)
        _update_len_prefixed(h, b3)

    masks = sorted(
        (str(m["mask_id"]), str(m["sha256"]), str(m["blake3"]))
        for m in manifest.get("masks", [])
    )
    h.update(struct.pack("<Q", len(masks)))
    for mid, sha, b3 in masks:
        _update_len_prefixed(h, mid)
        _update_len_prefixed(h, sha)
        _update_len_prefixed(h, b3)

    tables = sorted(
        (str(t["table_id"]), str(t["sha256"]), str(t["blake3"]))
        for t in manifest.get("tables", [])
    )
    h.update(struct.pack("<Q", len(tables)))
    for tid, sha, b3 in tables:
        _update_len_prefixed(h, tid)
        _update_len_prefixed(h, sha)
        _update_len_prefixed(h, b3)

    exports = sorted(
        (str(e["name"]), str(e["sha256"]), str(e["blake3"]))
        for e in manifest.get("exports", [])
    )
    h.update(struct.pack("<Q", len(exports)))
    for name, sha, b3 in exports:
        _update_len_prefixed(h, name)
        _update_len_prefixed(h, sha)
        _update_len_prefixed(h, b3)

    edits = manifest.get("human_edited_instances", [])
    h.update(struct.pack("<Q", len(edits)))
    for ed in edits:
        _update_len_prefixed(h, str(ed["edit_id"]))
        _update_len_prefixed(h, str(ed["mask_id"]))
        h.update(struct.pack("<I", int(ed["instance_id"])))
        _update_len_prefixed(h, str(ed["before_sha256"]))
        _update_len_prefixed(h, str(ed["after_sha256"]))

    dag_nodes = sorted(
        (str(n["node_id"]), str(n["node_sha256"]))
        for n in manifest.get("provenance_dag", [])
    )
    h.update(struct.pack("<Q", len(dag_nodes)))
    for nid, nsha in dag_nodes:
        _update_len_prefixed(h, nid)
        _update_len_prefixed(h, nsha)

    return h.hexdigest()


def load_study(path: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    """Load and validate `study.json` from a `.pixelogy-study` workspace directory."""
    study_dir = Path(path)
    _refuse_symlink(study_dir)
    if not study_dir.is_dir():
        raise StudyError(f"study directory not found or not a directory: {study_dir}")

    raw = _read_regular_bytes(study_dir / "study.json")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise StudyError(f"failed to parse study.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise StudyError("study.json root must be a JSON object")
    if manifest.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise StudyError(
            f"unsupported schema_version {manifest.get('schema_version')!r} "
            f"(expected {STUDY_SCHEMA_VERSION!r})"
        )
    sanitize_component(str(manifest.get("study_id", "")))

    for src in manifest.get("sources", []):
        sanitize_component(str(src.get("source_id", "")))
        if src.get("read_only") is not True:
            raise StudyError(f"source {src.get('source_id')!r} must have read_only=true")

    for mask in manifest.get("masks", []):
        sanitize_component(str(mask.get("mask_id", "")))
        validate_relative_path(str(mask.get("relative_path", "")), "masks")

    for tbl in manifest.get("tables", []):
        sanitize_component(str(tbl.get("table_id", "")))
        validate_relative_path(str(tbl.get("relative_path", "")), "tables")

    for exp in manifest.get("exports", []):
        sanitize_component(str(exp.get("name", "")))
        validate_relative_path(str(exp.get("relative_path", "")), "exports")

    return manifest


def verify_study(path: Union[str, os.PathLike[str]]) -> StudyIntegrityResult:
    """Verify schema, symlink safety, SHA-256 digests, and provenance DAG of a study bundle."""
    study_dir = Path(path)
    manifest = load_study(study_dir)
    errors: List[str] = []

    for sub in ("masks", "tables", "exports"):
        sub_path = study_dir / sub
        if sub_path.is_symlink():
            errors.append(f"symlink refused for subdirectory: {sub_path}")

    checked_dag_nodes = 0
    source_ids = {str(s["source_id"]) for s in manifest.get("sources", [])}
    node_ids = {str(n["node_id"]) for n in manifest.get("provenance_dag", [])}
    for node in manifest.get("provenance_dag", []):
        checked_dag_nodes += 1
        expected_sha = compute_provenance_node_sha256(node)
        if node.get("node_sha256") != expected_sha:
            errors.append(
                f"provenance DAG node {node.get('node_id')!r} hash mismatch "
                f"(expected {expected_sha}, got {node.get('node_sha256')})"
            )
        for pid in node.get("parent_ids", []):
            if str(pid) not in node_ids and str(pid) not in source_ids:
                errors.append(
                    f"provenance DAG node {node.get('node_id')!r} references missing parent {pid!r}"
                )

    expected_root = compute_study_provenance_root(manifest)
    root_ok = manifest.get("provenance_root_sha256") == expected_root
    if not root_ok:
        errors.append(
            f"provenance_root_sha256 mismatch (expected {expected_root}, "
            f"got {manifest.get('provenance_root_sha256')})"
        )

    checked_masks = 0
    for mask in manifest.get("masks", []):
        checked_masks += 1
        try:
            rel = validate_relative_path(str(mask["relative_path"]), "masks")
            data = _read_regular_bytes(study_dir / rel)
        except StudyError as exc:
            errors.append(f"mask {mask.get('mask_id')!r}: {exc}")
            continue
        actual_sha = _sha256_bytes(data)
        if actual_sha != mask.get("sha256"):
            errors.append(
                f"mask {mask.get('mask_id')!r} sha256 mismatch "
                f"(expected {mask.get('sha256')}, got {actual_sha})"
            )

    checked_tables = 0
    for tbl in manifest.get("tables", []):
        checked_tables += 1
        try:
            rel = validate_relative_path(str(tbl["relative_path"]), "tables")
            data = _read_regular_bytes(study_dir / rel)
        except StudyError as exc:
            errors.append(f"table {tbl.get('table_id')!r}: {exc}")
            continue
        actual_sha = _sha256_bytes(data)
        if actual_sha != tbl.get("sha256"):
            errors.append(
                f"table {tbl.get('table_id')!r} sha256 mismatch "
                f"(expected {tbl.get('sha256')}, got {actual_sha})"
            )

    checked_exports = 0
    for exp in manifest.get("exports", []):
        checked_exports += 1
        try:
            rel = validate_relative_path(str(exp["relative_path"]), "exports")
            data = _read_regular_bytes(study_dir / rel)
        except StudyError as exc:
            errors.append(f"export {exp.get('name')!r}: {exc}")
            continue
        if len(data) != int(exp.get("byte_len", -1)):
            errors.append(
                f"export {exp.get('name')!r} byte_len mismatch "
                f"(expected {exp.get('byte_len')}, got {len(data)})"
            )
        actual_sha = _sha256_bytes(data)
        if actual_sha != exp.get("sha256"):
            errors.append(
                f"export {exp.get('name')!r} sha256 mismatch "
                f"(expected {exp.get('sha256')}, got {actual_sha})"
            )

    return StudyIntegrityResult(
        valid=len(errors) == 0,
        schema_version=str(manifest["schema_version"]),
        study_id=str(manifest["study_id"]),
        checked_masks=checked_masks,
        checked_tables=checked_tables,
        checked_exports=checked_exports,
        checked_dag_nodes=checked_dag_nodes,
        provenance_root_verified=root_ok,
        errors=errors,
    )


def _decode_uncompressed_single_plane_tiff(data: bytes) -> Tuple[int, int, List[List[int]]]:
    """Minimal stdlib decoder for single-plane uncompressed 8/16-bit TIFF masks."""
    if len(data) < 8:
        raise StudyError("TIFF mask buffer truncated")
    order = data[:2]
    if order == b"II":
        endian = "<"
    elif order == b"MM":
        endian = ">"
    else:
        raise StudyError("invalid TIFF byte order header")
    magic, ifd_offset = struct.unpack(f"{endian}HI", data[2:8])
    if magic != 42:
        raise StudyError(f"unsupported TIFF magic {magic} in stdlib fallback (install tifffile)")

    num_entries = struct.unpack(f"{endian}H", data[ifd_offset : ifd_offset + 2])[0]
    tags: Dict[int, Tuple[int, int, bytes]] = {}
    pos = ifd_offset + 2
    for _ in range(num_entries):
        tag_id, field_type, count = struct.unpack(f"{endian}HHI", data[pos : pos + 8])
        val_bytes = data[pos + 8 : pos + 12]
        tags[tag_id] = (field_type, count, val_bytes)
        pos += 12

    def _read_ints(tag_id: int) -> List[int]:
        if tag_id not in tags:
            return []
        ftype, count, vbytes = tags[tag_id]
        type_fmt = {1: ("B", 1), 3: ("H", 2), 4: ("I", 4)}.get(ftype)
        if type_fmt is None:
            raise StudyError(f"unsupported TIFF tag type {ftype} for tag {tag_id}")
        fmt_ch, elem_size = type_fmt
        total_bytes = count * elem_size
        if total_bytes <= 4:
            raw = vbytes[:total_bytes]
        else:
            off = struct.unpack(f"{endian}I", vbytes)[0]
            raw = data[off : off + total_bytes]
        return list(struct.unpack(f"{endian}{count}{fmt_ch}", raw))

    width = _read_ints(256)[0]
    height = _read_ints(257)[0]
    bps = _read_ints(258)[0]
    compression = (_read_ints(259) or [1])[0]
    if compression != 1:
        raise StudyError(
            f"compressed TIFF (compression={compression}) requires optional `tifffile` package"
        )
    offsets = _read_ints(273)
    byte_counts = _read_ints(279)
    raw_pixels = bytearray()
    for off, cnt in zip(offsets, byte_counts):
        raw_pixels.extend(data[off : off + cnt])

    if bps == 8:
        flat = list(raw_pixels[: width * height])
    elif bps == 16:
        flat = list(struct.unpack(f"{endian}{width * height}H", raw_pixels[: width * height * 2]))
    else:
        raise StudyError(f"unsupported TIFF bits_per_sample={bps} in stdlib fallback")

    rows = [flat[r * width : (r + 1) * width] for r in range(height)]
    return width, height, rows


def load_mask(
    path: Union[str, os.PathLike[str]],
    mask_id: str,
    *,
    verify_hash: bool = True,
) -> Any:
    """Load a lossless label mask from `masks/<mask_id>.tif`.

    Returns a `numpy.ndarray` if `tifffile` or `numpy` is installed, otherwise a 2D Python `list[list[int]]`.
    """
    study_dir = Path(path)
    clean_id = sanitize_component(mask_id)
    manifest = load_study(study_dir)
    entry = next((m for m in manifest.get("masks", []) if m.get("mask_id") == clean_id), None)
    if entry is None:
        raise StudyError(f"mask_id {clean_id!r} not found in study.json")
    rel = validate_relative_path(str(entry["relative_path"]), "masks")
    mask_path = study_dir / rel
    data = _read_regular_bytes(mask_path)
    if verify_hash and _sha256_bytes(data) != entry.get("sha256"):
        raise StudyError(f"mask {clean_id!r} failed SHA-256 integrity check")

    try:
        import tifffile  # type: ignore

        return tifffile.imread(str(mask_path))
    except ImportError:
        _, _, rows = _decode_uncompressed_single_plane_tiff(data)
        try:
            import numpy as np  # type: ignore

            dtype = np.uint16 if entry.get("dtype") == "u16" else np.uint8
            return np.asarray(rows, dtype=dtype)
        except ImportError:
            return rows


def load_table(
    path: Union[str, os.PathLike[str]],
    table_id: str,
    *,
    as_dataframe: bool = True,
    verify_hash: bool = True,
) -> Any:
    """Load a quantitative table from `tables/<table_id>.csv`.

    Returns a `pandas.DataFrame` when `pandas` is installed and `as_dataframe=True`,
    otherwise a `list[dict[str, str]]`.
    """
    study_dir = Path(path)
    clean_id = sanitize_component(table_id)
    manifest = load_study(study_dir)
    entry = next((t for t in manifest.get("tables", []) if t.get("table_id") == clean_id), None)
    if entry is None:
        raise StudyError(f"table_id {clean_id!r} not found in study.json")
    rel = validate_relative_path(str(entry["relative_path"]), "tables")
    table_path = study_dir / rel
    data = _read_regular_bytes(table_path)
    if verify_hash and _sha256_bytes(data) != entry.get("sha256"):
        raise StudyError(f"table {clean_id!r} failed SHA-256 integrity check")

    if as_dataframe:
        try:
            import pandas as pd  # type: ignore

            return pd.read_csv(table_path)
        except ImportError:
            pass

    text = data.decode("utf-8")
    reader = csv.DictReader(text.splitlines())
    return list(reader)


def to_anndata(
    path: Union[str, os.PathLike[str]],
    table_id: str,
    feature_columns: Optional[Sequence[str]] = None,
) -> Any:
    """Convert a quantitative study table to an `anndata.AnnData` object (requires `anndata` + `pandas`)."""
    try:
        import anndata as ad  # type: ignore
        import numpy as np  # type: ignore
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "to_anndata() requires optional packages `anndata`, `pandas`, and `numpy`"
        ) from exc

    manifest = load_study(path)
    df = load_table(path, table_id, as_dataframe=True)
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if feature_columns is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    else:
        numeric_cols = list(feature_columns)
    obs_cols = [c for c in df.columns if c not in numeric_cols]

    x_mat = df[numeric_cols].to_numpy(dtype=np.float64) if numeric_cols else np.empty((len(df), 0))
    obs_df = df[obs_cols].copy() if obs_cols else pd.DataFrame(index=df.index)
    var_df = pd.DataFrame(index=pd.Index(numeric_cols, name="feature"))
    return ad.AnnData(
        X=x_mat,
        obs=obs_df,
        var=var_df,
        uns={
            "pixelogy_study_schema": manifest["schema_version"],
            "pixelogy_study_id": manifest["study_id"],
            "pixelogy_provenance_root_sha256": manifest.get("provenance_root_sha256", ""),
            "pixelogy_ruo_flags": manifest.get("ruo_flags", {}),
        },
    )
