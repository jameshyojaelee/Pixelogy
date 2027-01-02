"""Bidirectional QuPath `.geojson` <-> Pixelogy `.pixelogy-study` (and napari Shapes) bridge.

Produces `pixelogy-study-v1` manifests with exact canonical SHA-256 provenance DAG parity
matching `pixelogy-engine/src/study.rs` and `packages/pixelogy-study-sdk/pixelogy_study.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

STUDY_SCHEMA_VERSION = "pixelogy-study-v1"
DEFAULT_RUO_DISCLAIMER = (
    "Research Use Only (RUO) — Not for Clinical Diagnosis or Therapeutic Decision-Making."
)
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}$")
PathLike = Union[str, os.PathLike[str]]


def _sanitize_component(raw: str, fallback: str = "study") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned or not _SAFE_COMPONENT_RE.match(cleaned):
        return fallback
    return cleaned[:120]


def _update_len_prefixed(hasher: "hashlib._Hash", text: str) -> None:
    encoded = text.encode("utf-8")
    hasher.update(struct.pack("<Q", len(encoded)))
    hasher.update(encoded)


def compute_provenance_node_sha256(node: Mapping[str, Any]) -> str:
    """Canonical SHA-256 hash of a `StudyProvenanceNode` (parity with Rust `study.rs`)."""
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


def compute_study_provenance_root(manifest: Mapping[str, Any]) -> str:
    """Canonical SHA-256 `provenance_root_sha256` (parity with Rust `study.rs`)."""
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


def _hash_bytes_dual(data: bytes) -> Tuple[str, str]:
    """Compute (sha256, blake3) using pixelogy native extension when available."""
    try:
        from pixelogy import _pixelogy_native

        return _pixelogy_native.hash_bytes_hex(data)
    except Exception:
        sha = hashlib.sha256(data).hexdigest()
        return sha, sha


def _normalize_measurements(raw: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, Mapping) and "name" in entry and "value" in entry:
                try:
                    out[str(entry["name"])] = float(entry["value"])
                except (TypeError, ValueError):
                    continue
    return out


def _strip_closing_vertex(ring: Sequence[Sequence[float]]) -> List[List[float]]:
    pts = [[float(p[0]), float(p[1])] for p in ring if len(p) >= 2]
    if len(pts) >= 2 and pts[0][0] == pts[-1][0] and pts[0][1] == pts[-1][1]:
        pts = pts[:-1]
    return pts


def _close_ring(pts: Sequence[Sequence[float]]) -> List[List[float]]:
    ring = [[float(p[0]), float(p[1])] for p in pts if len(p) >= 2]
    if ring and (ring[0][0] != ring[-1][0] or ring[0][1] != ring[-1][1]):
        ring.append([ring[0][0], ring[0][1]])
    return ring


def _extract_features(geojson_data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    gtype = geojson_data.get("type")
    if gtype == "FeatureCollection":
        return [f for f in geojson_data.get("features", []) if isinstance(f, dict)]
    if gtype == "Feature":
        return [dict(geojson_data)]
    if gtype in ("Polygon", "MultiPolygon", "Point", "MultiPoint", "LineString"):
        return [{"type": "Feature", "geometry": dict(geojson_data), "properties": {}}]
    raise ValueError(f"Unsupported GeoJSON root type: {gtype!r}")


def qupath_geojson_to_study_rois(
    geojson_data: Mapping[str, Any],
    *,
    source_id: str = "source_0",
    set_id: str = "qupath_annotations",
    set_name: str = "QuPath Annotations",
) -> Dict[str, Any]:
    """Convert a QuPath GeoJSON `FeatureCollection` (or `Feature`) into a Pixelogy `StudyRoiSet` dict."""
    features = _extract_features(geojson_data)
    rois: List[Dict[str, Any]] = []

    for idx, feat in enumerate(features):
        geom = feat.get("geometry") or {}
        gtype = str(geom.get("type", ""))
        coords_raw = geom.get("coordinates")
        props = feat.get("properties") or {}
        if not isinstance(props, Mapping):
            props = {}

        classification = props.get("classification")
        cls_name: Optional[str] = None
        cls_color: Optional[List[int]] = None
        if isinstance(classification, Mapping):
            if classification.get("name") is not None:
                cls_name = str(classification["name"])
            color = classification.get("color")
            if isinstance(color, (list, tuple)) and len(color) >= 3:
                cls_color = [int(color[0]), int(color[1]), int(color[2])]
        elif isinstance(classification, str):
            cls_name = classification

        label = str(props.get("name") or cls_name or f"qupath_roi_{idx}")
        base_id = str(feat.get("id") or f"qp_{idx}")
        object_type = str(props.get("objectType", "annotation"))
        is_locked = bool(props.get("isLocked", False))
        measurements = _normalize_measurements(props.get("measurements"))

        plane = props.get("plane")
        z_slice: Optional[int] = None
        t_frame: Optional[int] = None
        if isinstance(plane, Mapping):
            if plane.get("z") is not None:
                z_slice = int(plane["z"])
            if plane.get("t") is not None:
                t_frame = int(plane["t"])

        base_meta: Dict[str, str] = {
            "qupath_object_type": object_type,
            "qupath_geometry_type": gtype,
        }
        if cls_name is not None:
            base_meta["qupath_classification"] = cls_name
        if cls_color is not None:
            base_meta["qupath_color_rgb"] = json.dumps(cls_color)
        if is_locked:
            base_meta["qupath_is_locked"] = "true"
        if measurements:
            base_meta["qupath_measurements"] = json.dumps(measurements, sort_keys=True)
        if props.get("name") is not None:
            base_meta["qupath_name"] = str(props["name"])

        if gtype == "Polygon" and isinstance(coords_raw, list) and coords_raw:
            outer = _strip_closing_vertex(coords_raw[0])
            meta = dict(base_meta)
            if len(coords_raw) > 1:
                holes = [_strip_closing_vertex(h) for h in coords_raw[1:]]
                meta["qupath_holes"] = json.dumps(holes)
            rois.append(
                {
                    "roi_id": base_id,
                    "label": label,
                    "kind": "polygon",
                    "z_slice": z_slice,
                    "t_frame": t_frame,
                    "coordinates": outer,
                    "instance_id": None,
                    "metadata": meta,
                }
            )
        elif gtype == "MultiPolygon" and isinstance(coords_raw, list):
            for part_idx, poly in enumerate(coords_raw):
                if not isinstance(poly, list) or not poly:
                    continue
                outer = _strip_closing_vertex(poly[0])
                meta = dict(base_meta)
                meta["qupath_multipolygon_parent"] = base_id
                meta["qupath_multipolygon_part"] = str(part_idx)
                if len(poly) > 1:
                    holes = [_strip_closing_vertex(h) for h in poly[1:]]
                    meta["qupath_holes"] = json.dumps(holes)
                rois.append(
                    {
                        "roi_id": f"{base_id}_part{part_idx}",
                        "label": label,
                        "kind": "polygon",
                        "z_slice": z_slice,
                        "t_frame": t_frame,
                        "coordinates": outer,
                        "instance_id": None,
                        "metadata": meta,
                    }
                )
        elif gtype == "Point" and isinstance(coords_raw, list) and len(coords_raw) >= 2:
            rois.append(
                {
                    "roi_id": base_id,
                    "label": label,
                    "kind": "point",
                    "z_slice": z_slice,
                    "t_frame": t_frame,
                    "coordinates": [[float(coords_raw[0]), float(coords_raw[1])]],
                    "instance_id": None,
                    "metadata": dict(base_meta),
                }
            )
        elif gtype == "MultiPoint" and isinstance(coords_raw, list):
            for pt_idx, pt in enumerate(coords_raw):
                if isinstance(pt, list) and len(pt) >= 2:
                    rois.append(
                        {
                            "roi_id": f"{base_id}_pt{pt_idx}",
                            "label": label,
                            "kind": "point",
                            "z_slice": z_slice,
                            "t_frame": t_frame,
                            "coordinates": [[float(pt[0]), float(pt[1])]],
                            "instance_id": None,
                            "metadata": dict(base_meta),
                        }
                    )
        elif gtype == "LineString" and isinstance(coords_raw, list) and coords_raw:
            pts = [[float(p[0]), float(p[1])] for p in coords_raw if len(p) >= 2]
            rois.append(
                {
                    "roi_id": base_id,
                    "label": label,
                    "kind": "polygon",
                    "z_slice": z_slice,
                    "t_frame": t_frame,
                    "coordinates": pts,
                    "instance_id": None,
                    "metadata": dict(base_meta),
                }
            )

    return {
        "set_id": _sanitize_component(set_id, "qupath_annotations"),
        "name": set_name,
        "source_id": _sanitize_component(source_id, "source_0"),
        "rois": rois,
    }


def _rect_to_polygon_ring(coords: Sequence[Sequence[float]]) -> List[List[float]]:
    if len(coords) == 2:
        (x0, y0), (x1, y1) = coords[0], coords[1]
        return _close_ring([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return _close_ring(coords)


def _ellipse_to_polygon_ring(
    coords: Sequence[Sequence[float]], segments: int = 32
) -> List[List[float]]:
    if len(coords) >= 2:
        (x0, y0), (x1, y1) = coords[0], coords[1]
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        rx = abs(x1 - x0) * 0.5
        ry = abs(y1 - y0) * 0.5
        pts = [
            [
                cx + rx * math.cos(2.0 * math.pi * i / segments),
                cy + ry * math.sin(2.0 * math.pi * i / segments),
            ]
            for i in range(segments)
        ]
        return _close_ring(pts)
    return _close_ring(coords)


def study_rois_to_qupath_geojson(
    roi_sets: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Convert Pixelogy `StudyRoiSet` list into a QuPath-compatible GeoJSON `FeatureCollection`."""
    features: List[Dict[str, Any]] = []

    for rset in roi_sets:
        set_name = str(rset.get("name", ""))
        source_id = str(rset.get("source_id", "source_0"))
        for roi in rset.get("rois", []):
            kind = str(roi.get("kind", "polygon")).lower()
            coords = roi.get("coordinates") or []
            meta = roi.get("metadata") or {}
            if not isinstance(meta, Mapping):
                meta = {}

            orig_gtype = str(meta.get("qupath_geometry_type", ""))
            if kind == "point" and coords:
                geometry: Dict[str, Any] = {
                    "type": "Point",
                    "coordinates": [float(coords[0][0]), float(coords[0][1])],
                }
            elif orig_gtype == "LineString" and coords:
                geometry = {
                    "type": "LineString",
                    "coordinates": [[float(p[0]), float(p[1])] for p in coords],
                }
            elif kind == "rect":
                geometry = {
                    "type": "Polygon",
                    "coordinates": [_rect_to_polygon_ring(coords)],
                }
            elif kind == "ellipse":
                geometry = {
                    "type": "Polygon",
                    "coordinates": [_ellipse_to_polygon_ring(coords)],
                }
            else:
                rings = [_close_ring(coords)]
                if "qupath_holes" in meta:
                    try:
                        holes = json.loads(meta["qupath_holes"])
                        for hole in holes:
                            rings.append(_close_ring(hole))
                    except Exception:
                        pass
                geometry = {
                    "type": "Polygon",
                    "coordinates": rings,
                }

            props: Dict[str, Any] = {
                "objectType": str(meta.get("qupath_object_type", "annotation")),
                "pixelogyRoiSet": set_name,
                "pixelogySourceId": source_id,
                "pixelogyKind": kind,
            }
            if meta.get("qupath_name"):
                props["name"] = str(meta["qupath_name"])
            elif roi.get("label"):
                props["name"] = str(roi["label"])

            cls_name = meta.get("qupath_classification") or roi.get("label")
            if cls_name:
                cls_obj: Dict[str, Any] = {"name": str(cls_name)}
                if "qupath_color_rgb" in meta:
                    try:
                        cls_obj["color"] = json.loads(meta["qupath_color_rgb"])
                    except Exception:
                        pass
                props["classification"] = cls_obj

            if meta.get("qupath_is_locked") == "true":
                props["isLocked"] = True

            if "qupath_measurements" in meta:
                try:
                    props["measurements"] = json.loads(meta["qupath_measurements"])
                except Exception:
                    pass

            plane: Dict[str, int] = {}
            if roi.get("z_slice") is not None:
                plane["z"] = int(roi["z_slice"])
            if roi.get("t_frame") is not None:
                plane["t"] = int(roi["t_frame"])
            if plane:
                props["plane"] = plane

            features.append(
                {
                    "type": "Feature",
                    "id": str(roi.get("roi_id", f"roi_{len(features)}")),
                    "geometry": geometry,
                    "properties": props,
                }
            )

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def import_qupath_geojson_to_study(
    geojson_path: PathLike,
    study_dir: PathLike,
    *,
    study_id: Optional[str] = None,
    title: Optional[str] = None,
    source_image_path: Optional[PathLike] = None,
    source_id: str = "source_0",
    set_id: str = "qupath_annotations",
    set_name: str = "QuPath Annotations",
    merge_existing: bool = True,
) -> Dict[str, Any]:
    """Import QuPath `.geojson` annotations into a cryptographically sealed `.pixelogy-study` bundle.

    Creates a fresh `pixelogy-study-v1` directory or merges `roi_sets` + provenance node into
    an existing bundle while recomputing canonical `provenance_root_sha256` matching Rust.
    """
    gj_path = Path(geojson_path)
    raw_geojson_bytes = gj_path.read_bytes()
    geojson_data = json.loads(raw_geojson_bytes.decode("utf-8"))
    roi_set = qupath_geojson_to_study_rois(
        geojson_data,
        source_id=source_id,
        set_id=set_id,
        set_name=set_name,
    )

    out_dir = Path(study_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("masks", "tables", "exports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "study.json"
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if merge_existing and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["updated_utc"] = now_utc
    else:
        sid = _sanitize_component(study_id or out_dir.stem or gj_path.stem, "qupath_study")
        manifest = {
            "schema_version": STUDY_SCHEMA_VERSION,
            "study_id": sid,
            "title": title or gj_path.stem,
            "description": f"Imported from QuPath GeoJSON ({gj_path.name})",
            "created_utc": now_utc,
            "updated_utc": now_utc,
            "software_version": "0.3.0",
            "sources": [],
            "display_states": [],
            "roi_sets": [],
            "active_gates": [],
            "plot_layouts": [],
            "human_edited_instances": [],
            "ruo_flags": {
                "research_use_only": True,
                "clinical_diagnosis_prohibited": True,
                "disclaimer": DEFAULT_RUO_DISCLAIMER,
                "acknowledged_by": None,
            },
            "masks": [],
            "tables": [],
            "exports": [],
            "provenance_dag": [],
            "provenance_root_sha256": "",
        }

    # Optionally register read-only source image reference with real SHA-256 + BLAKE3 digests.
    if source_image_path is not None:
        sp = Path(source_image_path)
        if sp.is_file():
            raw_img = sp.read_bytes()
            sha, b3 = _hash_bytes_dual(raw_img)
            dims = [0, 0, 1, 1, 1]
            cal: Dict[str, Any] = {
                "um_per_px": None,
                "voxel_size_um": None,
                "calibrated": False,
            }
            fmt_name = sp.suffix.lstrip(".").lower() or "unknown"
            try:
                import pixelogy

                meta = pixelogy.io.sniff(sp)
                fmt_name = meta.format
                if meta.dimensions:
                    dims = [
                        int(meta.dimensions["x"]),
                        int(meta.dimensions["y"]),
                        int(meta.dimensions["z"]),
                        int(meta.dimensions["t"]),
                        int(meta.dimensions["c"]),
                    ]
                if meta.um_per_px is not None:
                    cal = {
                        "um_per_px": meta.um_per_px,
                        "voxel_size_um": list(meta.voxel_size_um) if meta.voxel_size_um else None,
                        "calibrated": True,
                    }
            except Exception:
                pass

            clean_src_id = _sanitize_component(source_id, "source_0")
            existing_ids = {s.get("source_id") for s in manifest.get("sources", [])}
            if clean_src_id not in existing_ids:
                manifest.setdefault("sources", []).append(
                    {
                        "source_id": clean_src_id,
                        "path": os.fspath(sp.resolve()),
                        "format": fmt_name,
                        "sha256": sha,
                        "blake3": b3,
                        "byte_len": len(raw_img),
                        "dimensions_xyztc": dims,
                        "calibration": cal,
                        "read_only": True,
                    }
                )

    # Replace or append ROI set with matching set_id
    roi_sets = [
        rs for rs in manifest.get("roi_sets", []) if rs.get("set_id") != roi_set["set_id"]
    ]
    roi_sets.append(roi_set)
    manifest["roi_sets"] = roi_sets

    # Append canonical provenance DAG node for the QuPath import
    gj_sha256 = hashlib.sha256(raw_geojson_bytes).hexdigest()
    existing_dag = list(manifest.get("provenance_dag", []))
    node_id = _sanitize_component(f"qupath_import_{len(existing_dag)}", "qupath_import_0")
    parent_ids = [
        str(s["source_id"]) for s in manifest.get("sources", []) if s.get("source_id") == roi_set["source_id"]
    ]
    node: Dict[str, Any] = {
        "node_id": node_id,
        "kind": "qupath_geojson_import",
        "parent_ids": parent_ids,
        "params_json": json.dumps(
            {
                "filename": gj_path.name,
                "set_id": roi_set["set_id"],
                "roi_count": len(roi_set["rois"]),
            },
            sort_keys=True,
        ),
        "output_sha256": gj_sha256,
        "timestamp_utc": now_utc,
        "node_sha256": "",
    }
    node["node_sha256"] = compute_provenance_node_sha256(node)
    existing_dag.append(node)
    manifest["provenance_dag"] = existing_dag
    manifest["provenance_root_sha256"] = compute_study_provenance_root(manifest)

    # Atomic write via temp sibling
    tmp_path = out_dir / "study.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest


def export_study_to_qupath_geojson(
    study_dir: PathLike,
    output_geojson_path: PathLike,
) -> Dict[str, Any]:
    """Export all `roi_sets` in a `.pixelogy-study` bundle to a QuPath-importable `.geojson` file."""
    sdir = Path(study_dir)
    manifest_path = sdir / "study.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"study.json not found inside {sdir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fc = study_rois_to_qupath_geojson(manifest.get("roi_sets", []))

    out_path = Path(output_geojson_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fc, indent=2) + "\n", encoding="utf-8")
    return fc


def qupath_geojson_to_napari_shapes(
    geojson_data: Mapping[str, Any],
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Convert QuPath GeoJSON features into `(shapes_data, add_kwargs)` for napari `Shapes`.

    Translates GeoJSON `[x, y]` coordinates into napari `[row, col] = [y, x]` order.
    """
    roi_set = qupath_geojson_to_study_rois(geojson_data)
    shapes_data: List[np.ndarray] = []
    shape_types: List[str] = []
    labels: List[str] = []
    roi_ids: List[str] = []
    object_types: List[str] = []
    edge_colors: List[List[float]] = []

    for roi in roi_set["rois"]:
        coords = roi.get("coordinates") or []
        if not coords:
            continue
        meta = roi.get("metadata") or {}
        kind = str(roi.get("kind", "polygon"))
        gtype = str(meta.get("qupath_geometry_type", ""))

        # Swap [x, y] -> [y, x] for napari coordinate system
        yx = np.array([[float(p[1]), float(p[0])] for p in coords], dtype=np.float64)
        if kind == "point" and yx.shape[0] == 1:
            # Represent point as tiny 4-vertex diamond/marker or path when mixed in Shapes layer
            cy, cx = float(yx[0, 0]), float(yx[0, 1])
            yx = np.array(
                [[cy - 1.0, cx - 1.0], [cy - 1.0, cx + 1.0], [cy + 1.0, cx + 1.0], [cy + 1.0, cx - 1.0]],
                dtype=np.float64,
            )
            shape_types.append("ellipse")
        elif gtype == "LineString":
            shape_types.append("path")
        else:
            shape_types.append("polygon")

        shapes_data.append(yx)
        labels.append(str(roi.get("label", "")))
        roi_ids.append(str(roi.get("roi_id", "")))
        object_types.append(str(meta.get("qupath_object_type", "annotation")))

        color_rgba = [0.2, 0.8, 1.0, 1.0]
        if "qupath_color_rgb" in meta:
            try:
                rgb = json.loads(meta["qupath_color_rgb"])
                color_rgba = [float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0, 1.0]
            except Exception:
                pass
        edge_colors.append(color_rgba)

    add_kwargs: Dict[str, Any] = {
        "name": roi_set["name"],
        "shape_type": shape_types if shape_types else "polygon",
        "properties": {
            "roi_id": roi_ids,
            "label": labels,
            "object_type": object_types,
        },
        "edge_color": edge_colors if edge_colors else "cyan",
        "face_color": "transparent",
        "metadata": {
            "pixelogy_roi_set": roi_set,
        },
    }
    return shapes_data, add_kwargs


def napari_shapes_to_qupath_geojson(
    shapes_data: Sequence[np.ndarray],
    shape_types: Optional[Sequence[str]] = None,
    *,
    properties: Optional[Mapping[str, Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Convert napari `Shapes` layer data (`[y, x]` coordinates) into QuPath GeoJSON (`[x, y]`)."""
    features: List[Dict[str, Any]] = []
    props = properties or {}

    for idx, arr in enumerate(shapes_data):
        pts = np.asarray(arr, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 2:
            continue
        # Extract last two columns as (y, x) -> swap to GeoJSON [x, y]
        xy = [[float(row[-1]), float(row[-2])] for row in pts]
        stype = str(shape_types[idx]).lower() if shape_types and idx < len(shape_types) else "polygon"

        if stype in ("path", "line"):
            geometry: Dict[str, Any] = {"type": "LineString", "coordinates": xy}
        else:
            geometry = {"type": "Polygon", "coordinates": [_close_ring(xy)]}

        roi_id = str(props["roi_id"][idx]) if "roi_id" in props and idx < len(props["roi_id"]) else f"napari_roi_{idx}"
        label = str(props["label"][idx]) if "label" in props and idx < len(props["label"]) else f"ROI_{idx}"
        obj_type = (
            str(props["object_type"][idx])
            if "object_type" in props and idx < len(props["object_type"])
            else "annotation"
        )

        feat_props: Dict[str, Any] = {
            "objectType": obj_type,
            "name": label,
            "classification": {"name": label},
        }
        if pts.shape[1] >= 3:
            feat_props["plane"] = {"z": int(round(float(pts[0, 0])))}

        features.append(
            {
                "type": "Feature",
                "id": roi_id,
                "geometry": geometry,
                "properties": feat_props,
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }
