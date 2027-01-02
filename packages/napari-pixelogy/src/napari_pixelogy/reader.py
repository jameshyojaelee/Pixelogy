"""npe2 napari reader registering Pixelogy's 36 zero-JVM bio-imaging formats, `.pixelogy-study`, and QuPath `.geojson`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .qupath_bridge import qupath_geojson_to_napari_shapes

LayerDataTuple = Tuple[Any, Dict[str, Any], str]
PathOrPaths = Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]]

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".czi",
        ".lsm",
        ".nd2",
        ".lif",
        ".oir",
        ".vsi",
        ".oib",
        ".ims",
        ".svs",
        ".ndpi",
        ".mrxs",
        ".qptiff",
        ".gel",
        ".scn",
        ".tif",
        ".tiff",
        ".btf",
        ".tf8",
        ".zarr",
        ".dcm",
        ".nii",
        ".gz",  # .nii.gz checked explicitly below
        ".nrrd",
        ".nhdr",
        ".h5ad",
        ".roi",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".gif",
        ".avi",
        ".geojson",
        ".pixelogy-study",
    }
)


def _is_supported_path(path_str: Union[str, os.PathLike[str]]) -> bool:
    p = Path(path_str)
    name_lower = p.name.lower()
    if name_lower.endswith(".pixelogy-study") or name_lower.endswith(".nii.gz") or name_lower.endswith(".ome.tif") or name_lower.endswith(".ome.tiff"):
        return True
    if p.is_dir():
        if (p / "study.json").is_file():
            return True
        if (p / ".zattrs").is_file() or (p / "zarr.json").is_file() or name_lower.endswith(".zarr"):
            return True
        if name_lower.endswith(".mrxs"):
            return True
        return False

    ext = p.suffix.lower()
    if ext == ".gz":
        return name_lower.endswith(".nii.gz")
    if ext in SUPPORTED_EXTENSIONS:
        return True

    # Magic-byte sniff fallback via Pixelogy zero-JVM sniffer
    if p.is_file():
        try:
            import pixelogy

            meta = pixelogy.io.sniff(p, inspect_metadata=False)
            return meta.format != "unknown"
        except Exception:
            return False
    return False


def napari_get_reader(path: PathOrPaths) -> Optional[Callable[[PathOrPaths], List[LayerDataTuple]]]:
    """npe2 entry point: return `reader_function` if Pixelogy supports the given path(s)."""
    paths = [path] if isinstance(path, (str, os.PathLike)) else list(path)
    if not paths:
        return None
    if all(_is_supported_path(p) for p in paths):
        return reader_function
    return None


def _read_study_bundle(study_dir: Path) -> List[LayerDataTuple]:
    import pixelogy

    manifest_path = study_dir / "study.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layers: List[LayerDataTuple] = []

    # 1. Load any masks embedded inside the study bundle as napari Labels layers
    for mask_entry in manifest.get("masks", []):
        rel = mask_entry.get("relative_path", "")
        mask_path = study_dir / rel
        if mask_path.is_file():
            img = pixelogy.io.read(mask_path)
            arr = np.squeeze(img.data)
            layers.append(
                (
                    arr,
                    {
                        "name": str(mask_entry.get("mask_id", mask_path.stem)),
                        "metadata": {
                            "pixelogy_study_id": manifest.get("study_id"),
                            "mask_entry": mask_entry,
                            "sha256": img.sha256,
                            "blake3": img.blake3,
                        },
                    },
                    "labels",
                )
            )

    # 2. Load ROI sets as napari Shapes layers
    for roi_set in manifest.get("roi_sets", []):
        from .qupath_bridge import study_rois_to_qupath_geojson

        fc = study_rois_to_qupath_geojson([roi_set])
        shapes_data, kwargs = qupath_geojson_to_napari_shapes(fc)
        kwargs["name"] = str(roi_set.get("name") or roi_set.get("set_id") or "Study ROIs")
        kwargs["metadata"]["pixelogy_study_id"] = manifest.get("study_id")
        layers.append((shapes_data, kwargs, "shapes"))

    return layers


def _read_geojson(geojson_path: Path) -> List[LayerDataTuple]:
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    shapes_data, kwargs = qupath_geojson_to_napari_shapes(data)
    kwargs["name"] = geojson_path.stem
    kwargs["metadata"]["source_path"] = os.fspath(geojson_path)
    return [(shapes_data, kwargs, "shapes")]


def _read_bioimage(path: Path) -> List[LayerDataTuple]:
    import pixelogy

    img = pixelogy.io.read(path)
    data = img.data  # (T, C, Z, Y, X)
    t_len, c_len, z_len, _, _ = img.shape

    # Build physical scale matching squeezed axes
    voxel = img.voxel_size_um  # (dx, dy, dz) or None
    dx, dy, dz = voxel if voxel is not None else (1.0, 1.0, 1.0)
    dt = float(img.calibration.get("time_increment_s") or 1.0)

    # Drop singleton T and Z axes for ergonomic napari viewing while preserving multi-channel structure
    keep_axes: List[Tuple[str, int, float]] = []
    if t_len > 1:
        keep_axes.append(("T", 0, dt))
    if c_len > 1:
        keep_axes.append(("C", 1, 1.0))
    if z_len > 1:
        keep_axes.append(("Z", 2, dz))
    keep_axes.append(("Y", 3, dy))
    keep_axes.append(("X", 4, dx))

    squeeze_indices = tuple(i for i in range(5) if i not in {ax[1] for ax in keep_axes})
    view = np.squeeze(data, axis=squeeze_indices) if squeeze_indices else data
    axis_names = [ax[0] for ax in keep_axes]

    common_meta: Dict[str, Any] = {
        "pixelogy_format": img.format,
        "pixelogy_axes": "".join(axis_names),
        "sha256": img.sha256,
        "blake3": img.blake3,
        "um_per_px": img.um_per_px,
        "voxel_size_um": img.voxel_size_um,
        "calibration": img.calibration,
        "effective_bit_depth": img.effective_bit_depth,
        "source_path": os.fspath(path),
        "metadata": img.metadata,
    }

    if "C" in axis_names:
        c_axis = axis_names.index("C")
        scale = tuple(ax[2] for ax in keep_axes if ax[0] != "C")
        ch_names = [
            str(ch.get("name") or f"{path.stem}_ch{i}")
            for i, ch in enumerate(img.channels[:c_len])
        ]
        while len(ch_names) < c_len:
            ch_names.append(f"{path.stem}_ch{len(ch_names)}")
        add_kwargs: Dict[str, Any] = {
            "name": ch_names,
            "channel_axis": c_axis,
            "scale": scale,
            "metadata": common_meta,
        }
        return [(view, add_kwargs, "image")]

    scale = tuple(ax[2] for ax in keep_axes)
    add_kwargs = {
        "name": img.name or path.stem,
        "scale": scale,
        "metadata": common_meta,
    }
    return [(view, add_kwargs, "image")]


def reader_function(path: PathOrPaths) -> List[LayerDataTuple]:
    """Decode one or more bio-imaging paths via Pixelogy into napari `LayerDataTuple`s."""
    paths = [path] if isinstance(path, (str, os.PathLike)) else list(path)
    layers: List[LayerDataTuple] = []

    for raw_p in paths:
        p = Path(raw_p)
        if p.is_dir() and (p / "study.json").is_file():
            layers.extend(_read_study_bundle(p))
        elif p.suffix.lower() == ".geojson":
            layers.extend(_read_geojson(p))
        else:
            layers.extend(_read_bioimage(p))

    return layers
