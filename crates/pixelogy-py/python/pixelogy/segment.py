"""Deterministic 2D & 3D cell/nuclei segmentation and morphometric tables (`pixelogy.segment`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import _pixelogy_native
from .io import PathLike, PixelogyImage, read as read_image

_MODES_3D = {"objects_3d", "nuclei_3d", "watershed_3d", "3d"}


class SegmentationResult:
    """Segmentation label mask + deterministic per-object morphometrics.

    Supports both attribute access (`result.labels`, `result.metrics`, `result.to_dataframe()`)
    and tuple unpacking (`labels, metrics = pixelogy.segment(...)`).
    """

    def __init__(
        self,
        labels: np.ndarray,
        metrics: List[Dict[str, Any]],
        meta: Dict[str, Any],
    ) -> None:
        self.labels: np.ndarray = labels
        self.metrics: List[Dict[str, Any]] = metrics
        self._meta: Dict[str, Any] = dict(meta)

    @property
    def object_count(self) -> int:
        return int(self._meta.get("object_count", len(self.metrics)))

    @property
    def mode(self) -> str:
        return str(self._meta.get("mode", "nuclei_classical"))

    @property
    def labels_sha256(self) -> str:
        return str(self._meta.get("labels_sha256", ""))

    @property
    def um_per_px(self) -> Optional[float]:
        v = self._meta.get("um_per_px")
        return float(v) if v is not None else None

    @property
    def voxel_size_um(self) -> Optional[Tuple[float, float, float]]:
        v = self._meta.get("voxel_size_um")
        if v is None:
            return None
        return (float(v[0]), float(v[1]), float(v[2]))

    @property
    def threshold_used(self) -> Optional[float]:
        v = self._meta.get("threshold_used")
        return float(v) if v is not None else None

    @property
    def metrics_dict(self) -> Dict[str, List[Any]]:
        """Columnar representation suitable for Arrow, Polars, or Pandas construction."""
        if not self.metrics:
            return {}
        keys = list(self.metrics[0].keys())
        return {k: [row.get(k) for row in self.metrics] for k in keys}

    def to_records(self) -> List[Dict[str, Any]]:
        """Return a copy of the row-oriented metrics list of dicts."""
        return [dict(row) for row in self.metrics]

    def to_dict(self) -> Dict[str, List[Any]]:
        """Return columnar dictionary of cell metrics."""
        return self.metrics_dict

    def to_arrow(self) -> Any:
        """Convert cell metrics to a `pyarrow.Table`."""
        import pyarrow as pa

        cols = self.metrics_dict
        if not cols:
            return pa.table({})
        return pa.Table.from_pydict(cols)

    def to_polars(self) -> Any:
        """Convert cell metrics to a `polars.DataFrame`."""
        import polars as pl

        return pl.DataFrame(self.metrics)

    def to_dataframe(self, backend: str = "auto") -> Any:
        """Convert cell metrics to a DataFrame/Table (`pandas`, `polars`, `pyarrow`, or `dict`).

        With `backend="auto"` (default), tries `pandas.DataFrame`, then `polars.DataFrame`,
        then `pyarrow.Table`, and falls back to a columnar `dict[str, list]` if none are installed.
        """
        b = backend.strip().lower()
        if b == "pandas":
            import pandas as pd

            return pd.DataFrame(self.metrics)
        if b == "polars":
            return self.to_polars()
        if b in ("arrow", "pyarrow"):
            return self.to_arrow()
        if b == "dict":
            return self.metrics_dict
        if b != "auto":
            raise ValueError(
                f"Unsupported dataframe backend {backend!r} "
                "(expected: 'auto', 'pandas', 'polars', 'pyarrow', 'dict')"
            )

        try:
            import pandas as pd

            return pd.DataFrame(self.metrics)
        except ImportError:
            pass
        try:
            return self.to_polars()
        except ImportError:
            pass
        try:
            return self.to_arrow()
        except ImportError:
            pass
        return self.metrics_dict

    def __iter__(self) -> Iterator[Any]:
        yield self.labels
        yield self.metrics

    def __len__(self) -> int:
        return self.object_count

    def __repr__(self) -> str:
        return (
            f"SegmentationResult(mode={self.mode!r}, shape={self.labels.shape}, "
            f"object_count={self.object_count}, labels_sha256={self.labels_sha256[:12]}...)"
        )


def segment(
    image_or_array: Union[PixelogyImage, np.ndarray, PathLike],
    mode: str = "nuclei_classical",
    *,
    threshold_method: str = "otsu",
    manual_threshold: Optional[float] = None,
    h_maxima_h: float = 1.5,
    edt_smooth_sigma: float = 1.0,
    min_area_px: int = 12,
    ring_gap_px: float = 0.0,
    ring_width_px: float = 5.0,
    um_per_px: Optional[float] = None,
    voxel_size_um: Optional[Sequence[float]] = None,
    use_watershed: bool = True,
    h_maxima_h_um: float = 1.0,
    edt_smooth_sigma_vox: float = 0.75,
    min_voxel_count: int = 8,
    pre_smooth_sigma_vox: float = 0.0,
    channel: int = 0,
    z_index: int = 0,
    t_index: int = 0,
) -> SegmentationResult:
    """Segment nuclei, cytoplasmic rings, or 3D objects in pure Rust.

    Parameters
    ----------
    image_or_array:
        A `PixelogyImage`, a 2D/3D/5D NumPy array, or a file path.
    mode:
        One of `"nuclei_classical"` (default 2D watershed), `"cytoplasm_rings"`,
        `"threshold_cc"`, or `"objects_3d"` (3D EDT watershed + MorphoLibJ morphometry).
    """
    inferred_um_per_px = um_per_px
    inferred_voxel_um = tuple(float(x) for x in voxel_size_um) if voxel_size_um is not None else None

    if isinstance(image_or_array, (str, os.PathLike)):
        img = read_image(image_or_array)
    elif isinstance(image_or_array, PixelogyImage):
        img = image_or_array
    else:
        img = None

    if img is not None:
        if inferred_um_per_px is None:
            inferred_um_per_px = img.um_per_px
        if inferred_voxel_um is None and img.voxel_size_um is not None:
            inferred_voxel_um = img.voxel_size_um
        arr = img.data
    else:
        arr = np.asarray(image_or_array)

    mode_norm = mode.strip().lower()
    want_3d = mode_norm in _MODES_3D

    if want_3d:
        if arr.ndim == 5:
            vol = arr[t_index, channel]
        elif arr.ndim == 4:
            vol = arr[channel]
        elif arr.ndim == 3:
            vol = arr
        elif arr.ndim == 2:
            vol = arr[np.newaxis, :, :]
        else:
            raise ValueError(f"Expected 2D-5D array for 3D segmentation, got shape {arr.shape}")

        vol_f64 = np.ascontiguousarray(vol, dtype=np.float64)
        vs = list(inferred_voxel_um) if inferred_voxel_um is not None else [1.0, 1.0, 1.0]
        labels, meta_json = _pixelogy_native.segment_3d(
            vol_f64,
            vs,
            threshold_method,
            manual_threshold,
            bool(use_watershed),
            float(h_maxima_h_um),
            float(edt_smooth_sigma_vox),
            int(min_voxel_count),
            float(pre_smooth_sigma_vox),
        )
        meta = json.loads(meta_json)
        metrics = list(meta.pop("metrics", []))
        return SegmentationResult(labels=labels, metrics=metrics, meta=meta)

    # 2D path
    if arr.ndim == 5:
        plane = arr[t_index, channel, z_index]
    elif arr.ndim == 4:
        plane = arr[channel, z_index]
    elif arr.ndim == 3:
        plane = arr[z_index]
    elif arr.ndim == 2:
        plane = arr
    else:
        raise ValueError(f"Expected 2D-5D array for 2D segmentation, got shape {arr.shape}")

    plane_f64 = np.ascontiguousarray(plane, dtype=np.float64)
    labels, meta_json = _pixelogy_native.segment_2d(
        plane_f64,
        mode_norm,
        threshold_method,
        manual_threshold,
        float(h_maxima_h),
        float(edt_smooth_sigma),
        int(min_area_px),
        float(ring_gap_px),
        float(ring_width_px),
        inferred_um_per_px,
    )
    meta = json.loads(meta_json)
    metrics = list(meta.pop("metrics", []))
    return SegmentationResult(labels=labels, metrics=metrics, meta=meta)
