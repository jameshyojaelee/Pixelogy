"""Zero-JVM, pure-Rust bio-imaging I/O for Python & NumPy (`pixelogy.io`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _pixelogy_native

PathLike = Union[str, os.PathLike[str]]


class SniffMetadata(dict):
    """Structured format, dimension, and calibration metadata returned by `pixelogy.io.sniff()`."""

    @property
    def path(self) -> str:
        return str(self.get("path", ""))

    @property
    def format(self) -> str:
        return str(self.get("format", "unknown"))

    @property
    def tier(self) -> str:
        return str(self.get("tier", "unknown"))

    @property
    def description(self) -> str:
        return str(self.get("description", ""))

    @property
    def requires_external_bridge(self) -> bool:
        return bool(self.get("requires_external_bridge", False))

    @property
    def bridge_recommendation(self) -> Optional[str]:
        return self.get("bridge_recommendation")

    @property
    def dimensions(self) -> Optional[Dict[str, Any]]:
        return self.get("dimensions")

    @property
    def calibration(self) -> Optional[Dict[str, Any]]:
        return self.get("calibration")

    @property
    def um_per_px(self) -> Optional[float]:
        cal = self.calibration
        return cal.get("um_per_px") if isinstance(cal, dict) else None

    @property
    def voxel_size_um(self) -> Optional[Tuple[float, float, float]]:
        cal = self.calibration
        if isinstance(cal, dict) and cal.get("voxel_size_um") is not None:
            v = cal["voxel_size_um"]
            return (float(v[0]), float(v[1]), float(v[2]))
        return None

    @property
    def dtype(self) -> Optional[str]:
        return self.get("dtype")

    @property
    def effective_bit_depth(self) -> Optional[int]:
        return self.get("effective_bit_depth")

    @property
    def channels(self) -> List[Dict[str, Any]]:
        return list(self.get("channels", []))

    @property
    def pyramid_levels(self) -> List[Dict[str, Any]]:
        return list(self.get("pyramid_levels", []))

    @property
    def metadata(self) -> Dict[str, str]:
        return dict(self.get("metadata", {}))

    def to_dict(self) -> Dict[str, Any]:
        return dict(self)


class PixelogyImage:
    """Decoded bio-imaging container with contiguous `(T, C, Z, Y, X)` NumPy array,
    physical calibration (`um_per_px`, `voxel_size_um`), and raw cryptographic digests
    (`sha256`, `blake3`).
    """

    def __init__(self, data: np.ndarray, meta: Dict[str, Any]) -> None:
        self._data: np.ndarray = np.ascontiguousarray(data)
        self._meta: Dict[str, Any] = dict(meta)

    @property
    def data(self) -> np.ndarray:
        """Contiguous 5D NumPy array of shape `(T, C, Z, Y, X)`."""
        return self._data

    @property
    def array(self) -> np.ndarray:
        """Alias for `.data`."""
        return self._data

    def __array__(self, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray:
        arr = self._data
        if dtype is not None:
            arr = arr.astype(dtype, copy=False if copy is None else bool(copy))
        elif copy:
            arr = arr.copy()
        return arr

    @property
    def shape(self) -> Tuple[int, int, int, int, int]:
        s = self._data.shape
        return (int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4]))

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    @property
    def axes(self) -> str:
        return str(self._meta.get("axes", "TCZYX"))

    @property
    def format(self) -> str:
        return str(self._meta.get("format", "unknown"))

    @property
    def name(self) -> str:
        return str(self._meta.get("name", ""))

    @property
    def path(self) -> str:
        return str(self._meta.get("path", ""))

    @property
    def dimension_order(self) -> str:
        return str(self._meta.get("dimension_order", "XYCZT"))

    @property
    def source_pixel_type(self) -> str:
        return str(self._meta.get("source_pixel_type", ""))

    @property
    def effective_bit_depth(self) -> int:
        return int(self._meta.get("effective_bit_depth", 8))

    @property
    def calibration(self) -> Dict[str, Any]:
        return dict(self._meta.get("calibration", {}))

    @property
    def um_per_px(self) -> Optional[float]:
        val = self._meta.get("um_per_px")
        return float(val) if val is not None else None

    @property
    def voxel_size_um(self) -> Optional[Tuple[float, float, float]]:
        """Physical voxel spacing `(dx_um, dy_um, dz_um)` in micrometers."""
        v = self._meta.get("voxel_size_um")
        if v is None:
            return None
        return (float(v[0]), float(v[1]), float(v[2]))

    @property
    def scale_zyx_um(self) -> Optional[Tuple[float, float, float]]:
        """Physical voxel spacing in `(dz_um, dy_um, dx_um)` order (napari convention)."""
        v = self.voxel_size_um
        if v is None:
            return None
        return (v[2], v[1], v[0])

    @property
    def sha256(self) -> str:
        """Canonical raw pixel + calibration SHA-256 hex digest."""
        return str(self._meta.get("sha256", ""))

    @property
    def blake3(self) -> str:
        """Canonical raw pixel + calibration BLAKE3 hex digest."""
        return str(self._meta.get("blake3", ""))

    @property
    def provenance(self) -> Dict[str, Any]:
        return dict(self._meta.get("provenance", {}))

    @property
    def channels(self) -> List[Dict[str, Any]]:
        return list(self._meta.get("channels", []))

    @property
    def pyramid_levels(self) -> List[Dict[str, Any]]:
        return list(self._meta.get("pyramid_levels", []))

    @property
    def linearization_applied(self) -> Optional[str]:
        return self._meta.get("linearization_applied")

    @property
    def metadata(self) -> Dict[str, str]:
        return dict(self._meta.get("metadata", {}))

    @property
    def embedded_roi_count(self) -> int:
        return int(self._meta.get("embedded_roi_count", 0))

    def plane(self, t: int = 0, c: int = 0, z: int = 0) -> np.ndarray:
        """Return a zero-copy 2D `(Y, X)` NumPy view at `(t, c, z)`."""
        return self._data[t, c, z]

    def volume(self, t: int = 0, c: int = 0) -> np.ndarray:
        """Return a zero-copy 3D `(Z, Y, X)` NumPy view at `(t, c)`."""
        return self._data[t, c]

    def to_metadata_dict(self) -> Dict[str, Any]:
        return dict(self._meta)

    def __repr__(self) -> str:
        return (
            f"PixelogyImage(format={self.format!r}, shape={self.shape}, "
            f"dtype={self.dtype}, um_per_px={self.um_per_px}, "
            f"sha256={self.sha256[:12]}...)"
        )


class PyramidHandle:
    """Multi-resolution whole-slide / pyramidal tile handle backed by pure-Rust `pixelogy-codecs`."""

    def __init__(self, path: PathLike) -> None:
        self._path = Path(path)
        self._levels_cache: Optional[List[Dict[str, Any]]] = None
        # Validate eagerly on open so bad paths fail immediately.
        self._levels_cache = json.loads(
            _pixelogy_native.inspect_pyramid_json(os.fspath(self._path))
        )

    @property
    def path(self) -> Path:
        return self._path

    def levels(self) -> List[Dict[str, Any]]:
        """Return list of pyramid resolution level descriptors."""
        if self._levels_cache is None:
            self._levels_cache = json.loads(
                _pixelogy_native.inspect_pyramid_json(os.fspath(self._path))
            )
        return [dict(lvl) for lvl in self._levels_cache]

    @property
    def num_levels(self) -> int:
        return len(self.levels())

    def __len__(self) -> int:
        return self.num_levels

    def read_tile(
        self, level: int, tx: int, ty: int, tile_size: int = 512
    ) -> np.ndarray:
        """Read a single tile at `(level, tx, ty)` with bounded `tile_size` as a NumPy array."""
        arr, _ = self.read_tile_with_meta(level, tx, ty, tile_size=tile_size)
        return arr

    def read_tile_with_meta(
        self, level: int, tx: int, ty: int, tile_size: int = 512
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read a single tile and return `(numpy_array, tile_metadata_dict)`."""
        arr, meta_json = _pixelogy_native.read_pyramid_tile(
            os.fspath(self._path),
            int(level),
            int(tx),
            int(ty),
            int(tile_size),
        )
        return arr, json.loads(meta_json)

    def close(self) -> None:
        """No-op handle cleanup (file handles are opened per bounded seek)."""

    def __enter__(self) -> "PyramidHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"PyramidHandle(path={str(self._path)!r}, levels={self.num_levels})"


def supported_formats() -> List[str]:
    """Return all 36 bio-imaging format identifiers supported without a JVM."""
    return list(_pixelogy_native.supported_formats())


def sniff(path: PathLike, *, inspect_metadata: bool = True) -> SniffMetadata:
    """Sniff bio-imaging format, dimensions, and physical calibration metadata (36 formats, 0 JVM)."""
    raw = _pixelogy_native.sniff_path_json(os.fspath(path), bool(inspect_metadata))
    return SniffMetadata(json.loads(raw))


def read(path: PathLike) -> PixelogyImage:
    """Decode a bio-imaging file or OME-Zarr store into a `PixelogyImage` with `(T, C, Z, Y, X)` NumPy array."""
    arr, meta_json = _pixelogy_native.read_image(os.fspath(path))
    return PixelogyImage(arr, json.loads(meta_json))


def open_pyramid(path: PathLike) -> PyramidHandle:
    """Open a multi-resolution pyramidal image handle (`levels()`, `read_tile(...)`)."""
    return PyramidHandle(path)


def write_tiff(
    path: PathLike,
    array: Union[np.ndarray, PixelogyImage],
    *,
    description: Optional[str] = None,
) -> Path:
    """Write a 2D `(H, W)` or 3D `(H, W, S)` NumPy array to a TIFF file using pure-Rust `pixelogy-codecs`."""
    arr = array.plane(0, 0, 0) if isinstance(array, PixelogyImage) else np.asarray(array)
    if arr.ndim == 5:
        arr = arr[0, 0, 0]
    elif arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.ascontiguousarray(arr)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if arr.dtype == np.uint8:
        _pixelogy_native.write_tiff_u8(os.fspath(out_path), arr, description)
    elif arr.dtype == np.uint16:
        _pixelogy_native.write_tiff_u16(os.fspath(out_path), arr, description)
    else:
        _pixelogy_native.write_tiff_f32(
            os.fspath(out_path), arr.astype(np.float32, copy=False), description
        )
    return out_path
