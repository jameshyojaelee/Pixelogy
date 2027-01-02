"""Pure-Rust 3D FFT Richardson–Lucy deconvolution (`pixelogy.deconv3d`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import _pixelogy_native
from .io import PixelogyImage


class DeconvResult:
    """Output of `pixelogy.deconv3d()` containing the restored NumPy volume and flux diagnostics."""

    def __init__(self, restored: np.ndarray, meta: Dict[str, Any]) -> None:
        self.restored: np.ndarray = restored
        self._meta: Dict[str, Any] = dict(meta)

    @property
    def data(self) -> np.ndarray:
        return self.restored

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(int(x) for x in self.restored.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.restored.dtype

    @property
    def iterations_run(self) -> int:
        return int(self._meta.get("iterations_run", 0))

    @property
    def flux_input(self) -> float:
        return float(self._meta.get("flux_input", 0.0))

    @property
    def flux_output(self) -> float:
        return float(self._meta.get("flux_output", 0.0))

    @property
    def flux_relative_error(self) -> float:
        return float(self._meta.get("flux_relative_error", 0.0))

    @property
    def initial_peak(self) -> float:
        return float(self._meta.get("initial_peak", 0.0))

    @property
    def final_peak(self) -> float:
        return float(self._meta.get("final_peak", 0.0))

    @property
    def sharpening_ratio(self) -> float:
        return float(self._meta.get("sharpening_ratio", 1.0))

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._meta.get("history", []))

    def to_metadata_dict(self) -> Dict[str, Any]:
        return dict(self._meta)

    def __array__(self, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray:
        arr = self.restored
        if dtype is not None:
            arr = arr.astype(dtype, copy=False if copy is None else bool(copy))
        elif copy:
            arr = arr.copy()
        return arr

    def __repr__(self) -> str:
        return (
            f"DeconvResult(shape={self.shape}, iterations_run={self.iterations_run}, "
            f"sharpening_ratio={self.sharpening_ratio:.3f}, "
            f"flux_relative_error={self.flux_relative_error:.2e})"
        )


def generate_psf_3d(
    shape: Tuple[int, int, int],
    *,
    sigma_xy: float = 1.2,
    sigma_z: float = 2.0,
) -> np.ndarray:
    """Generate a unit-sum 3D Gaussian PSF `(Z, Y, X)` in pure Rust."""
    size_z, size_y, size_x = int(shape[0]), int(shape[1]), int(shape[2])
    return _pixelogy_native.generate_gaussian_psf_3d_py(
        size_z, size_y, size_x, float(sigma_xy), float(sigma_z)
    )


def deconv3d(
    volume: Union[np.ndarray, PixelogyImage],
    psf: Union[np.ndarray, str, None] = None,
    iterations: int = 10,
    *,
    tv_lambda: float = 0.0,
    tv_eps: float = 1e-6,
    epsilon: float = 1e-12,
    boundary: str = "reflective",
    voxel_size_um: Optional[Sequence[float]] = None,
    stop_rel_tol: float = 0.0,
    sigma_xy: float = 1.2,
    sigma_z: float = 2.0,
    channel: int = 0,
    t_index: int = 0,
) -> DeconvResult:
    """Run pure-Rust 3D FFT Richardson–Lucy deconvolution (with optional TV regularization).

    Parameters
    ----------
    volume:
        3D `(Z, Y, X)` or 2D `(Y, X)` NumPy array, or a `PixelogyImage`.
    psf:
        3D `(pZ, pY, pX)` or 2D `(pY, pX)` NumPy PSF array, or `None` / `"gaussian"` to
        generate a unit-sum Gaussian PSF using `(sigma_xy, sigma_z)`.
    iterations:
        Number of Richardson–Lucy iterations (default `10`).
    """
    inferred_voxel = (
        [float(x) for x in voxel_size_um] if voxel_size_um is not None else None
    )

    if isinstance(volume, PixelogyImage):
        if inferred_voxel is None and volume.voxel_size_um is not None:
            inferred_voxel = list(volume.voxel_size_um)
        arr = volume.volume(t=t_index, c=channel)
    else:
        arr = np.asarray(volume)
        if arr.ndim == 5:
            arr = arr[t_index, channel]
        elif arr.ndim == 4:
            arr = arr[channel]

    was_2d = arr.ndim == 2
    if was_2d:
        vol_3d = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        vol_3d = arr
    else:
        raise ValueError(f"deconv3d expects 2D or 3D volume, got shape {arr.shape}")

    vol_f64 = np.ascontiguousarray(vol_3d, dtype=np.float64)

    if psf is None or (isinstance(psf, str) and psf.strip().lower() == "gaussian"):
        pz = 1 if was_2d else min(vol_f64.shape[0], max(3, int(round(sigma_z * 4)) | 1))
        py = min(vol_f64.shape[1], max(3, int(round(sigma_xy * 4)) | 1))
        px = min(vol_f64.shape[2], max(3, int(round(sigma_xy * 4)) | 1))
        psf_f64 = generate_psf_3d((pz, py, px), sigma_xy=sigma_xy, sigma_z=sigma_z)
    else:
        psf_arr = np.asarray(psf, dtype=np.float64)
        if psf_arr.ndim == 2:
            psf_arr = psf_arr[np.newaxis, :, :]
        elif psf_arr.ndim != 3:
            raise ValueError(f"psf must be 2D or 3D array, got shape {psf_arr.shape}")
        psf_f64 = np.ascontiguousarray(psf_arr, dtype=np.float64)

    vs = inferred_voxel if inferred_voxel is not None else [1.0, 1.0, 1.0]
    restored_3d, meta_json = _pixelogy_native.deconv_3d(
        vol_f64,
        psf_f64,
        int(iterations),
        float(tv_lambda),
        float(tv_eps),
        float(epsilon),
        str(boundary),
        vs,
        float(stop_rel_tol),
    )
    restored = restored_3d[0] if was_2d else restored_3d
    return DeconvResult(restored=restored, meta=json.loads(meta_json))
