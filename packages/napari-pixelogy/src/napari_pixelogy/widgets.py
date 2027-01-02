"""napari npe2 compute & workflow widgets backed by Pixelogy's pure-Rust engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .qupath_bridge import export_study_to_qupath_geojson, import_qupath_geojson_to_study

LayerDataTuple = Tuple[Any, Dict[str, Any], str]


def _extract_layer_data_and_meta(layer_or_data: Any) -> Tuple[np.ndarray, str, Dict[str, Any]]:
    if hasattr(layer_or_data, "data"):
        data = np.asarray(layer_or_data.data)
        name = str(getattr(layer_or_data, "name", "image"))
        meta = dict(getattr(layer_or_data, "metadata", {}) or {})
        return data, name, meta
    return np.asarray(layer_or_data), "image", {}


def run_segmentation_widget(
    image: Any,
    mode: str = "nuclei_classical",
    threshold_method: str = "otsu",
    h_maxima_h: float = 1.5,
    min_area_px: int = 12,
    um_per_px: Optional[float] = None,
) -> LayerDataTuple:
    """Run Pixelogy segmentation on a napari Image layer or NumPy array and return a Labels layer tuple."""
    import pixelogy

    arr, name, meta = _extract_layer_data_and_meta(image)
    px_um = um_per_px if um_per_px is not None else meta.get("um_per_px")
    voxel_um = meta.get("voxel_size_um")

    res = pixelogy.segment(
        arr,
        mode=mode,
        threshold_method=threshold_method,
        h_maxima_h=h_maxima_h,
        min_area_px=min_area_px,
        um_per_px=px_um,
        voxel_size_um=voxel_um,
    )
    add_kwargs: Dict[str, Any] = {
        "name": f"{name}_{mode}_labels",
        "metadata": {
            "pixelogy_mode": res.mode,
            "object_count": res.object_count,
            "labels_sha256": res.labels_sha256,
            "metrics": res.metrics,
        },
    }
    return (res.labels, add_kwargs, "labels")


def run_deconv3d_widget(
    volume: Any,
    iterations: int = 10,
    sigma_xy: float = 1.2,
    sigma_z: float = 2.0,
    tv_lambda: float = 0.0,
    boundary: str = "reflective",
    psf: Optional[np.ndarray] = None,
) -> LayerDataTuple:
    """Run pure-Rust 3D FFT Richardson–Lucy deconvolution and return a napari Image layer tuple."""
    import pixelogy

    arr, name, meta = _extract_layer_data_and_meta(volume)
    voxel_um = meta.get("voxel_size_um")
    res = pixelogy.deconv3d(
        arr,
        psf=psf,
        iterations=iterations,
        sigma_xy=sigma_xy,
        sigma_z=sigma_z,
        tv_lambda=tv_lambda,
        boundary=boundary,
        voxel_size_um=voxel_um,
    )
    add_kwargs: Dict[str, Any] = {
        "name": f"{name}_deconv_rl{iterations}",
        "metadata": {
            "iterations_run": res.iterations_run,
            "sharpening_ratio": res.sharpening_ratio,
            "flux_relative_error": res.flux_relative_error,
            "flux_input": res.flux_input,
            "flux_output": res.flux_output,
        },
    }
    return (res.restored, add_kwargs, "image")


def run_forensics_widget(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
    min_ncc: float = 0.92,
    check_splice_seams: bool = True,
    check_intra_panel: bool = True,
) -> Dict[str, Any]:
    """Run Pixelogy's local manuscript duplication & blot-splice forensics scanner."""
    import pixelogy

    report = pixelogy.scan_manuscript(
        paths,
        min_ncc=min_ncc,
        check_splice_seams=check_splice_seams,
        check_intra_panel=check_intra_panel,
    )
    return report.to_dict()


def run_qupath_bridge_widget(
    direction: str,
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    source_image_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convert between QuPath `.geojson` and Pixelogy `.pixelogy-study` bundles."""
    d = direction.strip().lower()
    if d in ("geojson_to_study", "import", "to_study"):
        return import_qupath_geojson_to_study(
            input_path,
            output_path,
            source_image_path=source_image_path,
        )
    if d in ("study_to_geojson", "export", "to_geojson"):
        return export_study_to_qupath_geojson(input_path, output_path)
    raise ValueError(
        f"Unsupported QuPath bridge direction {direction!r} "
        "(expected: 'geojson_to_study' or 'study_to_geojson')"
    )


def run_open_studio_widget(
    image_or_path: Any,
    output_path: Optional[Union[str, Path]] = None,
    format: str = "study",
    launch: bool = True,
) -> Any:
    """Export a napari layer or file into `.pixelogy-study` / TIFF and open Pixelogy Studio."""
    import pixelogy

    if isinstance(image_or_path, (str, Path)):
        target: Any = image_or_path
        title = Path(image_or_path).name
    else:
        arr, title, _ = _extract_layer_data_and_meta(image_or_path)
        target = arr

    return pixelogy.open_studio(
        target,
        output_path=output_path,
        format=format,
        title=title,
        launch=launch,
    )


def _wrap_magicgui(fn: Any, **factory_kwargs: Any) -> Any:
    """Wrap a widget callable with `magicgui` when available; otherwise return the callable itself."""
    try:
        from magicgui import magicgui

        return magicgui(fn, **factory_kwargs)
    except ImportError:
        return fn


def make_segment_widget() -> Any:
    """npe2 widget factory for Pixelogy 2D/3D segmentation."""
    return _wrap_magicgui(
        run_segmentation_widget,
        call_button="Run Pixelogy Segmentation",
    )


def make_deconv_widget() -> Any:
    """npe2 widget factory for Pixelogy 3D FFT Richardson–Lucy deconvolution."""
    return _wrap_magicgui(
        run_deconv3d_widget,
        call_button="Run 3D RL Deconvolution",
    )


def make_forensics_widget() -> Any:
    """npe2 widget factory for Pixelogy local manuscript forensics scanner."""
    return _wrap_magicgui(
        run_forensics_widget,
        call_button="Scan Manuscript Panels",
    )


def make_qupath_bridge_widget() -> Any:
    """npe2 widget factory for QuPath `.geojson` <-> `.pixelogy-study` bridge."""
    return _wrap_magicgui(
        run_qupath_bridge_widget,
        call_button="Convert QuPath <-> Pixelogy Study",
    )


def make_open_studio_widget() -> Any:
    """npe2 widget factory for launching Pixelogy Desktop / Web Studio."""
    return _wrap_magicgui(
        run_open_studio_widget,
        call_button="Open in Pixelogy Studio",
    )
