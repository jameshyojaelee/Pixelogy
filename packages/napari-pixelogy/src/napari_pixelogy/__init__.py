"""Official lightweight napari plugin for Pixelogy (36-format zero-JVM reader, widgets, QuPath bridge)."""

from __future__ import annotations

from .qupath_bridge import (
    STUDY_SCHEMA_VERSION,
    export_study_to_qupath_geojson,
    import_qupath_geojson_to_study,
    napari_shapes_to_qupath_geojson,
    qupath_geojson_to_napari_shapes,
    qupath_geojson_to_study_rois,
    study_rois_to_qupath_geojson,
)
from .reader import SUPPORTED_EXTENSIONS, napari_get_reader, reader_function
from .widgets import (
    make_deconv_widget,
    make_forensics_widget,
    make_open_studio_widget,
    make_qupath_bridge_widget,
    make_segment_widget,
    run_deconv3d_widget,
    run_forensics_widget,
    run_open_studio_widget,
    run_qupath_bridge_widget,
    run_segmentation_widget,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "STUDY_SCHEMA_VERSION",
    "SUPPORTED_EXTENSIONS",
    "napari_get_reader",
    "reader_function",
    "make_segment_widget",
    "make_deconv_widget",
    "make_forensics_widget",
    "make_qupath_bridge_widget",
    "make_open_studio_widget",
    "run_segmentation_widget",
    "run_deconv3d_widget",
    "run_forensics_widget",
    "run_qupath_bridge_widget",
    "run_open_studio_widget",
    "qupath_geojson_to_study_rois",
    "study_rois_to_qupath_geojson",
    "import_qupath_geojson_to_study",
    "export_study_to_qupath_geojson",
    "qupath_geojson_to_napari_shapes",
    "napari_shapes_to_qupath_geojson",
]
