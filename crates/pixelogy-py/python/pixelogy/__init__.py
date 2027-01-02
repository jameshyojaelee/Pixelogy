"""Pixelogy Python bindings — zero-JVM bio-imaging I/O, segmentation, 3D deconvolution, and forensics."""

from __future__ import annotations

from . import _pixelogy_native
from . import io
from .deconv import DeconvResult, deconv3d, generate_psf_3d
from .forensics import ManuscriptScanReport, scan_manuscript
from .io import PixelogyImage, PyramidHandle, SniffMetadata, open_pyramid, read, sniff, supported_formats, write_tiff
from .segment import SegmentationResult, segment
from .studio import StudioLaunchResult, open_studio

__version__: str = _pixelogy_native.__version__

__all__ = [
    "__version__",
    "_pixelogy_native",
    "io",
    "sniff",
    "read",
    "open_pyramid",
    "supported_formats",
    "write_tiff",
    "PixelogyImage",
    "PyramidHandle",
    "SniffMetadata",
    "segment",
    "SegmentationResult",
    "deconv3d",
    "generate_psf_3d",
    "DeconvResult",
    "scan_manuscript",
    "ManuscriptScanReport",
    "open_studio",
    "StudioLaunchResult",
]
