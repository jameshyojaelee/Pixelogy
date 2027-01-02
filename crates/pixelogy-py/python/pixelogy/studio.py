"""Launch Pixelogy Desktop or Web Studio cleanly from Python (`pixelogy.open_studio`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from . import _pixelogy_native
from .io import PathLike, PixelogyImage, write_tiff

DEFAULT_WEB_STUDIO_URL = "https://studio.pixelogy.dev"


@dataclass
class StudioLaunchResult:
    """Result returned by `pixelogy.open_studio()`."""

    artifact_path: Path
    artifact_kind: str
    launch_mode: str
    command: Optional[List[str]]
    url: Optional[str]
    launched: bool
    study_manifest: Optional[Dict[str, Any]] = None


def _safe_study_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        cleaned = "pixelogy_session"
    return cleaned[:100]


def _find_desktop_binary() -> Optional[str]:
    env_bin = os.environ.get("PIXELOLOGY_DESKTOP_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for candidate in ("pixelogy-desktop", "Pixelogy", "pixelogy"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _has_gui_display() -> bool:
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def open_studio(
    path_or_array: Union[PathLike, PixelogyImage, np.ndarray],
    *,
    output_path: Optional[PathLike] = None,
    format: str = "auto",
    title: Optional[str] = None,
    study_id: Optional[str] = None,
    mask: Optional[np.ndarray] = None,
    studio_url: Optional[str] = None,
    mode: str = "auto",
    launch: bool = True,
) -> StudioLaunchResult:
    """Package a path, `PixelogyImage`, or NumPy array and open it in Pixelogy Desktop / Web Studio.

    Parameters
    ----------
    path_or_array:
        Existing file/`.pixelogy-study` path, `PixelogyImage`, or NumPy array.
    output_path:
        Optional destination path for the generated `.pixelogy-study` bundle or `.tif` file.
        When omitted for arrays, a clean temporary directory is created.
    format:
        `"auto"` (default: preserves existing paths, creates `.pixelogy-study` for arrays/images),
        `"study"` (always creates a cryptographically sealed `.pixelogy-study` workspace), or
        `"tiff"` (writes a standalone TIFF).
    mode:
        `"auto"` (prefer Pixelogy Desktop binary, fall back to Web Studio), `"desktop"`, or `"web"`.
    launch:
        Set `False` (dry-run) to materialize the artifact without spawning a GUI or browser.
    """
    fmt = format.strip().lower()
    if fmt not in ("auto", "study", "tiff"):
        raise ValueError(f"Unsupported format {format!r} (expected: 'auto', 'study', 'tiff')")

    study_manifest: Optional[Dict[str, Any]] = None

    if isinstance(path_or_array, (str, os.PathLike)):
        src_path = Path(path_or_array).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Input path does not exist: {src_path}")

        if src_path.is_dir() and (src_path / "study.json").is_file():
            artifact_path = src_path
            artifact_kind = "study"
            study_manifest = json.loads((src_path / "study.json").read_text(encoding="utf-8"))
        elif fmt == "study" or (output_path is not None and str(output_path).endswith(".pixelogy-study")):
            bundle_dir = (
                Path(output_path)
                if output_path is not None
                else Path(tempfile.mkdtemp(prefix="pixelogy_studio_")) / f"{_safe_study_id(src_path.stem)}.pixelogy-study"
            )
            bundle_dir.mkdir(parents=True, exist_ok=True)
            sid = _safe_study_id(study_id or src_path.stem)
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            mask_u16 = (
                np.ascontiguousarray(mask.astype(np.uint16, copy=False))
                if mask is not None
                else None
            )
            manifest_json = _pixelogy_native.create_study_bundle(
                os.fspath(bundle_dir),
                sid,
                title or src_path.name,
                now_utc,
                os.fspath(src_path),
                mask_u16,
                "labels_0" if mask_u16 is not None else None,
                "Created by pixelogy.open_studio()",
            )
            study_manifest = json.loads(manifest_json)
            artifact_path = bundle_dir
            artifact_kind = "study"
        else:
            artifact_path = src_path
            artifact_kind = "source"
    else:
        # PixelogyImage or NumPy array
        arr = path_or_array.data if isinstance(path_or_array, PixelogyImage) else np.asarray(path_or_array)
        default_name = (
            path_or_array.name if isinstance(path_or_array, PixelogyImage) and path_or_array.name else "pixelogy_array"
        )
        want_tiff = fmt == "tiff" or (
            output_path is not None and Path(output_path).suffix.lower() in (".tif", ".tiff")
        )

        if want_tiff:
            tif_path = (
                Path(output_path)
                if output_path is not None
                else Path(tempfile.mkdtemp(prefix="pixelogy_studio_")) / f"{_safe_study_id(default_name)}.tif"
            )
            artifact_path = write_tiff(tif_path, arr, description="Exported by pixelogy.open_studio()")
            artifact_kind = "tiff"
        else:
            base_tmp = Path(tempfile.mkdtemp(prefix="pixelogy_studio_"))
            bundle_dir = (
                Path(output_path)
                if output_path is not None
                else base_tmp / f"{_safe_study_id(default_name)}.pixelogy-study"
            )
            bundle_dir.mkdir(parents=True, exist_ok=True)
            src_tif = bundle_dir.parent / f"{_safe_study_id(default_name)}_source.tif"
            write_tiff(src_tif, arr, description="Source image for Pixelogy Studio")
            sid = _safe_study_id(study_id or default_name)
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            mask_u16 = (
                np.ascontiguousarray(mask.astype(np.uint16, copy=False))
                if mask is not None
                else None
            )
            manifest_json = _pixelogy_native.create_study_bundle(
                os.fspath(bundle_dir),
                sid,
                title or default_name,
                now_utc,
                os.fspath(src_tif),
                mask_u16,
                "labels_0" if mask_u16 is not None else None,
                "Created by pixelogy.open_studio()",
            )
            study_manifest = json.loads(manifest_json)
            artifact_path = bundle_dir
            artifact_kind = "study"

    # Resolve launch target
    base_url = studio_url or os.environ.get("PIXELOLOGY_STUDIO_URL") or DEFAULT_WEB_STUDIO_URL
    encoded_target = urllib.parse.quote(os.fspath(artifact_path), safe="")
    web_url = f"{base_url.rstrip('/')}/?open={encoded_target}"
    desktop_bin = _find_desktop_binary()

    launch_mode = mode.strip().lower()
    if launch_mode not in ("auto", "desktop", "web"):
        raise ValueError(f"Unsupported launch mode {mode!r} (expected: 'auto', 'desktop', 'web')")

    if not launch:
        cmd = [desktop_bin, os.fspath(artifact_path)] if desktop_bin else None
        return StudioLaunchResult(
            artifact_path=artifact_path,
            artifact_kind=artifact_kind,
            launch_mode="dry_run",
            command=cmd,
            url=web_url,
            launched=False,
            study_manifest=study_manifest,
        )

    if launch_mode in ("auto", "desktop") and desktop_bin is not None:
        cmd = [desktop_bin, os.fspath(artifact_path)]
        if _has_gui_display() or launch_mode == "desktop":
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return StudioLaunchResult(
                artifact_path=artifact_path,
                artifact_kind=artifact_kind,
                launch_mode="desktop",
                command=cmd,
                url=web_url,
                launched=True,
                study_manifest=study_manifest,
            )

    if launch_mode in ("auto", "web"):
        opened = False
        if _has_gui_display():
            opened = bool(webbrowser.open(web_url))
        return StudioLaunchResult(
            artifact_path=artifact_path,
            artifact_kind=artifact_kind,
            launch_mode="web" if opened else "none",
            command=None,
            url=web_url,
            launched=opened,
            study_manifest=study_manifest,
        )

    return StudioLaunchResult(
        artifact_path=artifact_path,
        artifact_kind=artifact_kind,
        launch_mode="none",
        command=None,
        url=web_url,
        launched=False,
        study_manifest=study_manifest,
    )
