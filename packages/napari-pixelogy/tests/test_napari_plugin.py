"""Tests for `napari-pixelogy` npe2 manifest, 36-format zero-JVM reader, widgets, and QuPath bridge."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import pixelogy
import napari_pixelogy
from napari_pixelogy import (
    export_study_to_qupath_geojson,
    import_qupath_geojson_to_study,
    napari_get_reader,
    napari_shapes_to_qupath_geojson,
    qupath_geojson_to_napari_shapes,
    qupath_geojson_to_study_rois,
    run_deconv3d_widget,
    run_forensics_widget,
    run_open_studio_widget,
    run_qupath_bridge_widget,
    run_segmentation_widget,
    study_rois_to_qupath_geojson,
)


def _sample_qupath_geojson() -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "qp-tumor-1",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[10.0, 20.0], [60.0, 20.0], [60.0, 70.0], [10.0, 70.0], [10.0, 20.0]]
                    ],
                },
                "properties": {
                    "objectType": "annotation",
                    "name": "TumorCore",
                    "classification": {"name": "Tumor", "color": [200, 30, 40]},
                    "isLocked": True,
                    "measurements": {"Area µm^2": 625.0, "Mean DAPI": 182.4},
                    "plane": {"z": 2, "t": 0},
                },
            },
            {
                "type": "Feature",
                "id": "qp-cell-2",
                "geometry": {"type": "Point", "coordinates": [35.5, 42.25]},
                "properties": {
                    "objectType": "detection",
                    "classification": {"name": "Immune", "color": [30, 180, 90]},
                    "measurements": {"CD8 Intensity": 95.1},
                },
            },
        ],
    }


def test_npe2_manifest_schema_and_entry_points() -> None:
    manifest_path = Path(napari_pixelogy.__file__).parent / "napari.yaml"
    assert manifest_path.is_file()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    assert manifest["name"] == "napari-pixelogy"
    assert manifest["schema_version"] == "0.2.0"
    contributions = manifest["contributions"]

    # Verify every command python_name resolves to a real callable
    cmd_ids = set()
    for cmd in contributions["commands"]:
        cmd_ids.add(cmd["id"])
        mod_name, attr_name = cmd["python_name"].split(":")
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, attr_name))

    # Verify readers register the required 36-format patterns and accept directories
    readers = contributions["readers"]
    assert len(readers) == 1
    assert readers[0]["command"] in cmd_ids
    assert readers[0]["accepts_directories"] is True
    patterns = set(readers[0]["filename_patterns"])
    for req in ("*.czi", "*.nd2", "*.lif", "*.oir", "*.ims", "*.svs", "*.ndpi", "*.mrxs", "*.qptiff", "*.gel", "*.geojson", "*.pixelogy-study"):
        assert req in patterns

    # Verify all widgets point to valid command IDs
    widgets = contributions["widgets"]
    assert len(widgets) >= 4
    for w in widgets:
        assert w["command"] in cmd_ids


def test_reader_dispatch_extensions_and_bioimage_layers(tmp_path: Path) -> None:
    # Check extension recognition for all flagship formats without requiring JVM
    for ext in (".czi", ".nd2", ".lif", ".oir", ".ims", ".svs", ".ndpi", ".mrxs", ".qptiff", ".gel", ".ome.tiff"):
        assert napari_get_reader(tmp_path / f"sample{ext}") is not None
    assert napari_get_reader(tmp_path / "unsupported.xyz123") is None

    # Decode real calibrated OME-TIFF through napari reader
    arr = np.arange(40 * 50, dtype=np.uint16).reshape(40, 50)
    ome_xml = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0" Name="cal_test">'
        '<Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16" '
        'SizeX="50" SizeY="40" SizeZ="1" SizeC="1" SizeT="1" '
        'PhysicalSizeX="0.25" PhysicalSizeXUnit="µm" '
        'PhysicalSizeY="0.25" PhysicalSizeYUnit="µm">'
        '<Channel ID="Channel:0:0" Name="GFP" SamplesPerPixel="1"/>'
        '<TiffData/>'
        '</Pixels></Image></OME>'
    )
    ome_path = tmp_path / "cal_test.ome.tif"
    pixelogy.io.write_tiff(ome_path, arr, description=ome_xml)

    reader = napari_get_reader(ome_path)
    assert reader is not None
    layers = reader(ome_path)
    assert len(layers) == 1
    data, kwargs, layer_type = layers[0]
    assert layer_type == "image"
    assert data.shape == (40, 50)
    assert np.array_equal(data, arr)
    assert kwargs["scale"] == pytest.approx((0.25, 0.25), rel=1e-4)
    assert kwargs["metadata"]["pixelogy_format"] == "ome_tiff"
    assert len(kwargs["metadata"]["sha256"]) == 64
    assert len(kwargs["metadata"]["blake3"]) == 64


def test_qupath_geojson_study_roundtrip_and_rust_verification(tmp_path: Path) -> None:
    gj = _sample_qupath_geojson()
    gj_in = tmp_path / "qupath_annotations.geojson"
    gj_in.write_text(json.dumps(gj), encoding="utf-8")

    # Create a real source image to anchor the study
    src_img = np.zeros((100, 100), dtype=np.uint8)
    src_img[20:70, 10:60] = 200
    src_tif = tmp_path / "slide_patch.tif"
    pixelogy.io.write_tiff(src_tif, src_img)

    study_dir = tmp_path / "cohort.pixelogy-study"
    manifest = import_qupath_geojson_to_study(
        gj_in,
        study_dir,
        study_id="qupath_cohort_01",
        title="QuPath Bridge Test",
        source_image_path=src_tif,
    )
    assert manifest["schema_version"] == "pixelogy-study-v1"
    assert len(manifest["roi_sets"]) == 1
    assert len(manifest["roi_sets"][0]["rois"]) == 2
    assert len(manifest["sources"]) == 1
    assert len(manifest["provenance_dag"]) == 1

    # Verify cryptographic parity directly against Rust `pixelogy-engine::study::verify_study_integrity`!
    rust_verify = json.loads(pixelogy._pixelogy_native.verify_study_dir(str(study_dir)))
    assert rust_verify["valid"] is True
    assert rust_verify["provenance_root_verified"] is True
    assert rust_verify["checked_dag_nodes"] == 1

    # Export back to QuPath GeoJSON and verify fidelity
    gj_out = tmp_path / "roundtrip.geojson"
    exported = export_study_to_qupath_geojson(study_dir, gj_out)
    assert gj_out.is_file()
    assert exported["type"] == "FeatureCollection"
    assert len(exported["features"]) == 2

    feat0 = exported["features"][0]
    assert feat0["id"] == "qp-tumor-1"
    assert feat0["geometry"]["type"] == "Polygon"
    ring = feat0["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]  # Closed GeoJSON ring
    assert feat0["properties"]["classification"]["name"] == "Tumor"
    assert feat0["properties"]["classification"]["color"] == [200, 30, 40]
    assert feat0["properties"]["measurements"]["Area µm^2"] == pytest.approx(625.0)
    assert feat0["properties"]["plane"]["z"] == 2

    feat1 = exported["features"][1]
    assert feat1["geometry"]["type"] == "Point"
    assert feat1["geometry"]["coordinates"] == [35.5, 42.25]
    assert feat1["properties"]["objectType"] == "detection"

    # Also verify reading both `.geojson` and `.pixelogy-study` through napari_get_reader
    for path_obj in (gj_in, study_dir):
        rdr = napari_get_reader(path_obj)
        assert rdr is not None
        layers = rdr(path_obj)
        assert any(lt == "shapes" for _, _, lt in layers)


def test_qupath_napari_shapes_coordinate_axis_swap() -> None:
    gj = _sample_qupath_geojson()
    shapes_data, kwargs = qupath_geojson_to_napari_shapes(gj)
    assert len(shapes_data) == 2
    # GeoJSON [x=10, y=20] must become napari [y=20, x=10]
    assert shapes_data[0][0].tolist() == [20.0, 10.0]
    assert shapes_data[0][1].tolist() == [20.0, 60.0]

    # Convert back to QuPath GeoJSON and check [x, y] restored
    back = napari_shapes_to_qupath_geojson(
        [shapes_data[0]],
        shape_types=["polygon"],
        properties={"roi_id": ["qp-tumor-1"], "label": ["Tumor"]},
    )
    ring = back["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == [10.0, 20.0]
    assert ring[1] == [60.0, 20.0]
    assert ring[0] == ring[-1]


def test_widgets_segmentation_deconv_forensics_qupath_and_studio(tmp_path: Path) -> None:
    # 1. Segmentation widget
    yy, xx = np.mgrid[0:64, 0:64]
    img = np.full((64, 64), 10.0, dtype=np.float64)
    img[(yy - 20) ** 2 + (xx - 20) ** 2 <= 64] = 220.0
    img[(yy - 44) ** 2 + (xx - 44) ** 2 <= 64] = 220.0

    labels, lkwargs, ltype = run_segmentation_widget(img, mode="nuclei_classical", min_area_px=15)
    assert ltype == "labels"
    assert labels.shape == (64, 64)
    assert lkwargs["metadata"]["object_count"] == 2

    # 2. Deconvolution widget
    zz, yy3, xx3 = np.mgrid[0:12, 0:12, 0:12]
    vol = 500.0 * np.exp(-0.5 * (((zz - 6.0) / 1.2) ** 2 + ((yy3 - 6.0) / 1.2) ** 2 + ((xx3 - 6.0) / 1.2) ** 2))
    restored, dkwargs, dtype_l = run_deconv3d_widget(vol, iterations=6, sigma_xy=1.2, sigma_z=1.2)
    assert dtype_l == "image"
    assert restored.shape == (12, 12, 12)
    assert dkwargs["metadata"]["sharpening_ratio"] > 1.1

    # 3. Forensics widget (structured microscopy-like panels with shifted duplicated region)
    yy_f, xx_f = np.mgrid[0:128, 0:128]

    def _make_structured_panel(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        panel = 40.0 + 10.0 * rng.normal(size=(128, 128))
        for _ in range(35):
            cy, cx = rng.uniform(8, 120, 2)
            rad = rng.uniform(4, 11)
            amp = rng.uniform(70, 180)
            panel += amp * np.exp(-((yy_f - cy) ** 2 + (xx_f - cx) ** 2) / (2 * (rad / 2) ** 2))
        return panel.clip(0, 255).astype(np.uint8)

    p1 = _make_structured_panel(7)
    p2 = _make_structured_panel(19)
    p2[30:94, 30:94] = p1[10:74, 10:74]
    f1, f2 = tmp_path / "f1.tif", tmp_path / "f2.tif"
    pixelogy.io.write_tiff(f1, p1)
    pixelogy.io.write_tiff(f2, p2)
    report = run_forensics_widget([f1, f2], check_splice_seams=False)
    assert report["summary"]["total_matches"] >= 1

    # 4. QuPath bridge widget
    gj_path = tmp_path / "in.geojson"
    gj_path.write_text(json.dumps(_sample_qupath_geojson()), encoding="utf-8")
    study_out = tmp_path / "bridge.pixelogy-study"
    manifest = run_qupath_bridge_widget("geojson_to_study", gj_path, study_out)
    assert manifest["schema_version"] == "pixelogy-study-v1"

    # 5. Open Studio widget (dry-run)
    studio_dir = tmp_path / "studio_from_napari.pixelogy-study"
    res = run_open_studio_widget(img.astype(np.uint16), output_path=studio_dir, format="study", launch=False)
    assert res.artifact_path == studio_dir
    assert (studio_dir / "study.json").is_file()
