"""End-to-end tests for `pixelogy` PyO3 + Maturin zero-copy NumPy extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pixelogy


def _make_ome_description(size_x: int, size_y: int, phys_x: float = 0.325, phys_y: float = 0.325, phys_z: float = 1.0) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0" Name="synthetic_nuclei">'
        f'<Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16" '
        f'SizeX="{size_x}" SizeY="{size_y}" SizeZ="1" SizeC="1" SizeT="1" '
        f'PhysicalSizeX="{phys_x}" PhysicalSizeXUnit="µm" '
        f'PhysicalSizeY="{phys_y}" PhysicalSizeYUnit="µm" '
        f'PhysicalSizeZ="{phys_z}" PhysicalSizeZUnit="µm">'
        '<Channel ID="Channel:0:0" Name="DAPI" SamplesPerPixel="1"/>'
        '<TiffData/>'
        '</Pixels>'
        '</Image>'
        '</OME>'
    )


def _make_synthetic_nuclei_2d(height: int = 96, width: int = 96) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.full((height, width), 10.0, dtype=np.float64)
    centers = [(24, 24, 10.0), (24, 70, 9.0), (68, 30, 11.0), (70, 72, 9.5)]
    for cy, cx, r in centers:
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        inside = dist2 <= r * r
        img[inside] = 220.0 * np.exp(-0.35 * dist2[inside] / (r * r)) + 40.0
    return img


def _make_synthetic_spheres_3d(depth: int = 20, height: int = 32, width: int = 32) -> np.ndarray:
    zz, yy, xx = np.mgrid[0:depth, 0:height, 0:width]
    vol = np.full((depth, height, width), 5.0, dtype=np.float64)
    for cz, cy, cx, r in [(10, 10, 10, 4.5), (10, 22, 22, 4.5)]:
        d2 = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
        vol[d2 <= r * r] = 200.0
    return vol


def test_supported_formats_36_zero_jvm() -> None:
    fmts = pixelogy.io.supported_formats()
    assert len(fmts) == 36
    for expected in ("zeiss_czi", "nikon_nd2", "leica_lif", "olympus_oir", "imaris_ims", "aperio_svs", "hamamatsu_ndpi", "mirax_mrxs", "akoya_qp_tiff", "cytiva_gel", "ome_tiff", "ome_zarr_v04", "ome_zarr_v05"):
        assert expected in fmts


def test_io_sniff_and_read_ome_tiff_calibration_and_provenance(tmp_path: Path) -> None:
    arr = (_make_synthetic_nuclei_2d(64, 80) * 100.0).astype(np.uint16)
    ome_path = tmp_path / "nuclei_calibrated.ome.tif"
    pixelogy.io.write_tiff(ome_path, arr, description=_make_ome_description(80, 64, 0.325, 0.325, 1.5))

    meta = pixelogy.io.sniff(ome_path)
    assert meta.format == "ome_tiff"
    assert meta.tier == "tier1_native"
    assert meta.requires_external_bridge is False
    assert meta.dimensions is not None
    assert (meta.dimensions["y"], meta.dimensions["x"]) == (64, 80)
    assert meta.um_per_px == pytest.approx(0.325, rel=1e-4)
    assert meta.voxel_size_um == pytest.approx((0.325, 0.325, 1.5), rel=1e-4)

    img = pixelogy.io.read(ome_path)
    assert isinstance(img, pixelogy.PixelogyImage)
    assert img.shape == (1, 1, 1, 64, 80)
    assert img.dtype == np.uint16
    assert img.data.flags["C_CONTIGUOUS"]
    assert np.array_equal(img.plane(0, 0, 0), arr)
    assert np.array_equal(np.asarray(img)[0, 0, 0], arr)
    assert img.um_per_px == pytest.approx(0.325, rel=1e-4)
    assert img.voxel_size_um == pytest.approx((0.325, 0.325, 1.5), rel=1e-4)
    assert img.scale_zyx_um == pytest.approx((1.5, 0.325, 0.325), rel=1e-4)
    assert len(img.sha256) == 64
    assert len(img.blake3) == 64

    # Reading again is cryptographically identical; mutating 1 pixel changes both digests.
    img_repeat = pixelogy.io.read(ome_path)
    assert img_repeat.sha256 == img.sha256
    assert img_repeat.blake3 == img.blake3

    arr_mut = arr.copy()
    arr_mut[0, 0] ^= 1
    mut_path = tmp_path / "nuclei_mutated.ome.tif"
    pixelogy.io.write_tiff(mut_path, arr_mut, description=_make_ome_description(80, 64, 0.325, 0.325, 1.5))
    img_mut = pixelogy.io.read(mut_path)
    assert img_mut.sha256 != img.sha256
    assert img_mut.blake3 != img.blake3


def test_io_read_rgb_interleaved_to_tczyx(tmp_path: Path) -> None:
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb[:, :, 0] = 11
    rgb[:, :, 1] = 22
    rgb[:, :, 2] = 33
    tif_path = tmp_path / "rgb_sample.tif"
    pixelogy.io.write_tiff(tif_path, rgb)

    img = pixelogy.io.read(tif_path)
    assert img.shape == (1, 3, 1, 32, 48)
    assert img.dtype == np.uint8
    assert np.all(img.plane(0, 0, 0) == 11)
    assert np.all(img.plane(0, 1, 0) == 22)
    assert np.all(img.plane(0, 2, 0) == 33)


def test_open_pyramid_levels_and_read_tile(tmp_path: Path) -> None:
    arr = np.arange(128 * 128, dtype=np.uint16).reshape(128, 128)
    tif_path = tmp_path / "pyramid_tile.tif"
    pixelogy.io.write_tiff(tif_path, arr)

    with pixelogy.io.open_pyramid(tif_path) as pyr:
        levels = pyr.levels()
        assert len(levels) >= 1
        assert levels[0]["width"] == 128
        assert levels[0]["height"] == 128

        tile00 = pyr.read_tile(0, 0, 0, tile_size=64)
        tile10 = pyr.read_tile(0, 1, 0, tile_size=64)
        tile01 = pyr.read_tile(0, 0, 1, tile_size=64)
        tile11 = pyr.read_tile(0, 1, 1, tile_size=64)

        assert tile00.shape == (64, 64)
        assert np.array_equal(tile00, arr[0:64, 0:64])
        assert np.array_equal(tile10, arr[0:64, 64:128])
        assert np.array_equal(tile01, arr[64:128, 0:64])
        assert np.array_equal(tile11, arr[64:128, 64:128])


def test_segment_nuclei_classical_cytoplasm_rings_and_3d(tmp_path: Path) -> None:
    nuclei_2d = _make_synthetic_nuclei_2d(96, 96)
    res = pixelogy.segment(nuclei_2d, mode="nuclei_classical", um_per_px=0.5, min_area_px=20)
    assert res.labels.shape == (96, 96)
    assert res.labels.dtype == np.uint32
    assert res.object_count == 4
    assert len(res.metrics) == 4
    assert len(res.labels_sha256) == 64

    # Tuple unpacking and columnar/Arrow dataframe converters
    labels_unpacked, metrics_unpacked = res
    assert np.array_equal(labels_unpacked, res.labels)
    assert metrics_unpacked == res.metrics
    col_dict = res.to_dict()
    assert len(col_dict["label_id"]) == 4
    assert all(a > 0 for a in col_dict["area_um2"])
    df_or_table = res.to_dataframe()
    assert df_or_table is not None
    arrow_tbl = res.to_arrow()
    assert arrow_tbl.num_rows == 4
    assert "area_um2" in arrow_tbl.column_names

    # Cytoplasmic rings mode
    rings_res = pixelogy.segment(nuclei_2d, mode="cytoplasm_rings", um_per_px=0.5, ring_width_px=4.0)
    assert rings_res.object_count == 4
    assert all("ring_area_px" in row and row["ring_area_px"] > 0 for row in rings_res.metrics)

    # 3D object segmentation mode
    vol_3d = _make_synthetic_spheres_3d(20, 32, 32)
    res_3d = pixelogy.segment(vol_3d, mode="objects_3d", voxel_size_um=(0.5, 0.5, 0.5), min_voxel_count=10)
    assert res_3d.labels.shape == (20, 32, 32)
    assert res_3d.labels.dtype == np.uint32
    assert res_3d.object_count == 2
    assert all(m["volume_um3"] > 0 for m in res_3d.metrics)


def test_deconv3d_sharpens_blurred_point_and_conserves_flux() -> None:
    psf = pixelogy.generate_psf_3d((7, 7, 7), sigma_xy=1.2, sigma_z=1.2)
    assert psf.shape == (7, 7, 7)
    assert psf.sum() == pytest.approx(1.0, rel=1e-6)

    # Create a blurred point source directly via Gaussian distribution
    zz, yy, xx = np.mgrid[0:16, 0:16, 0:16]
    blurred = 1000.0 * np.exp(
        -0.5 * (((zz - 8.0) / 1.2) ** 2 + ((yy - 8.0) / 1.2) ** 2 + ((xx - 8.0) / 1.2) ** 2)
    )
    res = pixelogy.deconv3d(blurred, psf, iterations=10)
    assert res.restored.shape == (16, 16, 16)
    assert res.iterations_run == 10
    assert res.sharpening_ratio > 1.2
    assert res.final_peak > res.initial_peak
    assert res.flux_relative_error < 1e-2
    assert np.all(res.restored >= 0.0)
    assert np.array_equal(np.asarray(res), res.restored)


def test_scan_manuscript_detects_duplication_and_clean_panels(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Build two textured panels with a duplicated 64x64 patch rotated/copied across panels
    base_a = rng.normal(128.0, 35.0, size=(160, 160)).clip(0, 255).astype(np.uint8)
    base_b = rng.normal(128.0, 35.0, size=(160, 160)).clip(0, 255).astype(np.uint8)
    clean_c = rng.normal(128.0, 35.0, size=(160, 160)).clip(0, 255).astype(np.uint8)

    # Embed a distinctive textured region from base_a into base_b (horizontally flipped)
    patch = base_a[20:84, 30:94]
    base_b[60:124, 50:114] = np.fliplr(patch)

    p_a = tmp_path / "fig1_a.tif"
    p_b = tmp_path / "fig1_b.tif"
    p_c = tmp_path / "fig2_clean.tif"
    pixelogy.io.write_tiff(p_a, base_a)
    pixelogy.io.write_tiff(p_b, base_b)
    pixelogy.io.write_tiff(p_c, clean_c)

    report = pixelogy.scan_manuscript([p_a, p_b], check_splice_seams=False)
    assert isinstance(report, dict)
    assert report.summary["panel_count"] == 2
    assert report.summary["total_matches"] >= 1
    assert report.clean is False
    assert len(report.provenance_sha256) == 64
    # Must serialize cleanly to JSON
    parsed = json.loads(report.to_json())
    assert parsed["summary"]["total_matches"] >= 1

    clean_report = pixelogy.scan_manuscript([p_a, p_c], check_splice_seams=False, check_intra_panel=False)
    assert clean_report.summary["total_matches"] == 0
    assert clean_report.clean is True


def test_open_studio_dry_run_creates_verified_study_and_tiff(tmp_path: Path) -> None:
    arr = _make_synthetic_nuclei_2d(48, 48).astype(np.uint16)
    seg = pixelogy.segment(arr, mode="nuclei_classical", min_area_px=10)

    study_dir = tmp_path / "demo.pixelogy-study"
    launch_res = pixelogy.open_studio(
        arr,
        output_path=study_dir,
        format="study",
        title="Python Trojan Horse Study",
        mask=seg.labels,
        launch=False,
    )
    assert launch_res.artifact_kind == "study"
    assert launch_res.artifact_path == study_dir
    assert (study_dir / "study.json").is_file()
    assert launch_res.launched is False
    assert launch_res.launch_mode == "dry_run"

    # Cryptographically verify with the Rust study verifier
    verify_report = json.loads(pixelogy._pixelogy_native.verify_study_dir(str(study_dir)))
    assert verify_report["valid"] is True
    assert verify_report["checked_masks"] == 1

    # Also verify standalone TIFF export mode
    tif_out = tmp_path / "export_studio.tif"
    tif_res = pixelogy.open_studio(arr, output_path=tif_out, format="tiff", launch=False)
    assert tif_res.artifact_kind == "tiff"
    assert tif_out.is_file()
    reloaded = pixelogy.io.read(tif_out)
    assert np.array_equal(reloaded.plane(0, 0, 0), arr)
