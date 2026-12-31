"""Lightweight unit tests for `pixelogy_study.py` (stdlib-only + optional deps)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import pixelogy_study as ps


def _make_minimal_tiff_u16(width: int, height: int, pixels: list[int]) -> bytes:
    """Build a valid little-endian uncompressed 16-bit single-plane TIFF."""
    pixel_bytes = struct.pack(f"<{len(pixels)}H", *pixels)
    # 8-byte header + pixel data + IFD
    pixel_offset = 8
    ifd_offset = pixel_offset + len(pixel_bytes)
    entries = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, pixel_offset),
        (277, 3, 1, 1),
        (278, 4, 1, height),
        (279, 4, 1, len(pixel_bytes)),
    ]
    ifd = bytearray(struct.pack("<H", len(entries)))
    for tag, ftype, count, val in entries:
        ifd.extend(struct.pack("<HHII", tag, ftype, count, val))
    ifd.extend(struct.pack("<I", 0))
    header = struct.pack("<2sHI", b"II", 42, ifd_offset)
    return header + pixel_bytes + bytes(ifd)


class PixelogyStudySdkTests(unittest.TestCase):
    def _create_valid_bundle(self, root: Path) -> Path:
        bundle = root / "demo.pixelogy-study"
        (bundle / "masks").mkdir(parents=True)
        (bundle / "tables").mkdir(parents=True)
        (bundle / "exports").mkdir(parents=True)

        mask_bytes = _make_minimal_tiff_u16(4, 3, [0, 1, 1, 0, 0, 1, 2, 0, 0, 0, 2, 2])
        (bundle / "masks" / "nuclei.tif").write_bytes(mask_bytes)
        mask_sha = hashlib.sha256(mask_bytes).hexdigest()

        csv_bytes = b"cell_id,area_um2,mean_gfp\n1,42.5,310.0\n2,68.0,520.5\n"
        (bundle / "tables" / "cells.csv").write_bytes(csv_bytes)
        csv_sha = hashlib.sha256(csv_bytes).hexdigest()

        exp_bytes = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
        (bundle / "exports" / "fig1.svg").write_bytes(exp_bytes)
        exp_sha = hashlib.sha256(exp_bytes).hexdigest()

        node = {
            "node_id": "seg_v1",
            "kind": "segmentation",
            "parent_ids": ["src_01"],
            "params_json": "{\"threshold\":\"otsu\"}",
            "output_sha256": mask_sha,
        }
        node["node_sha256"] = ps.compute_provenance_node_sha256(node)

        manifest = {
            "schema_version": ps.STUDY_SCHEMA_VERSION,
            "study_id": "demo_study",
            "title": "Demo Fluorescence Study",
            "description": "Synthetic unit test bundle",
            "created_utc": "2026-01-01T00:00:00Z",
            "updated_utc": "2026-01-01T00:00:00Z",
            "software_version": "0.3.0",
            "sources": [
                {
                    "source_id": "src_01",
                    "path": "raw/sample.ome.tif",
                    "format": "ome_tiff",
                    "sha256": "a" * 64,
                    "blake3": "b" * 64,
                    "byte_len": 1024,
                    "dimensions_xyztc": [4, 3, 1, 1, 2],
                    "calibration": {
                        "um_per_px": 0.325,
                        "voxel_size_um": [0.325, 0.325, 1.0],
                        "calibrated": True,
                    },
                    "read_only": True,
                }
            ],
            "display_states": [],
            "roi_sets": [],
            "active_gates": [],
            "plot_layouts": [],
            "human_edited_instances": [],
            "ruo_flags": {
                "research_use_only": True,
                "not_for_clinical_diagnosis": True,
                "disclaimer": "Research Use Only",
                "display_quant_firewall_verified": True,
            },
            "masks": [
                {
                    "mask_id": "nuclei",
                    "source_id": "src_01",
                    "relative_path": "masks/nuclei.tif",
                    "width": 4,
                    "height": 3,
                    "dtype": "u16",
                    "instance_count": 2,
                    "sha256": mask_sha,
                    "blake3": "c" * 64,
                }
            ],
            "tables": [
                {
                    "table_id": "cells",
                    "name": "Cell Measurements",
                    "relative_path": "tables/cells.csv",
                    "columns": ["cell_id", "area_um2", "mean_gfp"],
                    "row_count": 2,
                    "sha256": csv_sha,
                    "blake3": "d" * 64,
                }
            ],
            "exports": [
                {
                    "name": "fig1.svg",
                    "relative_path": "exports/fig1.svg",
                    "media_type": "image/svg+xml",
                    "byte_len": len(exp_bytes),
                    "sha256": exp_sha,
                    "blake3": "e" * 64,
                }
            ],
            "provenance_dag": [node],
        }
        manifest["provenance_root_sha256"] = ps.compute_study_provenance_root(manifest)
        (bundle / "study.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return bundle

    def test_round_trip_load_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._create_valid_bundle(Path(tmp))
            ver = ps.verify_study(bundle)
            self.assertTrue(ver.valid, ver.errors)
            self.assertTrue(ver.provenance_root_verified)
            self.assertEqual(ver.checked_masks, 1)
            self.assertEqual(ver.checked_tables, 1)
            self.assertEqual(ver.checked_exports, 1)

            manifest = ps.load_study(bundle)
            self.assertEqual(manifest["study_id"], "demo_study")

            mask = ps.load_mask(bundle, "nuclei")
            if hasattr(mask, "shape"):
                self.assertEqual(tuple(mask.shape), (3, 4))
                self.assertEqual(int(mask[1, 2]), 2)
            else:
                self.assertEqual(len(mask), 3)
                self.assertEqual(mask[1][2], 2)

            rows = ps.load_table(bundle, "cells", as_dataframe=False)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["cell_id"], "1")

    def test_detects_tampering_and_rejects_traversal_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._create_valid_bundle(Path(tmp))
            # Tamper table
            (bundle / "tables" / "cells.csv").write_text(
                "cell_id,area_um2,mean_gfp\n1,999.0,310.0\n", encoding="utf-8"
            )
            ver = ps.verify_study(bundle)
            self.assertFalse(ver.valid)
            self.assertTrue(any("sha256 mismatch" in e for e in ver.errors))

            # Path traversal rejected
            with self.assertRaises(ps.StudyError):
                ps.validate_relative_path("tables/../study.json", "tables")
            with self.assertRaises(ps.StudyError):
                ps.sanitize_component("../escape")

            # Symlink refused
            sym_bundle = Path(tmp) / "link.pixelogy-study"
            os.symlink(bundle, sym_bundle)
            with self.assertRaises(ps.StudyError):
                ps.load_study(sym_bundle)


if __name__ == "__main__":
    unittest.main()
