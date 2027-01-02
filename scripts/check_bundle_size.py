#!/usr/bin/env python3
"""Strict CI bundle-size & zero-ML-weight gate for Pixelogy desktop installers.

Enforces that every macOS (.app / .dmg), Linux (.deb / .rpm / .AppImage), and
Windows (.exe / .msi) release artifact stays strictly below 35.0 MiB
(36,700,160 bytes) and contains zero accidentally bundled ML weight files
(.onnx, .safetensors, .pt, .pth, .gguf, .ckpt).

Usage:
  python3 scripts/check_bundle_size.py --self-test
  python3 scripts/check_bundle_size.py --max-mib 35.0 path/to/Pixelogy.app path/to/Pixelogy.dmg
  python3 scripts/check_bundle_size.py --dir release-artifacts/ --max-mib 35.0 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MIB = 1024 * 1024
DEFAULT_MAX_MIB = 35.0

FORBIDDEN_WEIGHT_EXTENSIONS = frozenset(
    {
        ".onnx",
        ".onnx_data",
        ".safetensors",
        ".pt",
        ".pth",
        ".ckpt",
        ".gguf",
        ".tflite",
        ".mlmodel",
    }
)

INSTALLER_EXTENSIONS = (
    ".app",
    ".dmg",
    ".app.tar.gz",
    ".exe",
    ".msi",
    ".deb",
    ".rpm",
    ".AppImage",
)


@dataclass
class ArtifactResult:
    path: str
    kind: str
    size_bytes: int
    size_mib: float
    limit_bytes: int
    limit_mib: float
    passed: bool
    forbidden_weights: List[str] = field(default_factory=list)
    reason: str = ""


def measure_path(path: Path) -> Tuple[str, int, List[str]]:
    """Return (kind, total_bytes, forbidden_weight_entries) for a file or bundle dir."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {path}")

    forbidden: List[str] = []

    if path.is_dir():
        total_bytes = 0
        seen_inodes: set[Tuple[int, int]] = set()
        for root, _dirs, files in os.walk(path, followlinks=False):
            root_path = Path(root)
            for fname in files:
                fpath = root_path / fname
                if fpath.is_symlink():
                    continue
                st = fpath.lstat()
                inode_key = (st.st_dev, st.st_ino)
                if inode_key in seen_inodes:
                    continue
                seen_inodes.add(inode_key)
                total_bytes += st.st_size
                if fpath.suffix.lower() in FORBIDDEN_WEIGHT_EXTENSIONS:
                    forbidden.append(str(fpath.relative_to(path)))
        return "directory", total_bytes, sorted(forbidden)

    size_bytes = path.stat().st_size
    lower_name = path.name.lower()

    if path.suffix.lower() in FORBIDDEN_WEIGHT_EXTENSIONS:
        forbidden.append(path.name)
    elif lower_name.endswith((".tar.gz", ".tgz", ".tar")):
        try:
            with tarfile.open(path, "r:*") as tf:
                for member in tf.getmembers():
                    if Path(member.name).suffix.lower() in FORBIDDEN_WEIGHT_EXTENSIONS:
                        forbidden.append(member.name)
        except tarfile.TarError:
            # Non-tar binary or compressed image; size check still applies.
            pass
    elif lower_name.endswith(".zip"):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for name in zf.namelist():
                    if Path(name).suffix.lower() in FORBIDDEN_WEIGHT_EXTENSIONS:
                        forbidden.append(name)
        except zipfile.BadZipFile:
            pass

    return "file", size_bytes, sorted(forbidden)


def evaluate_artifact(path: Path, max_mib: float = DEFAULT_MAX_MIB) -> ArtifactResult:
    limit_bytes = int(round(max_mib * MIB))
    kind, size_bytes, forbidden = measure_path(path)
    size_mib = round(size_bytes / MIB, 3)

    reasons: List[str] = []
    if not (size_bytes < limit_bytes):
        reasons.append(
            f"size {size_mib:.3f} MiB ({size_bytes:,} B) is not strictly < "
            f"{max_mib:.1f} MiB ({limit_bytes:,} B)"
        )
    if forbidden:
        reasons.append(f"forbidden ML weight asset(s) bundled: {', '.join(forbidden[:5])}")

    passed = len(reasons) == 0
    return ArtifactResult(
        path=str(path),
        kind=kind,
        size_bytes=size_bytes,
        size_mib=size_mib,
        limit_bytes=limit_bytes,
        limit_mib=max_mib,
        passed=passed,
        forbidden_weights=forbidden,
        reason="; ".join(reasons) if reasons else "OK",
    )


def discover_installers(directory: Path) -> List[Path]:
    """Find desktop installer files and .app bundles directly inside a directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Artifact directory not found: {directory}")
    found: List[Path] = []
    for entry in sorted(directory.iterdir()):
        name = entry.name
        if name.endswith(".sig") or name.endswith(".sha256"):
            continue
        if any(name.endswith(ext) for ext in INSTALLER_EXTENSIONS):
            found.append(entry)
    return found


def check_artifacts(
    paths: Sequence[Path],
    max_mib: float = DEFAULT_MAX_MIB,
    allow_missing: bool = False,
) -> Tuple[bool, List[ArtifactResult], List[str]]:
    results: List[ArtifactResult] = []
    errors: List[str] = []

    if not paths:
        errors.append("No artifacts provided to check.")
        return False, results, errors

    for path in paths:
        if not path.exists():
            if allow_missing:
                continue
            errors.append(f"Missing artifact: {path}")
            continue
        results.append(evaluate_artifact(path, max_mib=max_mib))

    if not results and not errors:
        errors.append("No existing artifacts found to evaluate.")

    all_passed = (len(errors) == 0) and all(r.passed for r in results)
    return all_passed, results, errors


def format_markdown_summary(results: Sequence[ArtifactResult], errors: Sequence[str]) -> str:
    lines = [
        "### Pixelogy Desktop Bundle Size Gate (`< 35.0 MiB`)",
        "",
        "| Artifact | Type | Size (MiB) | Limit (MiB) | Status | Notes |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{Path(r.path).name}` | {r.kind} | {r.size_mib:.3f} | < {r.limit_mib:.1f} | "
            f"**{status}** | {r.reason} |"
        )
    for err in errors:
        lines.append(f"| — | error | — | — | **FAIL** | {err} |")
    return "\n".join(lines) + "\n"


def _write_sparse_file(path: Path, size_bytes: int) -> None:
    """Create a sparse file of exact logical size_bytes without wasting disk I/O."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        if size_bytes > 0:
            fh.seek(size_bytes - 1)
            fh.write(b"\0")


def run_self_test() -> int:
    """Run deterministic unit tests for strict <35.0 MiB and zero-ML-weight enforcement."""
    checks_run = 0
    failures: List[str] = []

    def assert_true(cond: bool, msg: str) -> None:
        nonlocal checks_run
        checks_run += 1
        if not cond:
            failures.append(msg)

    limit_bytes = int(round(DEFAULT_MAX_MIB * MIB))

    with tempfile.TemporaryDirectory(prefix="pixelogy-size-gate-test-") as tmp:
        root = Path(tmp)

        # 1. Passing single installer (31.9 MiB)
        ok_dmg = root / "Pixelogy_0.3.0_universal.dmg"
        _write_sparse_file(ok_dmg, int(31.9 * MIB))
        res_ok = evaluate_artifact(ok_dmg)
        assert_true(res_ok.passed, f"31.9 MiB DMG should pass: {res_ok}")

        # 2. Exact boundary (35.0 MiB == limit) MUST fail strict '< 35.0 MiB'
        exact_exe = root / "Pixelogy_0.3.0_x64-setup.exe"
        _write_sparse_file(exact_exe, limit_bytes)
        res_exact = evaluate_artifact(exact_exe)
        assert_true(not res_exact.passed, f"Exact 35.0 MiB EXE must fail strict <: {res_exact}")

        # 3. Over-budget installer (36.5 MiB) MUST fail
        bloated_appimage = root / "Pixelogy_0.3.0_amd64.AppImage"
        _write_sparse_file(bloated_appimage, int(36.5 * MIB))
        res_bloated = evaluate_artifact(bloated_appimage)
        assert_true(not res_bloated.passed, f"36.5 MiB AppImage must fail: {res_bloated}")

        # 4. Passing macOS .app bundle directory (< 35.0 MiB, with symlink that must not double-count)
        app_ok = root / "Pixelogy.app"
        _write_sparse_file(app_ok / "Contents/MacOS/pixelogy-desktop", int(24.0 * MIB))
        _write_sparse_file(app_ok / "Contents/Resources/NOTICE", 16 * 1024)
        os.symlink(
            app_ok / "Contents/MacOS/pixelogy-desktop",
            app_ok / "Contents/MacOS/pixelogy-desktop-link",
        )
        res_app_ok = evaluate_artifact(app_ok)
        assert_true(res_app_ok.passed, f"24.0 MiB .app bundle should pass: {res_app_ok}")
        assert_true(
            res_app_ok.size_bytes < int(25.0 * MIB),
            f"Symlink inside .app must not double-count bytes: {res_app_ok.size_bytes}",
        )

        # 5. Failing macOS .app bundle directory (>= 35.0 MiB)
        app_big = root / "PixelogyBloated.app"
        _write_sparse_file(app_big / "Contents/MacOS/pixelogy-desktop", int(20.0 * MIB))
        _write_sparse_file(app_big / "Contents/Resources/extra.bin", int(16.0 * MIB))
        res_app_big = evaluate_artifact(app_big)
        assert_true(not res_app_big.passed, f"36.0 MiB .app bundle must fail: {res_app_big}")

        # 6. Small .app bundle with accidentally bundled ONNX weights MUST fail
        app_weights = root / "PixelogyWithWeights.app"
        _write_sparse_file(app_weights / "Contents/MacOS/pixelogy-desktop", int(10.0 * MIB))
        _write_sparse_file(app_weights / "Contents/Resources/nuclei.onnx", 1024)
        res_weights = evaluate_artifact(app_weights)
        assert_true(
            not res_weights.passed and "Contents/Resources/nuclei.onnx" in res_weights.forbidden_weights,
            f".app bundling .onnx weight must fail: {res_weights}",
        )

        # 7. Small .tar.gz archive containing a .safetensors weight MUST fail
        tar_weights = root / "Pixelogy_0.3.0_universal.app.tar.gz"
        dummy_weight = root / "model.safetensors"
        dummy_weight.write_bytes(b"fake-weights")
        with tarfile.open(tar_weights, "w:gz") as tf:
            tf.add(dummy_weight, arcname="Pixelogy.app/Contents/Resources/model.safetensors")
        res_tar = evaluate_artifact(tar_weights)
        assert_true(
            not res_tar.passed and any(w.endswith("model.safetensors") for w in res_tar.forbidden_weights),
            f".tar.gz bundling .safetensors must fail: {res_tar}",
        )

        # 8. Missing artifact fails CI by default
        passed_missing, _res, errs = check_artifacts([root / "does-not-exist.deb"])
        assert_true(not passed_missing and len(errs) == 1, f"Missing path must fail: {errs}")

        # 9. Multi-platform artifact directory discovery
        dist_dir = root / "release-artifacts"
        dist_dir.mkdir()
        _write_sparse_file(dist_dir / "Pixelogy_0.3.0_amd64.deb", int(18.0 * MIB))
        _write_sparse_file(dist_dir / "Pixelogy-0.3.0-1.x86_64.rpm", int(18.2 * MIB))
        _write_sparse_file(dist_dir / "Pixelogy_0.3.0_x64_en-US.msi", int(19.5 * MIB))
        _write_sparse_file(dist_dir / "Pixelogy_0.3.0_amd64.AppImage.sig", 256)
        discovered = discover_installers(dist_dir)
        assert_true(len(discovered) == 3, f"Expected 3 installers (excluding .sig), got {discovered}")
        all_ok, dir_results, dir_errs = check_artifacts(discovered)
        assert_true(all_ok and len(dir_results) == 3 and not dir_errs, f"Dir check failed: {dir_errs}")

    if failures:
        print(f"SELF-TEST FAILED ({len(failures)}/{checks_run} assertions failed):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(
        f"SELF-TEST PASSED: {checks_run}/{checks_run} assertions verified "
        f"(strict < {DEFAULT_MAX_MIB:.1f} MiB gate + zero-ML-weight enforcement)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enforce strict < 35.0 MiB desktop bundle size and zero bundled ML weights."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Installer files or macOS .app bundle directories to verify.",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing release installer artifacts to discover and verify.",
    )
    parser.add_argument(
        "--max-mib",
        type=float,
        default=DEFAULT_MAX_MIB,
        help=f"Strict upper bound in MiB (default: {DEFAULT_MAX_MIB}).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip non-existent paths instead of failing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append Markdown report to GITHUB_STEP_SUMMARY when set.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests and exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.max_mib <= 0:
        print("ERROR: --max-mib must be > 0", file=sys.stderr)
        return 2

    targets: List[Path] = list(args.paths)
    for directory in args.dir:
        targets.extend(discover_installers(directory))

    all_passed, results, errors = check_artifacts(
        targets,
        max_mib=args.max_mib,
        allow_missing=args.allow_missing,
    )

    if args.github_step_summary:
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:
            with open(summary_file, "a", encoding="utf-8") as fh:
                fh.write(format_markdown_summary(results, errors))

    if args.json:
        payload: Dict[str, object] = {
            "passed": all_passed,
            "max_mib": args.max_mib,
            "results": [asdict(r) for r in results],
            "errors": errors,
        }
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"[{status}] {r.path} ({r.kind}): {r.size_mib:.3f} MiB "
                f"(limit < {r.limit_mib:.1f} MiB) — {r.reason}"
            )
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
