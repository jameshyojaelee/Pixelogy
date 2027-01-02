#!/usr/bin/env python3
"""Update Pixelogy distribution manifests from a release SHA256SUMS.txt file.

Populates release versions, URLs, and SHA-256 digests across:
  - packaging/homebrew/pixelogy.rb
  - packaging/winget/JamesHyojaeLee.Pixelogy.yaml
  - packaging/winget/JamesHyojaeLee.Pixelogy.installer.yaml
  - packaging/winget/JamesHyojaeLee.Pixelogy.locale.en-US.yaml
  - packaging/flathub/org.openscienceinfra.Pixelogy.yml
  - packaging/conda-forge/meta.yaml

Usage:
  python3 packaging/update_manifests.py --version 0.3.0 --checksums dist/SHA256SUMS.txt
  python3 packaging/update_manifests.py --dry-run
  python3 packaging/update_manifests.py --version 0.3.0 --checksums dist/SHA256SUMS.txt --dry-run
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ZERO_SHA256 = "0" * 64

SYNTHETIC_DRY_RUN_VERSION = "0.3.0"
SYNTHETIC_DRY_RUN_DATE = "2026-01-01"
SYNTHETIC_DRY_RUN_CHECKSUMS = "\n".join(
    [
        f"{'1' * 64}  Pixelogy_{SYNTHETIC_DRY_RUN_VERSION}_universal.dmg",
        f"{'2' * 64}  Pixelogy_{SYNTHETIC_DRY_RUN_VERSION}_x64-setup.exe",
        f"{'3' * 64}  Pixelogy_{SYNTHETIC_DRY_RUN_VERSION}_x64_en-US.msi",
        f"{'4' * 64}  v{SYNTHETIC_DRY_RUN_VERSION}.tar.gz",
    ]
)


def normalize_version(raw: str) -> str:
    ver = raw.strip()
    if ver.startswith("v"):
        ver = ver[1:]
    if not SEMVER_RE.match(ver):
        raise ValueError(f"Invalid semantic version: {raw!r}")
    return ver


def validate_sha256(digest: str, label: str, *, allow_zero: bool = False) -> str:
    cleaned = digest.strip()
    if not SHA256_RE.match(cleaned):
        raise ValueError(f"Invalid SHA-256 for {label}: {digest!r}")
    if not allow_zero and cleaned == ZERO_SHA256:
        raise ValueError(f"Placeholder zero SHA-256 is not allowed for {label}")
    return cleaned.lower()


def parse_sha256sums(text: str) -> Dict[str, str]:
    """Parse standard GNU/BSD SHA256SUMS.txt lines into {basename: lowercase_sha256}."""
    parsed: Dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not match:
            raise ValueError(f"Malformed SHA256SUMS line {line_no}: {raw_line!r}")
        digest = match.group(1).lower()
        filename = Path(match.group(2).strip()).name
        parsed[filename] = digest
    return parsed


def detect_repo_version(repo_root: Path) -> str:
    pkg_json = repo_root / "package.json"
    if pkg_json.is_file():
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
        if isinstance(data.get("version"), str):
            return normalize_version(data["version"])
    raise ValueError(f"Could not detect version from {pkg_json}; pass --version explicitly")


def lookup_checksum(
    checksums: Dict[str, str],
    candidates: List[str],
    label: str,
) -> Optional[str]:
    for name in candidates:
        if name in checksums:
            return validate_sha256(checksums[name], f"{label} ({name})")
    return None


def replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected 1 match for {label} (pattern={pattern!r}), found {count}")
    return updated


def update_homebrew_cask(content: str, version: str, dmg_sha: Optional[str]) -> str:
    updated = replace_once(
        content,
        r'^(\s*version\s+)"[^"]+"',
        rf'\g<1>"{version}"',
        "homebrew version",
    )
    if dmg_sha is not None:
        updated = replace_once(
            updated,
            r'^(\s*sha256\s+)"[0-9a-fA-F]{64}"',
            rf'\g<1>"{dmg_sha.lower()}"',
            "homebrew sha256",
        )
    return updated


def update_winget_version(content: str, version: str) -> str:
    return replace_once(
        content,
        r"^(PackageVersion:\s*).*$",
        rf"\g<1>{version}",
        "winget version PackageVersion",
    )


def update_winget_locale(content: str, version: str) -> str:
    updated = replace_once(
        content,
        r"^(PackageVersion:\s*).*$",
        rf"\g<1>{version}",
        "winget locale PackageVersion",
    )
    updated = replace_once(
        updated,
        r"^(ReleaseNotesUrl:\s*https://github\.com/jameshyojaelee/Pixelogy/releases/tag/v)[^\s]+$",
        rf"\g<1>{version}",
        "winget locale ReleaseNotesUrl",
    )
    return updated


def update_winget_installer(
    content: str,
    version: str,
    nsis_sha: Optional[str],
    msi_sha: Optional[str],
    release_date: Optional[str],
) -> str:
    updated = replace_once(
        content,
        r"^(PackageVersion:\s*).*$",
        rf"\g<1>{version}",
        "winget installer PackageVersion",
    )
    if release_date is not None:
        if not DATE_RE.match(release_date):
            raise ValueError(f"Invalid --release-date (expected YYYY-MM-DD): {release_date!r}")
        updated = replace_once(
            updated,
            r"^(ReleaseDate:\s*).*$",
            rf"\g<1>{release_date}",
            "winget installer ReleaseDate",
        )

    nsis_url = (
        f"https://github.com/jameshyojaelee/Pixelogy/releases/download/"
        f"v{version}/Pixelogy_{version}_x64-setup.exe"
    )
    msi_url = (
        f"https://github.com/jameshyojaelee/Pixelogy/releases/download/"
        f"v{version}/Pixelogy_{version}_x64_en-US.msi"
    )

    nsis_pattern = (
        r"(InstallerType:\s*nullsoft\n"
        r"\s*Scope:\s*user\n"
        r"\s*InstallerUrl:\s*)[^\n]+(\n"
        r'\s*InstallerSha256:\s*)"?([0-9a-fA-F]{64})"?'
    )
    nsis_sha_repl = f'"{nsis_sha.upper()}"' if nsis_sha else r'"\g<3>"'
    updated = replace_once(
        updated,
        nsis_pattern,
        rf"\g<1>{nsis_url}\g<2>{nsis_sha_repl}",
        "winget NSIS installer block",
    )

    msi_pattern = (
        r"(InstallerType:\s*wix\n"
        r"\s*Scope:\s*machine\n"
        r"\s*InstallerUrl:\s*)[^\n]+(\n"
        r'\s*InstallerSha256:\s*)"?([0-9a-fA-F]{64})"?'
    )
    msi_sha_repl = f'"{msi_sha.upper()}"' if msi_sha else r'"\g<3>"'
    updated = replace_once(
        updated,
        msi_pattern,
        rf"\g<1>{msi_url}\g<2>{msi_sha_repl}",
        "winget WiX MSI installer block",
    )
    return updated


def update_flathub_manifest(
    content: str,
    version: str,
    source_sha: Optional[str],
    release_date: Optional[str],
) -> str:
    updated = replace_once(
        content,
        r"(url:\s*https://github\.com/jameshyojaelee/Pixelogy/archive/refs/tags/v)[^\s/]+(\.tar\.gz)",
        rf"\g<1>{version}\g<2>",
        "flathub archive url",
    )
    if source_sha is not None:
        updated = replace_once(
            updated,
            r'^(\s*sha256:\s*)"?[0-9a-fA-F]{64}"?$',
            rf'\g<1>"{source_sha.lower()}"',
            "flathub archive sha256",
        )
    if release_date is not None:
        updated = replace_once(
            updated,
            r'(<release\s+version=")[^"]+("\s+date=")[^"]+("\s*/>)',
            rf"\g<1>{version}\g<2>{release_date}\g<3>",
            "flathub metainfo release version/date",
        )
    else:
        updated = replace_once(
            updated,
            r'(<release\s+version=")[^"]+(")',
            rf"\g<1>{version}\g<2>",
            "flathub metainfo release version",
        )
    return updated


def update_conda_forge_recipe(content: str, version: str, source_sha: Optional[str]) -> str:
    updated = replace_once(
        content,
        r'^(\{%\s*set\s+version\s*=\s*")[^"]+("\s*%\})',
        rf"\g<1>{version}\g<2>",
        "conda-forge version",
    )
    if source_sha is not None:
        updated = replace_once(
            updated,
            r'^(\{%\s*set\s+sha256\s*=\s*")[0-9a-fA-F]{64}("\s*%\})',
            rf"\g<1>{source_sha.lower()}\g<2>",
            "conda-forge sha256",
        )
    return updated


def plan_updates(
    repo_root: Path,
    version: str,
    checksums: Dict[str, str],
    source_sha256: Optional[str],
    release_date: Optional[str],
) -> List[Tuple[Path, str, str]]:
    dmg_sha = lookup_checksum(
        checksums,
        [f"Pixelogy_{version}_universal.dmg", "Pixelogy-macOS.dmg"],
        "macOS DMG",
    )
    nsis_sha = lookup_checksum(
        checksums,
        [f"Pixelogy_{version}_x64-setup.exe", "Pixelogy-Windows-Setup.exe"],
        "Windows NSIS",
    )
    msi_sha = lookup_checksum(
        checksums,
        [f"Pixelogy_{version}_x64_en-US.msi", "Pixelogy-Windows.msi"],
        "Windows MSI",
    )
    resolved_source_sha = (
        validate_sha256(source_sha256, "--source-sha256")
        if source_sha256
        else lookup_checksum(
            checksums,
            [
                f"v{version}.tar.gz",
                f"Pixelogy-v{version}.tar.gz",
                f"Pixelogy-{version}.tar.gz",
            ],
            "source tarball",
        )
    )

    targets: List[Tuple[Path, Callable[[str], str]]] = [
        (
            repo_root / "packaging/homebrew/pixelogy.rb",
            lambda txt: update_homebrew_cask(txt, version, dmg_sha),
        ),
        (
            repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.yaml",
            lambda txt: update_winget_version(txt, version),
        ),
        (
            repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.installer.yaml",
            lambda txt: update_winget_installer(txt, version, nsis_sha, msi_sha, release_date),
        ),
        (
            repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.locale.en-US.yaml",
            lambda txt: update_winget_locale(txt, version),
        ),
        (
            repo_root / "packaging/flathub/org.openscienceinfra.Pixelogy.yml",
            lambda txt: update_flathub_manifest(txt, version, resolved_source_sha, release_date),
        ),
        (
            repo_root / "packaging/conda-forge/meta.yaml",
            lambda txt: update_conda_forge_recipe(txt, version, resolved_source_sha),
        ),
    ]

    planned: List[Tuple[Path, str, str]] = []
    for path, transform in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing manifest template: {path}")
        original = path.read_text(encoding="utf-8")
        updated = transform(original)
        planned.append((path, original, updated))
    return planned


def check_manifests_ready(repo_root: Path, expected_version: str) -> List[str]:
    """Verify all packaging manifests match expected_version and contain no zero placeholders."""
    errors: List[str] = []
    manifest_paths = [
        repo_root / "packaging/homebrew/pixelogy.rb",
        repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.yaml",
        repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.installer.yaml",
        repo_root / "packaging/winget/JamesHyojaeLee.Pixelogy.locale.en-US.yaml",
        repo_root / "packaging/flathub/org.openscienceinfra.Pixelogy.yml",
        repo_root / "packaging/conda-forge/meta.yaml",
    ]
    for path in manifest_paths:
        if not path.is_file():
            errors.append(f"Missing manifest: {path}")
            continue
        text = path.read_text(encoding="utf-8")
        if expected_version not in text:
            errors.append(f"{path}: expected version {expected_version} not found")
        if ZERO_SHA256 in text:
            errors.append(f"{path}: contains unpopulated zero SHA-256 placeholder")
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Populate Pixelogy packaging manifests from SHA256SUMS.txt."
    )
    parser.add_argument(
        "--version",
        help="Release semver or tag (e.g. 0.3.0 or v0.3.0). Defaults to package.json version.",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        help="Path to SHA256SUMS.txt produced by the release pipeline.",
    )
    parser.add_argument(
        "--source-sha256",
        help="Optional 64-hex SHA-256 of GitHub source archive v<version>.tar.gz.",
    )
    parser.add_argument(
        "--release-date",
        help="Optional YYYY-MM-DD release date for Winget & Flatpak metainfo.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of packaging/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Compute manifest updates and print unified diff without writing files. "
            "When --checksums is omitted, validates all templates against a built-in synthetic SHA256SUMS fixture."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify manifests match --version and contain no zero SHA-256 placeholders.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    version = normalize_version(args.version) if args.version else detect_repo_version(repo_root)

    if args.check:
        errors = check_manifests_ready(repo_root, version)
        if args.json:
            print(json.dumps({"ok": not errors, "version": version, "errors": errors}, indent=2))
        else:
            if errors:
                for err in errors:
                    print(f"ERROR: {err}", file=sys.stderr)
            else:
                print(f"OK: all 6 packaging manifests verified for v{version}")
        return 1 if errors else 0

    synthetic_mode = False
    if args.checksums is not None:
        if not args.checksums.is_file():
            print(f"ERROR: Checksums file not found: {args.checksums}", file=sys.stderr)
            return 2
        checksums = parse_sha256sums(args.checksums.read_text(encoding="utf-8"))
    elif args.dry_run:
        synthetic_mode = True
        checksums = parse_sha256sums(
            SYNTHETIC_DRY_RUN_CHECKSUMS.replace(SYNTHETIC_DRY_RUN_VERSION, version)
        )
    else:
        print(
            "ERROR: --checksums <SHA256SUMS.txt> is required unless running with --dry-run or --check.",
            file=sys.stderr,
        )
        return 2

    release_date = args.release_date or (SYNTHETIC_DRY_RUN_DATE if synthetic_mode else None)
    planned = plan_updates(
        repo_root=repo_root,
        version=version,
        checksums=checksums,
        source_sha256=args.source_sha256,
        release_date=release_date,
    )

    changed_files: List[str] = []
    diffs: Dict[str, str] = {}
    for path, original, updated in planned:
        rel = str(path.relative_to(repo_root))
        if original != updated:
            changed_files.append(rel)
            diff_text = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            diffs[rel] = diff_text
            if not args.dry_run:
                path.write_text(updated, encoding="utf-8")

    summary = {
        "mode": "dry-run" if args.dry_run else "write",
        "synthetic_fixture": synthetic_mode,
        "version": version,
        "manifests_checked": len(planned),
        "manifests_changed": len(changed_files),
        "changed_files": changed_files,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        mode_tag = "DRY-RUN (synthetic SHA256SUMS fixture)" if synthetic_mode else (
            "DRY-RUN" if args.dry_run else "UPDATED"
        )
        print(
            f"[{mode_tag}] Verified {len(planned)} packaging manifests for v{version} "
            f"({len(changed_files)} changed):"
        )
        for rel, diff_text in diffs.items():
            print(diff_text.rstrip())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
