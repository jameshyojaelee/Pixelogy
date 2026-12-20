#!/usr/bin/env bash
set -euo pipefail

# Rust build-artifact hygiene helper for Pixelogy (root workspace + Tauri desktop).
# Keeps combined Rust target/ disk usage lean (< 5 GB budget).
#
# Usage:
#   scripts/clean-target.sh            # Prune incremental caches & stale wasm pkg dir
#   scripts/clean-target.sh --check    # Report sizes and fail if total > --max-mb (default 5120)
#   scripts/clean-target.sh --all      # Full `cargo clean` for root workspace and desktop crate
#   scripts/clean-target.sh --max-mb N # Override budget threshold in MiB (default: 5120)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_TARGET="${REPO_ROOT}/target"
DESKTOP_MANIFEST="${REPO_ROOT}/apps/desktop/src-tauri/Cargo.toml"
DESKTOP_TARGET="${REPO_ROOT}/apps/desktop/src-tauri/target"
STALE_WASM_PKG="${REPO_ROOT}/crates/pixelogy-wasm/pkg"

MODE="prune"
MAX_MB=5120

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      MODE="check"
      shift
      ;;
    --all)
      MODE="all"
      shift
      ;;
    --prune|--stale)
      MODE="prune"
      shift
      ;;
    --max-mb)
      if [[ $# -lt 2 ]]; then
        echo "Error: --max-mb requires an integer argument" >&2
        exit 2
      fi
      MAX_MB="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

dir_kb() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    du -sk "$dir" | awk '{print $1}'
  else
    echo 0
  fi
}

report_sizes() {
  local label="$1"
  local root_kb desktop_kb total_kb root_mb desktop_mb total_mb
  root_kb="$(dir_kb "$ROOT_TARGET")"
  desktop_kb="$(dir_kb "$DESKTOP_TARGET")"
  total_kb=$((root_kb + desktop_kb))
  root_mb=$((root_kb / 1024))
  desktop_mb=$((desktop_kb / 1024))
  total_mb=$((total_kb / 1024))
  printf '[%s] target/=%d MiB | apps/desktop/src-tauri/target/=%d MiB | total=%d MiB (budget=%d MiB)\n' \
    "$label" "$root_mb" "$desktop_mb" "$total_mb" "$MAX_MB"
  LAST_TOTAL_MB="$total_mb"
}

LAST_TOTAL_MB=0

case "$MODE" in
  check)
    report_sizes "check"
    if (( LAST_TOTAL_MB > MAX_MB )); then
      echo "Rust target/ usage (${LAST_TOTAL_MB} MiB) exceeds budget (${MAX_MB} MiB). Run 'npm run clean:rust' or 'bash scripts/clean-target.sh --all'." >&2
      exit 1
    fi
    ;;
  prune)
    report_sizes "before"
    for base in "$ROOT_TARGET" "$DESKTOP_TARGET"; do
      if [[ -d "$base" ]]; then
        find "$base" -maxdepth 3 -type d -name incremental -exec rm -rf {} + 2>/dev/null || true
      fi
    done
    if [[ -d "$STALE_WASM_PKG" ]]; then
      rm -rf "$STALE_WASM_PKG"
    fi
    report_sizes "after"
    ;;
  all)
    report_sizes "before"
    cargo clean --manifest-path "${REPO_ROOT}/Cargo.toml"
    cargo clean --manifest-path "$DESKTOP_MANIFEST"
    if [[ -d "$STALE_WASM_PKG" ]]; then
      rm -rf "$STALE_WASM_PKG"
    fi
    report_sizes "after"
    ;;
esac
