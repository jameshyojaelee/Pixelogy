# Pixelogy Agent & Developer Fast-Tooling Guide

## Fast Code Search
- **NEVER run `grep -rn` across the repo root or `crates/` / `apps/`** (it crawls `target/` and `node_modules/`; historical `grep -rn` calls took up to **530s / 8.8 min**).
- **ALWAYS use `git grep`**:
  ```bash
  git grep -n "pattern" -- crates/ packages/ apps/
  ```

## Fast Rust, WASM & TypeScript Workflows
- `.cargo/config.toml` and `apps/desktop/src-tauri/Cargo.toml` enable `[profile.dev] debug = "line-tables-only"` and `[profile.dev.package."*"] opt-level = 2, debug = 0` so image codec & hashing crates (`tiff`, `flate2`, `ruzstd`, `zune-jpeg`, `hayro-jpeg2000`, `blake3`, `sha2`) run optimized during `cargo test` and `native_parity_dump`.
- `npm run typecheck` runs all 7 TypeScript workspaces in parallel via `scripts/parallel-typecheck.mjs`.
- `packages/pixelogy-data/test/parity.test.ts` automatically invokes the compiled `target/debug/examples/native_parity_dump` binary directly whenever it is newer than `crates/` sources and Cargo manifests, avoiding Cargo lock contention during Vitest runs.
