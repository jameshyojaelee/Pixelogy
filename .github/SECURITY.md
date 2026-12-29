# Security Policy

## Supported Versions

Security updates are applied to the latest minor release on the `main` branch.

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub Security Advisories:
- Go to the repository's **Security** tab -> **Advisories** -> **Report a vulnerability** (`https://github.com/jameshyojaelee/Pixelogy/security/advisories/new`).

Please include:
1. A clear description of the vulnerability and affected component (Rust engine/codecs/export, WASM runtime, Web Studio, Desktop Tauri shell, CLI, or MCP server).
2. Minimal reproduction steps or a synthetic test case (never attach real PHI or clinical/patient images).
3. Potential impact (e.g., path traversal, SVG/XML firewall bypass, memory exhaustion, privacy-tier bypass, or sandbox escape).

## Response Timeline

- **Acknowledgment:** Within 3 business days.
- **Triage & Assessment:** Within 7 business days.
- **Fix & Coordinated Disclosure:** Critical and high-severity issues are prioritized for patch releases with deterministic regression tests before public disclosure.

## Security Architecture Notes

Pixelogy is designed for local-first scientific bio-imaging and quantitative metrology:
- **Zero-Telemetry / Strict Offline Mode:** Image processing, blot densitometry, figure composition, and export run locally in Rust/WASM without transmitting raw imaging data to external services.
- **SVG & Raster Firewalls:** Cross-studio `osi-handoff-v2` exports canonicalize SVG and strip raster metadata (EXIF/IPTC/XMP/PNG text chunks) to prevent PHI leakage and injection.
- **Bounded Parsers & Confinement:** Codec decoders and MCP/CLI filesystem handlers enforce strict dimension/byte caps, symlink-escape rejection, and workspace-root confinement.
