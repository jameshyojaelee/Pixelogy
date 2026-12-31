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
- **Local-First Privacy & Transparent Minimal Network Disclosure:** **Zero image data, file paths, pixel statistics, or personal identifiers ever leave the device** across Desktop, Web Studio, CLI (`pixelogy`, `pixelogy-hpc`), WASM, and MCP (`metrics_only_redaction` is the default MCP/Desktop privacy floor, blocking pixel previews and scrubbing PHI tags unless the user explicitly opts into `--privacy open` for a chosen AI host). Only two minimal, non-identifying network requests occur when online:
  1. **Hosted Web Studio Session Ping:** On deployed HTTPS web origins (`jameshyojaelee.github.io`, `openscienceinfra.com`, `app.openscienceinfra.com`), the browser Web Studio sends one anonymous, cookie-free `studio_open` page/app ping (`{ app: "pixelogy", event: "studio_open", surface: "web-studio", detail: "web" }`) per `sessionStorage` tab session to `https://openscienceinfra.com/api/event` (never executed in Tauri Desktop, CLI, MCP, or localhost/offline builds). Hosted GitHub Pages may also inject cookie-free Cloudflare Web Analytics when `CF_WEB_ANALYTICS_TOKEN` is set at deploy time.
  2. **Desktop Signed Release Manifest Check:** Desktop update checks query `https://openscienceinfra.com/api/updates/pixelogy/latest.json` (with GitHub Releases `latest.json` fallback) passing only `v=<version>`, `os=<target>`, and `arch=<arch>`. Update checks can be turned off in Preferences, are hard-blocked in **Air-Gapped (`airgapped_local_only`)** mode (which rejects all non-loopback network calls), and never run in `pixelogy-hpc`.
- **Desktop Release & In-App Updater Signing:** In-app Tauri updater bundles (`.app.tar.gz`, Windows `.exe`, Linux `.AppImage`) are **Ed25519-cryptographically signed** and verified against the pinned minisign public key in `tauri.conf.json` prior to installation. Initial macOS `.dmg` / `Pixelogy.app` downloads are ad-hoc signed (`codesign --sign -`) rather than Apple Developer ID notarized; verify manual downloads against `SHA256SUMS.txt`.
- **SVG & Raster Firewalls:** Cross-studio `osi-handoff-v2` exports canonicalize SVG and strip raster metadata (EXIF/IPTC/XMP/PNG text chunks) to prevent PHI leakage and injection.
- **Bounded Parsers & Confinement:** Codec decoders and MCP/CLI filesystem handlers enforce strict dimension/byte caps, symlink-escape rejection, and workspace-root confinement.
