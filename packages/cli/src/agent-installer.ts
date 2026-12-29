import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BIOSUITE_PORTS, type PrivacyTier } from '@pixelogy/data';
import {
  assertNoSymlinkComponents,
  assertPathContainedInRoot,
  computeBackupPath,
  readRegularFileNoFollow,
  writeFileAtomicWithBackup,
} from './atomic-fs.js';
import { mergeCodexTomlMcpServer, validateTomlStructure } from './toml-merge.js';

export const AGENT_HOSTS = [
  'claude-code',
  'claude-desktop',
  'codex',
  'antigravity',
  'chatgpt',
  'ollama',
] as const;

export const PROJECT_SCOPED_HOSTS = ['claude-code', 'codex', 'antigravity'] as const;

export type AgentHost = (typeof AGENT_HOSTS)[number];
export type AgentHostTarget = AgentHost | 'all';

export interface InitAgentOptions {
  targetDir: string;
  force?: boolean;
  withProjectMcp?: boolean;
  privacyTier?: PrivacyTier;
  command?: string;
  platform?: NodeJS.Platform;
  env?: NodeJS.ProcessEnv;
}

export interface InitAgentFileAction {
  file: string;
  path: string;
  status: 'created' | 'overwritten' | 'skipped';
  backupPath: string | null;
}

export interface InitAgentResult {
  targetDir: string;
  files: InitAgentFileAction[];
}

export interface InstallAgentOptions {
  host: AgentHostTarget;
  scope?: 'user' | 'project';
  dryRun?: boolean;
  /** Effective privacy tier; omit `explicitPrivacy` when using default so Ollama can default safely. */
  privacyTier?: PrivacyTier;
  /** Whether the user explicitly requested a privacy tier flag. */
  explicitPrivacy?: boolean;
  /** Explicit workspace/vault root passed as `--workspace-root` to Pixelogy MCP (defaults safely to `~/OSI-Vault` or project `cwd`). */
  workspaceRoot?: string;
  /** Opt-in to follow symlinks strictly inside `allowedRootDir` (disabled by default, P0-PX-1 / P0-XS-1). */
  allowFollowSymlinks?: boolean;
  command?: string;
  homeDir?: string;
  cwd?: string;
  platform?: NodeJS.Platform;
  env?: NodeJS.ProcessEnv;
}

export interface HostInstallAction {
  host: AgentHost;
  configPath: string;
  format: 'json' | 'toml' | 'connector_card';
  transport: 'stdio' | 'streamable_http';
  dryRun: boolean;
  status: 'installed' | 'updated' | 'dry_run' | 'skipped_user_only';
  backupPath: string | null;
  wouldBackupPath?: string | null;
  warnings: string[];
  previewContent?: string;
  connectorCard?: Record<string, unknown>;
}

export interface InstallAgentResult {
  dryRun: boolean;
  privacyTier: PrivacyTier;
  scope: 'user' | 'project';
  actions: HostInstallAction[];
}

const AGENTS_MD_CONTENT = `# Bio-Imaging AI Agent Rules (Pixelogy V2)

This repository uses **Pixelogy** (Open Science Infra) for reproducible quantitative bio-imaging across **8 Studio Modes**, deterministic Rust/WASM/HPC compute engines, and a local Manuscript Integrity Scanner.

## Non-Negotiable Scientific Integrity & Legal Guardrails
1. **Raw Pixels Are Immutable:** Never alter, compress with lossy JPEG, or bake 8-bit display stretches into raw 12/14/16-bit sensor files before quantification.
2. **Display/Quant Firewall:** LUT, contrast min/max, and gamma changes belong exclusively to \`display_dag\` and must never feed quantitative steps.
3. **Locked Comparison Contrast:** Never independently modify contrast bounds on a locked \`DisplayGroup\`; stage proposals (\`status: "proposed"\`) for human scientist approval.
4. **Reviewer #2 Audit & Local Manuscript Integrity Scanner:** Always run \`run_reviewer2_audit\` (or \`pixelogy audit <workspace.pixelogy.json>\`) and \`pixelogy_scan_manuscript\` (or \`pixelogy scan-manuscript <files-or-dirs...>\`, which exits \`4\` on cross-panel/cross-folder duplication, dihedral rotation/flip clones, or blot splice seams) before submitting figures. Never silently waive \`ERROR\` or \`WARNING\` flags.
5. **Research Use Only (RUO) Guardrails:** All **Histology & Pathology** (IHC Ki-67/HER2/Allred/PD-L1, special stains, Cavalieri & Optical Fractionator stereology, pathology AI tumor margin / tissue retrieval / MIL / cell phenotyping / serial registration / smart wand), **Cytogenetics / DNA-FISH** (HER2/CEP17 & break-apart), and **Preclinical 3D & In Vivo** (IVIS photon flux, Micro-CT bone morphometry, 3D DICOM/NIfTI tumor volume) outputs carry a permanent **"Research Use Only - Not for Clinical Diagnosis (RUO)"** notice. Never remove or soften RUO disclaimers or present outputs as clinical diagnoses.
6. **No Pseudoreplication:** When handing off measurements to \`SigCurve\` (\`:47841\`), always aggregate by independent biological replicate / donor (\`biological_replicate_id\`, $N \\ge 2$) for SuperPlots (Lord et al., *JCB* 2020).
7. **Human-in-the-Loop Overlays:** Push AI-proposed blot lanes, band boxes, cell masks, brush classifier overlays, or ROIs strictly via \`push_proposed_overlay\` (\`status: "proposed"\`).
8. **3-Tier Air-Gapped Privacy Shield:** Strictly honor \`open_local_default\`, \`metrics_only_redaction\` (blocks all \`type: "image"\` pixel egress with \`PRIVACY_PIXEL_REDACTED\` and scrubs PHI/paths), and \`airgapped_local_only\` (zero cloud egress; loopback Ollama/vLLM only). All 21 V2 MCP tools execute 100% locally in deterministic Rust WASM and emit structured metrics/bboxes/SHA-256 digests with zero raw pixel egress by default.

## The 8 Pixelogy V2 Studio Modes
1. **Blot & Gel:** Western Blot, DNA/RNA Gel, EMSA / Gel-Shift ($K_d$), 2D-PAGE / DIGE, Cytokine Array, TLC Plate.
2. **Fluorescence & 3D:** Multi-ch Z-Stack & 3D MIP, Colocalization, Richardson-Lucy 2D/3D Deconvolution, 3D Object Segmentation & Morphometry, FRAP, RNAscope / smFISH / DNA-FISH *(RUO)*, FLIM Phasor/Decay, SMLM DBSCAN & FRC.
3. **Spatial IF & AI:** Multiplex IF Gate Tree, Ripley $K/L$, Opt-in Local ONNX (\`pixelogy_models_list\`, \`pixelogy_models_inspect\`, SPDX/SHA-256 gated), Interactive Brush-to-Train Random Forest Pixel Classifier.
4. **Histology & Pathology *(RUO)*:** H-DAB, Quantitative IHC (Ki-67, HER2 0-3+, ER/PR Allred, PD-L1 TPS/CPS), 5 Brightfield Special Stains, Unbiased Stereology (Cavalieri & Optical Fractionator), Local Pathology AI Suite (\`pixelogy_tumor_margin_bands\`, \`pixelogy_find_similar_tissue\`, \`pixelogy_slide_embeddings_mil\`, \`pixelogy_phenotype_cells\`, \`pixelogy_register_serial_slides\`, \`pixelogy_smart_tissue_wand\`).
5. **Microbiology & Plates:** Colony & Wound Scratch, Kirby-Bauer Disk Diffusion, Viral Plaque/FFU, Blue-White (X-Gal) & GFP Screening, ELISPOT/FluoroSpot, Hemocytometer, Transwell Invasion, Organoid Viability.
6. **Live, Kinetics & Behavior:** $\\Delta F/F_0$ & FRET, Miniscope CNMF-lite, Cardiomyocyte/Cilia Beat Kinetics, Overhead Arena Behavior, CASA Motility.
7. **Morphology, EM & Bioeng:** Multi-scale Frangi Vesselness, Dendritic Spine Typing, Comet Assay, TEM/SEM Suite (Mitochondria/ER-mito, Myelin g-ratio, Vesicles/NP, FFT d-spacing), Plant Root/Leaf, Microfluidic Droplets & Contact Angle.
8. **Preclinical 3D & Integrity:** Local Manuscript Integrity Scanner, IVIS Photon Flux *(RUO)*, Micro-CT Bone Morphometry & 3D Tumor Volume *(RUO)*, Sandboxed Plugin SDK.

## Recommended Tool Workflow (51 MCP Tools: 30 V1 + 21 V2)
- Stage 0 (0 vision tokens): \`sniff_format\` -> \`inspect_image\` -> \`get_provenance\` -> \`get_privacy_policy\`
- Stage 1 (~255-350 vision tokens, only when permitted by privacy tier): \`render_preview_png(maxDim=512)\`
- Stage 2 (full raw precision, V1 & V2 deterministic WASM):
  - V1 core: \`detect_lanes\`, \`quantify_bands\`, \`normalize_blot\`, \`compute_colocalization\`, \`segment_cells\`, \`compute_spatial_metrics\`
  - V2 core suite: \`pixelogy_scan_manuscript\`, \`pixelogy_deconvolve\`, \`pixelogy_objects_3d\`, \`pixelogy_vesselness\`, \`pixelogy_classify_pixels\`, \`pixelogy_molbio_analyze\`, \`pixelogy_cellbio_analyze\`, \`pixelogy_microbio_analyze\`, \`pixelogy_pathology_analyze\`, \`pixelogy_em_analyze\`, \`pixelogy_physiology_analyze\`, \`pixelogy_preclinical_analyze\`, \`pixelogy_biophysics_analyze\`, \`pixelogy_models_list\`, \`pixelogy_models_inspect\`
  - V2 pathology AI suite *(RUO)*: \`pixelogy_tumor_margin_bands\`, \`pixelogy_find_similar_tissue\`, \`pixelogy_slide_embeddings_mil\`, \`pixelogy_phenotype_cells\`, \`pixelogy_register_serial_slides\`, \`pixelogy_smart_tissue_wand\`
- Stage 3 (integrity & handoff): \`run_reviewer2_audit\` + \`pixelogy_scan_manuscript\` -> \`push_proposed_overlay\` -> \`compose_figure\` / \`handoff_sigcurve\` / \`handoff_flowcyto\`
`;

const CLAUDE_MD_CONTENT = `# CLAUDE.md - Pixelogy V2 Bio-Imaging Workspace

Follow all scientific rigor, RUO guardrails, 3-tier Air-Gapped Privacy Shield rules, and provenance constraints in [AGENTS.md](./AGENTS.md) and the full 8-mode workflow playbook in [SKILL.md](./SKILL.md).

## MCP Server Connection (51 Annotated Local Tools: 30 V1 + 21 V2)
- Server name: \`pixelogy\`
- Default local STDIO command: \`pixelogy mcp stdio\` (linked from source via \`npm link -w @pixelogy/cli -w @pixelogy/mcp-server\`)
- Metrics-Only Redaction mode: \`pixelogy mcp stdio --metrics-only\` (zero pixel blocks; PHI/path scrubbing)
- Air-Gapped Local-Only mode: \`pixelogy mcp stdio --airgapped\` (zero cloud egress; loopback Ollama/vLLM only)
- Streamable HTTP loopback bridge: \`http://127.0.0.1:${BIOSUITE_PORTS.pixelogy}/mcp\` (owner-only \`0600\` bearer token at \`~/.pixelogy/mcp-token\`)

## Quick CLI & HPC Checks
- \`pixelogy doctor --json\`: verify bridge, \`bioformats2raw\`, and local AI CLIs
- \`pixelogy audit <workspace.pixelogy.json> --json\`: exits \`4\` on saturation, gamma, splice, or pseudoreplication blockers
- \`pixelogy scan-manuscript <files-or-dirs...> --json\` (or \`pixelogy-hpc scan-manuscript <files...> --json\`): local cross-panel/cross-folder duplication & blot-splice scan; exits \`4\` on detections unless \`--allow-flagged\`
- \`pixelogy v2 <assay> [--input <file> | --fixture <id>] [--assay <sub-assay>] [--params <json>] --json\`: run any V2 engine (\`deconv\`, \`objects3d\`, \`vesselness\`, \`classify-pixels\`, \`emsa\`, \`dige\`, \`cytokine-array\`, \`tlc\`, \`fish\`, \`comet\`, \`frap\`, \`microbio\`, \`pathology\`, \`em\`, \`physio\`, \`preclinical\`, \`biophysics\`)
- \`pixelogy models list|inspect <id> --json\`: inspect commercial-safe BYO-ONNX templates (also via \`pixelogy_models_list\` and \`pixelogy_models_inspect\` MCP tools)
- \`pixelogy plugin list|validate|run\`: inspect, license-check (permissive SPDX only), and run sandboxed read-only plugins
- \`pixelogy recipe transpile <recipe.json> --target python|ijm\`: zero-lock-in export
`;

const SKILL_MD_CONTENT = `---
name: pixelogy-bioimaging
description: Full-spectrum Pixelogy V2 bio-imaging workflows across all 8 Studio Modes, 51 local MCP tools (30 V1 + 21 V2), local Manuscript Integrity Scanner, permanent RUO guardrails, and 3-tier Air-Gapped Privacy Shield.
---

# Pixelogy V2 Bio-Imaging Skill Playbook

## Privacy & RUO Operating Rules
- **3-Tier Air-Gapped Privacy Shield:** Check \`get_privacy_policy\` first. Under \`metrics_only_redaction\` or \`airgapped_local_only\`, never request raw pixel previews; rely on zero-pixel-egress V1/V2 numeric tools (\`inspect_image\`, \`pixelogy_scan_manuscript\`, \`pixelogy_models_list\`, \`pixelogy_models_inspect\`, all 12 V2 quantitative tools, and all 6 pathology AI tools), which run 100% locally in deterministic Rust WASM and scrub local paths/PHI.
- **Permanent RUO Guardrail:** Preserve the **"Research Use Only - Not for Clinical Diagnosis (RUO)"** notice on all DNA-FISH (\`pixelogy_cellbio_analyze\`), Pathology/IHC/Stereology (\`pixelogy_pathology_analyze\`), Pathology AI (\`pixelogy_tumor_margin_bands\`, \`pixelogy_find_similar_tissue\`, \`pixelogy_slide_embeddings_mil\`, \`pixelogy_phenotype_cells\`, \`pixelogy_register_serial_slides\`, \`pixelogy_smart_tissue_wand\`), and Preclinical IVIS/Micro-CT/3D Tumor (\`pixelogy_preclinical_analyze\`) outputs.

## Mode 1: Blot & Gel (Western, DNA Gel, EMSA, 2D-PAGE DIGE, Cytokine Array, TLC)
1. Western/Gel: \`inspect_image\` -> \`detect_lanes\` -> \`quantify_bands\` -> \`calibrate_mw\` -> \`normalize_blot(method="total_protein")\` -> \`run_reviewer2_audit(journalProfile="jbc")\`.
2. pStash Agarose Verification: \`match_pstash_gel\` (\`MATCH_OK\`, \`MISSING_BAND\`, \`Likely Partial Digest\`, \`SUPERCOILED_SHIFT_EXPECTED\`, \`NTC_CONTAMINATION\`).
3. V2 MolBio: \`pixelogy_molbio_analyze\` with \`assay="emsa"\` (Hill $K_d$ fit), \`"dige"\` (2D-PAGE spot matching), \`"cytokine_array"\`, or \`"tlc"\` ($R_f$ & area %).

## Mode 2: Fluorescence & 3D (Deconv, 3D Objects, Coloc, FRAP, FISH [RUO], FLIM, SMLM)
1. 2D/3D Deconvolution & 3D Morphometry: \`pixelogy_deconvolve\` (Gaussian/Gibson-Lanni PSF, TV regularization) and \`pixelogy_objects_3d\` (volume $\\mu\\text{m}^3$, Crofton surface area, sphericity).
2. CellBio: \`pixelogy_cellbio_analyze\` for \`"rnascope"\` / \`"fish"\` *(RUO: HER2/CEP17 & break-apart)*, \`"comet"\` (% Tail DNA, Olive Tail Moment), and \`"frap_traces"\` / \`"frap_stack"\` ($M_f, t_{1/2}$).
3. Biophysics: \`pixelogy_biophysics_analyze\` for \`"flim_phasor"\`, \`"flim_decay"\`, \`"smlm_dbscan"\`, and \`"smlm_frc"\` resolution.

## Mode 3: Spatial IF & AI (Multiplex IF, Brush Random Forest, Local ONNX)
1. Multiplex Spatial: \`segment_cells\` -> \`compute_spatial_metrics\` (NND + Ripley $K/L$) -> \`handoff_flowcyto\` (lossless FCS 3.1 with \`:47851\` gate back-sync).
2. Interactive Random Forest Pixel Classifier: \`pixelogy_classify_pixels\` (\`describe_features\`, \`train_and_predict\`, \`train\`, \`predict\` using ChaCha8 deterministic trees).
3. Local ONNX: inspect license-cleared opt-in models via \`pixelogy_models_list\`, \`pixelogy_models_inspect\`, or \`pixelogy models list\` and run verified Tier A models in HPC mode via \`pixelogy-hpc v2 onnx-run\`.

## Mode 4: Histology & Pathology *(Research Use Only - RUO)*
- Call \`pixelogy_pathology_analyze\` with \`assay="ihc"\` (Ki-67, HER2 0-3+, ER/PR Allred, PD-L1 TPS/CPS), \`"brightfield_stain"\` (Masson's Trichrome, Picrosirius Red, Oil Red O, Alizarin Red, SA-$\\beta$-gal), \`"stereology_cavalieri_counts"\` / \`"stereology_cavalieri_masks"\`, or \`"stereology_fractionator"\`. Always surface \`ruo_notice\`.
- Call the 6 local Pathology AI tools for invasive margin bands (\`pixelogy_tumor_margin_bands\`), patch similarity search (\`pixelogy_find_similar_tissue\`), slide-level MIL embeddings (\`pixelogy_slide_embeddings_mil\`), cell phenotyping (\`pixelogy_phenotype_cells\`), serial-section registration (\`pixelogy_register_serial_slides\`), and smart tissue selection (\`pixelogy_smart_tissue_wand\`). Always preserve \`ruo_notice\`.

## Mode 5: Microbiology & Plates
- Call \`pixelogy_microbio_analyze\` with \`"kirby_bauer"\`, \`"viral_plaque"\` (PFU/FFU per mL), \`"colony_xgal"\`, \`"colony_gfp"\`, \`"elispot"\`, \`"hemocytometer"\`, \`"transwell"\`, or \`"organoid"\`.

## Mode 6: Live, Kinetics & Behavior
- Call \`pixelogy_physiology_analyze\` with \`"beat_kinetics"\` (BPM, relaxation $t_{90}$, arrhythmia CV%), \`"arena_behavior"\` (zone dwell, speed, freezing %), \`"casa_tracks"\` / \`"casa_stack"\` (VCL/VSL/VAP), or \`"miniscope_cnmf"\`.

## Mode 7: Morphology, EM & Bioengineering
- Vesselness: \`pixelogy_vesselness\` (2D/3D Frangi tubeness).
- TEM/SEM: \`pixelogy_em_analyze\` (\`"mitochondria"\`, \`"myelin_gratio"\`, \`"vesicles"\`, \`"fft_dspacing"\`).
- Neuro/Plant/Microfluidics: \`pixelogy_physiology_analyze\` (\`"dendritic_spines"\`, \`"plant_morphology"\`, \`"microfluidic_droplets"\`, \`"contact_angle"\`).

## Mode 8: Preclinical 3D *(RUO)*, Local Manuscript Integrity Scanner & Plugins
1. **Local Manuscript Integrity Scanner (100% Air-Gapped):** Call \`pixelogy_scan_manuscript\` (or CLI \`pixelogy scan-manuscript <files-or-dirs...>\`, which exits \`4\` on flagged panels) to detect exact/rotated/flipped/cropped cross-panel or cross-folder duplicates and Western blot splice seams without sending pixels to any cloud service.
2. **Preclinical 3D *(RUO)*:** Call \`pixelogy_preclinical_analyze\` for \`"ivis_flux"\`, \`"micro_ct_bone"\` (BV/TV, Tb.Th, BMD), and \`"tumor_volume_3d"\` (RECIST 3D). Always preserve \`ruo_notice\`.
3. **Sandboxed Plugins & Publication Export:** Manage read-only plugins via \`pixelogy plugin list|validate|run\`; compose publication figures via \`compose_figure\` / \`export_figure_package\` and export zero-lock-in code via \`transpile_recipe(target="python" | "ijm")\`.
`;

function findLocalBuiltCliEntrypoint(): string | null {
  try {
    const here = path.dirname(fileURLToPath(import.meta.url));
    const candidates = [
      path.resolve(here, 'index.js'),
      path.resolve(here, '..', 'dist', 'index.js'),
    ];
    for (const candidate of candidates) {
      try {
        if (fs.statSync(candidate).isFile()) {
          return candidate;
        }
      } catch {
        // continue
      }
    }
  } catch {
    // ignore
  }
  return null;
}

function isExecutableOnPath(candidate: string, platform: NodeJS.Platform): boolean {
  try {
    const stat = fs.statSync(candidate);
    if (!stat.isFile()) return false;
    if (platform === 'win32') return true;
    fs.accessSync(candidate, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function findGlobalExecutableOnPath(
  name: string,
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
): string | null {
  const pathVal = env.PATH ?? env.Path ?? '';
  if (!pathVal.trim()) return null;
  const sep = platform === 'win32' ? ';' : ':';
  const exts =
    platform === 'win32'
      ? (env.PATHEXT ?? '.EXE;.CMD;.BAT').split(';').filter((e) => e.trim().length > 0)
      : [''];

  for (const rawDir of pathVal.split(sep)) {
    const dir = rawDir.trim();
    if (!dir || !path.isAbsolute(dir)) continue;
    // Skip ephemeral npx cache directories so GUI hosts never pin a transient _npx path
    if (/[\\/]_npx[\\/]/.test(dir)) continue;
    for (const ext of exts) {
      const candidate = path.join(dir, `${name}${ext}`);
      if (isExecutableOnPath(candidate, platform)) {
        return candidate;
      }
    }
  }
  return null;
}

export function resolveMcpCommandInvocation(options?: {
  explicitCommand?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
}): { command: string; stdioArgs: string[]; httpArgsPrefix: string[] } {
  if (options?.explicitCommand && options.explicitCommand.trim().length > 0) {
    const cmd = options.explicitCommand.trim();
    return {
      command: cmd,
      stdioArgs: ['mcp', 'stdio'],
      httpArgsPrefix: ['mcp', 'http'],
    };
  }
  const env = options?.env ?? process.env;
  const platform = options?.platform ?? process.platform;
  const resolvedPixelogy = findGlobalExecutableOnPath('pixelogy', env, platform);
  if (resolvedPixelogy) {
    return {
      command: resolvedPixelogy,
      stdioArgs: ['mcp', 'stdio'],
      httpArgsPrefix: ['mcp', 'http'],
    };
  }
  // Fall back to the absolute local Node binary + built CLI entrypoint so GUI AI
  // hosts (Claude Desktop, Antigravity, Codex) work reliably with zero npmjs.com
  // registry dependency and no minimal-PATH ENOENT failures.
  const localEntry = findLocalBuiltCliEntrypoint();
  if (localEntry) {
    return {
      command: process.execPath,
      stdioArgs: [localEntry, 'mcp', 'stdio'],
      httpArgsPrefix: [localEntry, 'mcp', 'http'],
    };
  }
  return {
    command: 'pixelogy',
    stdioArgs: ['mcp', 'stdio'],
    httpArgsPrefix: ['mcp', 'http'],
  };
}

function privacyFlagSlug(tier: PrivacyTier): 'open' | 'metrics_only' | 'airgapped' {
  if (tier === 'metrics_only_redaction') return 'metrics_only';
  if (tier === 'airgapped_local_only') return 'airgapped';
  return 'open';
}

export function quoteShellArg(arg: string, platform: NodeJS.Platform = process.platform): string {
  const sanitized = arg.replace(/[\0\r\n]/g, '');
  if (platform === 'win32') {
    // Double-quote safely for Windows cmd/PowerShell command lines, escaping embedded quotes,
    // trailing backslashes before quotes, and `%` environment variable expansion tokens.
    const escaped = sanitized
      .replace(/(\\*)"/g, '$1$1\\"')
      .replace(/(\\+)$/g, '$1$1')
      .replace(/%/g, '%%');
    return `"${escaped}"`;
  }
  return `'${sanitized.replace(/'/g, "'\\''")}'`;
}

function isPathContainedInDir(candidate: string, baseDir: string): boolean {
  const rel = path.relative(path.resolve(baseDir), path.resolve(candidate));
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function validateEnvConfigDirOverride(
  rawDir: string,
  envVarName: string,
  homeDir: string,
): string {
  const resolved = path.resolve(rawDir);
  const realCandidate = fs.existsSync(resolved) ? fs.realpathSync(resolved) : resolved;
  const resolvedHome = path.resolve(homeDir);
  const realHome = fs.existsSync(resolvedHome) ? fs.realpathSync(resolvedHome) : resolvedHome;
  const osHome = path.resolve(os.homedir());
  const realOsHome = fs.existsSync(osHome) ? fs.realpathSync(osHome) : osHome;
  const resolvedTmp = path.resolve(os.tmpdir());
  const realTmp = fs.existsSync(resolvedTmp) ? fs.realpathSync(resolvedTmp) : resolvedTmp;

  const parsedResolved = path.parse(resolved);
  const parsedReal = path.parse(realCandidate);
  if (resolved === parsedResolved.root || realCandidate === parsedReal.root) {
    throw new Error(
      `FORBIDDEN_CONFIG_ROOT: Refusing filesystem root "${rawDir}" for ${envVarName}.`,
    );
  }
  const forbiddenExact = new Set([
    '/tmp',
    '/private/tmp',
    '/var',
    '/private/var',
    '/usr',
    '/bin',
    '/sbin',
    '/System',
    resolvedTmp,
    realTmp,
  ]);
  if (forbiddenExact.has(resolved) || forbiddenExact.has(realCandidate)) {
    throw new Error(
      `FORBIDDEN_CONFIG_ROOT: Refusing shared/system directory "${rawDir}" for ${envVarName}.`,
    );
  }
  for (const sysPrefix of ['/etc', '/private/etc']) {
    if (isPathContainedInDir(resolved, sysPrefix) || isPathContainedInDir(realCandidate, sysPrefix)) {
      throw new Error(
        `FORBIDDEN_CONFIG_ROOT: Refusing system directory "${rawDir}" for ${envVarName}.`,
      );
    }
  }
  for (const h of [resolvedHome, realHome, osHome, realOsHome]) {
    for (const secretSub of ['.ssh', '.aws', '.gnupg']) {
      const secretDir = path.join(h, secretSub);
      if (isPathContainedInDir(resolved, secretDir) || isPathContainedInDir(realCandidate, secretDir)) {
        throw new Error(
          `FORBIDDEN_CONFIG_ROOT: Refusing credential directory "${rawDir}" for ${envVarName}.`,
        );
      }
    }
  }
  return resolved;
}

/**
 * Strip JSONC `//` line comments, `/* ... * /` block comments, and trailing commas outside
 * string literals so VS Code / Cursor / Windsurf / Claude JSONC config files merge cleanly (P1-XS-2).
 */
export function stripJsoncCommentsAndTrailingCommas(input: string): string {
  let noComments = '';
  let inString = false;
  let escaped = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i]!;
    const next = input[i + 1];
    if (inString) {
      noComments += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      noComments += ch;
      continue;
    }
    if (ch === '/' && next === '/') {
      i += 2;
      while (i < input.length && input[i] !== '\n') i += 1;
      if (i < input.length && input[i] === '\n') noComments += '\n';
      continue;
    }
    if (ch === '/' && next === '*') {
      const end = input.indexOf('*/', i + 2);
      if (end < 0) {
        throw new Error('Unterminated /* ... */ comment in MCP JSON config.');
      }
      i = end + 1;
      continue;
    }
    noComments += ch;
  }

  let out = '';
  inString = false;
  escaped = false;
  for (let i = 0; i < noComments.length; i += 1) {
    const ch = noComments[i]!;
    if (inString) {
      out += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      continue;
    }
    if (ch === ',') {
      let j = i + 1;
      while (j < noComments.length && /\s/.test(noComments[j]!)) j += 1;
      if (j < noComments.length && (noComments[j] === '}' || noComments[j] === ']')) {
        continue;
      }
    }
    out += ch;
  }
  return out;
}

/**
 * Validates a workspace/vault root for MCP registration and server startup (P0-XS-2):
 * refuses empty roots, filesystem root (`/` or `C:\`), `$HOME`, bare `/tmp`/`os.tmpdir()`,
 * and sensitive system/credential directories (`/etc`, `~/.ssh`, `~/.aws`, `~/.gnupg`).
 */
export function validateSafeWorkspaceRoot(rawRoot: string, homeDir = os.homedir()): string {
  if (typeof rawRoot !== 'string' || rawRoot.trim().length === 0) {
    throw new Error('FORBIDDEN_WORKSPACE_ROOT: Workspace root must not be empty.');
  }
  const resolved = path.resolve(rawRoot);
  const realCandidate = fs.existsSync(resolved) ? fs.realpathSync(resolved) : resolved;
  const resolvedHome = path.resolve(homeDir);
  const realHome = fs.existsSync(resolvedHome) ? fs.realpathSync(resolvedHome) : resolvedHome;
  const osHome = path.resolve(os.homedir());
  const realOsHome = fs.existsSync(osHome) ? fs.realpathSync(osHome) : osHome;
  const resolvedTmp = path.resolve(os.tmpdir());
  const realTmp = fs.existsSync(resolvedTmp) ? fs.realpathSync(resolvedTmp) : resolvedTmp;

  const parsedResolved = path.parse(resolved);
  const parsedReal = path.parse(realCandidate);
  if (resolved === parsedResolved.root || realCandidate === parsedReal.root) {
    throw new Error(
      `FORBIDDEN_WORKSPACE_ROOT: Refusing filesystem root "${rawRoot}" as MCP workspace root.`,
    );
  }
  if (
    resolved === resolvedHome ||
    realCandidate === realHome ||
    resolved === osHome ||
    realCandidate === realOsHome
  ) {
    throw new Error(
      `FORBIDDEN_WORKSPACE_ROOT: Refusing user home directory "${rawRoot}" as MCP workspace root; use a dedicated workspace or ~/OSI-Vault.`,
    );
  }
  const forbiddenExact = new Set([
    '/tmp',
    '/private/tmp',
    '/var',
    '/private/var',
    '/etc',
    '/private/etc',
    '/usr',
    '/bin',
    '/sbin',
    '/System',
    resolvedTmp,
    realTmp,
  ]);
  if (forbiddenExact.has(resolved) || forbiddenExact.has(realCandidate)) {
    throw new Error(
      `FORBIDDEN_WORKSPACE_ROOT: Refusing shared/system directory "${rawRoot}" as MCP workspace root.`,
    );
  }
  for (const secretSub of ['.ssh', '.aws', '.gnupg']) {
    for (const h of [resolvedHome, realHome, osHome, realOsHome]) {
      const secretDir = path.join(h, secretSub);
      if (
        resolved === secretDir ||
        resolved.startsWith(`${secretDir}${path.sep}`) ||
        realCandidate === secretDir ||
        realCandidate.startsWith(`${secretDir}${path.sep}`)
      ) {
        throw new Error(
          `FORBIDDEN_WORKSPACE_ROOT: Refusing credential directory "${rawRoot}" as MCP workspace root.`,
        );
      }
    }
  }
  return resolved;
}

export function surgicalMergeJsonMcpServer(
  existingText: string | null,
  serverKey: string,
  serverEntry: Record<string, unknown>,
): string {
  if (serverKey === '__proto__' || serverKey === 'constructor' || serverKey === 'prototype') {
    throw new Error(`Invalid MCP server key "${serverKey}".`);
  }
  let root: Record<string, unknown> = {};
  if (existingText && existingText.trim().length > 0) {
    const cleaned = stripJsoncCommentsAndTrailingCommas(existingText);
    const parsed = JSON.parse(cleaned) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Existing MCP config JSON root must be an object.');
    }
    root = { ...(parsed as Record<string, unknown>) };
  }
  if (
    Object.hasOwn(root, 'mcpServers') &&
    root.mcpServers !== undefined &&
    (root.mcpServers === null ||
      typeof root.mcpServers !== 'object' ||
      Array.isArray(root.mcpServers))
  ) {
    throw new Error(
      'Existing MCP config "mcpServers" property must be a JSON object; refusing to wipe non-object value.',
    );
  }
  const existingServers: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  if (Object.hasOwn(root, 'mcpServers') && root.mcpServers && typeof root.mcpServers === 'object') {
    for (const [k, v] of Object.entries(root.mcpServers as Record<string, unknown>)) {
      if (k !== '__proto__' && k !== 'constructor' && k !== 'prototype') {
        existingServers[k] = v;
      }
    }
  }
  existingServers[serverKey] = serverEntry;
  root.mcpServers = { ...existingServers };
  return `${JSON.stringify(root, null, 2)}\n`;
}

export function initAgentProject(options: InitAgentOptions): InitAgentResult {
  const targetDir = validateSafeWorkspaceRoot(options.targetDir);
  assertNoSymlinkComponents(targetDir);
  fs.mkdirSync(targetDir, { recursive: true });

  const candidates: Array<{
    file: string;
    content: string;
    validate?: (s: string) => void;
    surgicalJsonMergeEntry?: Record<string, unknown>;
  }> = [
    { file: 'AGENTS.md', content: AGENTS_MD_CONTENT },
    { file: 'CLAUDE.md', content: CLAUDE_MD_CONTENT },
    { file: 'SKILL.md', content: SKILL_MD_CONTENT },
  ];

  if (options.withProjectMcp) {
    const invocation = resolveMcpCommandInvocation({
      explicitCommand: options.command,
      env: options.env,
      platform: options.platform,
    });
    const envBlock =
      options.privacyTier && options.privacyTier !== 'open_local_default'
        ? { PIXELOGY_PRIVACY_MODE: options.privacyTier }
        : undefined;
    const serverEntry: Record<string, unknown> = {
      command: invocation.command,
      args: [...invocation.stdioArgs, '--workspace-root', targetDir],
      ...(envBlock ? { env: envBlock } : {}),
    };
    candidates.push({
      file: '.mcp.json',
      content: surgicalMergeJsonMcpServer(null, 'pixelogy', serverEntry),
      surgicalJsonMergeEntry: serverEntry,
      validate: (s) => {
        JSON.parse(s);
      },
    });
  }

  const files: InitAgentFileAction[] = [];
  for (const item of candidates) {
    const fullPath = path.join(targetDir, item.file);
    // Reject any symlinks inside targetDir before reading or writing (P0-PX-1)
    assertPathContainedInRoot(fullPath, targetDir);
    let existed = false;
    try {
      const st = fs.lstatSync(fullPath);
      if (st.isSymbolicLink()) {
        throw new Error(`SYMLINK_REFUSED: Refusing symlink "${fullPath}".`);
      }
      existed = true;
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
        throw err;
      }
      existed = false;
    }
    if (existed && !options.force) {
      files.push({
        file: item.file,
        path: fullPath,
        status: 'skipped',
        backupPath: null,
      });
      continue;
    }

    // Preserve sibling MCP servers when merging into an existing `.mcp.json`
    const finalContent =
      existed && item.surgicalJsonMergeEntry
        ? surgicalMergeJsonMcpServer(
            readRegularFileNoFollow(fullPath).toString('utf8'),
            'pixelogy',
            item.surgicalJsonMergeEntry,
          )
        : item.content;

    const res = writeFileAtomicWithBackup(fullPath, finalContent, {
      dirMode: 0o700,
      fileMode: item.file === '.mcp.json' ? 0o600 : 0o644,
      validate: item.validate,
      allowedRootDir: targetDir,
    });
    files.push({
      file: item.file,
      path: res.targetPath,
      status: res.overwritten ? 'overwritten' : 'created',
      backupPath: res.backupPath,
    });
  }

  return { targetDir, files };
}

function resolveClaudeDesktopConfigPath(
  homeDir: string,
  platform: NodeJS.Platform,
  env: NodeJS.ProcessEnv,
): string {
  if (platform === 'darwin') {
    return path.join(
      homeDir,
      'Library',
      'Application Support',
      'Claude',
      'claude_desktop_config.json',
    );
  }
  if (platform === 'win32') {
    const localAppData =
      env.LOCALAPPDATA && env.LOCALAPPDATA.trim().length > 0
        ? validateEnvConfigDirOverride(env.LOCALAPPDATA, 'LOCALAPPDATA', homeDir)
        : path.join(homeDir, 'AppData', 'Local');
    const msixPath = path.join(
      localAppData,
      'Packages',
      'Claude_pzs8sxrjxfjjc',
      'LocalCache',
      'Roaming',
      'Claude',
      'claude_desktop_config.json',
    );
    if (fs.existsSync(path.dirname(msixPath))) {
      return msixPath;
    }
    const appData =
      env.APPDATA && env.APPDATA.trim().length > 0
        ? validateEnvConfigDirOverride(env.APPDATA, 'APPDATA', homeDir)
        : path.join(homeDir, 'AppData', 'Roaming');
    return path.join(appData, 'Claude', 'claude_desktop_config.json');
  }
  return path.join(homeDir, '.config', 'Claude', 'claude_desktop_config.json');
}

export function isProjectScopedHost(host: AgentHost): boolean {
  return (PROJECT_SCOPED_HOSTS as readonly string[]).includes(host);
}

export function installAgentHosts(options: InstallAgentOptions): InstallAgentResult {
  const scope = options.scope ?? 'user';
  const dryRun = Boolean(options.dryRun);
  const allowFollowSymlinks = Boolean(options.allowFollowSymlinks);
  const privacyTier: PrivacyTier = options.privacyTier ?? 'metrics_only_redaction';
  const explicitPrivacy = Boolean(options.explicitPrivacy);
  const homeDir = path.resolve(options.homeDir ?? os.homedir());
  const cwd = path.resolve(options.cwd ?? process.cwd());
  const platform = options.platform ?? process.platform;
  const env = options.env ?? process.env;

  if (scope === 'project') {
    validateSafeWorkspaceRoot(cwd, homeDir);
  }
  const effectiveWorkspaceRoot = options.workspaceRoot
    ? validateSafeWorkspaceRoot(options.workspaceRoot, homeDir)
    : scope === 'project'
      ? cwd
      : validateSafeWorkspaceRoot(path.join(homeDir, 'OSI-Vault'), homeDir);

  if (!dryRun && !fs.existsSync(effectiveWorkspaceRoot)) {
    assertNoSymlinkComponents(effectiveWorkspaceRoot);
    fs.mkdirSync(effectiveWorkspaceRoot, { recursive: true, mode: 0o700 });
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(effectiveWorkspaceRoot, 0o700);
      } catch {
        // ignore on restricted filesystems
      }
    }
  }

  const invocation = resolveMcpCommandInvocation({
    explicitCommand: options.command,
    env,
    platform,
  });
  const command = invocation.command;
  const scopedStdioArgs = [...invocation.stdioArgs, '--workspace-root', effectiveWorkspaceRoot];

  if (scope === 'project' && options.host !== 'all' && !isProjectScopedHost(options.host)) {
    throw new Error(
      `Host "${options.host}" supports only user-level configuration (--scope user); refusing to write into home directory under --scope project.`,
    );
  }

  const targetHosts: AgentHost[] =
    options.host === 'all' ? [...AGENT_HOSTS] : [options.host];

  const envMap: Record<string, string> | undefined =
    privacyTier !== 'open_local_default'
      ? { PIXELOGY_PRIVACY_MODE: privacyTier }
      : undefined;

  const stdioServerEntry: Record<string, unknown> = {
    command,
    args: scopedStdioArgs,
    ...(envMap ? { env: envMap } : {}),
  };

  const actions: HostInstallAction[] = [];

  for (const host of targetHosts) {
    // Under `--scope project --host all`, never mutate user home directory for user-only hosts
    if (scope === 'project' && !isProjectScopedHost(host)) {
      actions.push({
        host,
        configPath: '',
        format: host === 'chatgpt' ? 'connector_card' : 'json',
        transport: host === 'chatgpt' ? 'streamable_http' : 'stdio',
        dryRun,
        status: 'skipped_user_only',
        backupPath: null,
        warnings: [
          `Skipped user-only host "${host}" under --scope project (use --scope user to configure).`,
        ],
      });
      continue;
    }

    if (host === 'claude-code' || host === 'claude-desktop' || host === 'antigravity') {
      const warnings: string[] = [];
      let configPath: string;
      if (host === 'claude-code') {
        configPath =
          scope === 'project'
            ? path.join(cwd, '.mcp.json')
            : path.join(homeDir, '.claude.json');
      } else if (host === 'claude-desktop') {
        configPath = resolveClaudeDesktopConfigPath(homeDir, platform, env);
      } else {
        configPath =
          scope === 'project'
            ? path.join(cwd, '.agents', 'mcp_config.json')
            : path.join(homeDir, '.gemini', 'config', 'mcp_config.json');
        const legacyPath = path.join(homeDir, '.gemini', 'antigravity', 'mcp_config.json');
        if (scope === 'user' && fs.existsSync(legacyPath)) {
          warnings.push(
            `Detected legacy Antigravity config at ${legacyPath}; preserved untouched while updating unified ${configPath}.`,
          );
        }
      }

      const configDir = path.dirname(configPath);
      const allowedRootDir =
        scope === 'project' ? cwd : isPathContainedInDir(configDir, homeDir) ? homeDir : configDir;
      assertPathContainedInRoot(configPath, allowedRootDir, { allowFollowSymlinks });

      let existed = false;
      try {
        const st = fs.lstatSync(configPath);
        if (st.isSymbolicLink() && !allowFollowSymlinks) {
          throw new Error(`SYMLINK_REFUSED: Refusing symlink config target "${configPath}".`);
        }
        existed = allowFollowSymlinks ? fs.existsSync(configPath) : true;
      } catch (err) {
        if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
          throw err;
        }
        existed = false;
      }
      const existingText = existed
        ? allowFollowSymlinks
          ? fs.readFileSync(configPath, 'utf8')
          : readRegularFileNoFollow(configPath).toString('utf8')
        : null;
      const merged = surgicalMergeJsonMcpServer(existingText, 'pixelogy', stdioServerEntry);

      if (dryRun) {
        actions.push({
          host,
          configPath,
          format: 'json',
          transport: 'stdio',
          dryRun: true,
          status: 'dry_run',
          backupPath: null,
          wouldBackupPath: existed ? computeBackupPath(configPath) : null,
          warnings,
          previewContent: merged,
        });
      } else {
        const writeRes = writeFileAtomicWithBackup(configPath, merged, {
          dirMode: 0o700,
          fileMode: 0o600,
          allowedRootDir,
          allowFollowSymlinks,
          validate: (s) => {
            JSON.parse(s);
          },
        });
        actions.push({
          host,
          configPath: writeRes.targetPath,
          format: 'json',
          transport: 'stdio',
          dryRun: false,
          status: writeRes.overwritten ? 'updated' : 'installed',
          backupPath: writeRes.backupPath,
          warnings,
        });
      }
      continue;
    }

    if (host === 'codex') {
      const codexHome =
        scope === 'user' && env.CODEX_HOME && env.CODEX_HOME.trim().length > 0
          ? validateEnvConfigDirOverride(env.CODEX_HOME, 'CODEX_HOME', homeDir)
          : path.join(homeDir, '.codex');
      const configPath =
        scope === 'project'
          ? path.join(cwd, '.codex', 'config.toml')
          : path.join(codexHome, 'config.toml');

      const allowedRootDir =
        scope === 'project' ? cwd : isPathContainedInDir(codexHome, homeDir) ? homeDir : codexHome;
      assertPathContainedInRoot(configPath, allowedRootDir, { allowFollowSymlinks });

      let existed = false;
      try {
        const st = fs.lstatSync(configPath);
        if (st.isSymbolicLink() && !allowFollowSymlinks) {
          throw new Error(`SYMLINK_REFUSED: Refusing symlink config target "${configPath}".`);
        }
        existed = allowFollowSymlinks ? fs.existsSync(configPath) : true;
      } catch (err) {
        if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
          throw err;
        }
        existed = false;
      }
      const existingToml = existed
        ? allowFollowSymlinks
          ? fs.readFileSync(configPath, 'utf8')
          : readRegularFileNoFollow(configPath).toString('utf8')
        : '';
      const mergedToml = mergeCodexTomlMcpServer(existingToml, 'pixelogy', {
        command,
        args: scopedStdioArgs,
        env: envMap,
        ...(explicitPrivacy && privacyTier === 'open_local_default'
          ? { removeEnvKeys: ['PIXELOGY_PRIVACY_MODE'] }
          : {}),
      });

      if (dryRun) {
        actions.push({
          host,
          configPath,
          format: 'toml',
          transport: 'stdio',
          dryRun: true,
          status: 'dry_run',
          backupPath: null,
          wouldBackupPath: existed ? computeBackupPath(configPath) : null,
          warnings: [],
          previewContent: mergedToml,
        });
      } else {
        const writeRes = writeFileAtomicWithBackup(configPath, mergedToml, {
          dirMode: 0o700,
          fileMode: 0o600,
          allowedRootDir,
          allowFollowSymlinks,
          validate: validateTomlStructure,
        });
        actions.push({
          host,
          configPath: writeRes.targetPath,
          format: 'toml',
          transport: 'stdio',
          dryRun: false,
          status: writeRes.overwritten ? 'updated' : 'installed',
          backupPath: writeRes.backupPath,
          warnings: [],
        });
      }
      continue;
    }

    if (host === 'chatgpt') {
      const warnings: string[] = [];
      if (privacyTier === 'open_local_default') {
        warnings.push(
          'Cloud ChatGPT Connectors may transmit image blocks unless started with --privacy metrics_only. Pixelogy never auto-creates public tunnels.',
        );
      }
      if (privacyTier === 'airgapped_local_only') {
        warnings.push(
          'airgapped_local_only is active: remote cloud ChatGPT Connectors are incompatible with strict air-gapping; prefer local Ollama.',
        );
      }

      const cardPath = path.join(homeDir, '.pixelogy', 'chatgpt-connector-card.json');
      assertPathContainedInRoot(cardPath, homeDir, { allowFollowSymlinks });
      const startCommand = [
        quoteShellArg(command, platform),
        ...invocation.httpArgsPrefix.map((a) => quoteShellArg(a, platform)),
        '--port',
        String(BIOSUITE_PORTS.pixelogy),
        '--privacy',
        privacyFlagSlug(privacyTier),
        '--workspace-root',
        quoteShellArg(effectiveWorkspaceRoot, platform),
      ].join(' ');
      const connectorCard = {
        schemaVersion: 'pixelogy-chatgpt-connector-v1',
        host: 'chatgpt',
        transport: 'streamable_http',
        endpointUrl: `http://127.0.0.1:${BIOSUITE_PORTS.pixelogy}/mcp`,
        startCommand,
        auth: {
          type: 'bearer',
          tokenFile: path.join(homeDir, '.pixelogy', 'mcp-token'),
          header: 'Authorization: Bearer <token-from-mcp-token>',
        },
        setupSteps: [
          '1. Start Pixelogy Streamable HTTP MCP server locally.',
          '2. In ChatGPT Settings -> Apps / Connectors -> Developer Mode -> Add Custom MCP Server.',
          `3. Enter URL http://127.0.0.1:${BIOSUITE_PORTS.pixelogy}/mcp (or your enterprise HTTPS loopback gateway) and paste the 0600 bearer token.`,
        ],
        privacyTier,
        publicTunnelAutoCreated: false,
      };
      const serialized = `${JSON.stringify(connectorCard, null, 2)}\n`;
      const existed = fs.existsSync(cardPath);

      if (dryRun) {
        actions.push({
          host,
          configPath: cardPath,
          format: 'connector_card',
          transport: 'streamable_http',
          dryRun: true,
          status: 'dry_run',
          backupPath: null,
          wouldBackupPath: existed ? computeBackupPath(cardPath) : null,
          warnings,
          previewContent: serialized,
          connectorCard,
        });
      } else {
        const writeRes = writeFileAtomicWithBackup(cardPath, serialized, {
          dirMode: 0o700,
          fileMode: 0o600,
          allowedRootDir: homeDir,
          allowFollowSymlinks,
          validate: (s) => {
            JSON.parse(s);
          },
        });
        actions.push({
          host,
          configPath: writeRes.targetPath,
          format: 'connector_card',
          transport: 'streamable_http',
          dryRun: false,
          status: writeRes.overwritten ? 'updated' : 'installed',
          backupPath: writeRes.backupPath,
          warnings,
          connectorCard,
        });
      }
      continue;
    }

    if (host === 'ollama') {
      const bridgePath = path.join(homeDir, '.pixelogy', 'ollama-bridge.json');
      assertPathContainedInRoot(bridgePath, homeDir, { allowFollowSymlinks });
      // Respect user's explicit --privacy tier (never upgrade metrics_only to airgapped,
      // which would re-enable pixel egress to local Ollama). Only default Ollama to
      // airgapped_local_only when no explicit privacy tier was requested.
      const effectiveOllamaTier: PrivacyTier = explicitPrivacy
        ? privacyTier
        : 'airgapped_local_only';
      const ollamaSlug = privacyFlagSlug(effectiveOllamaTier);
      const ollamaEnv: Record<string, string> = {
        PIXELOGY_PRIVACY_MODE: effectiveOllamaTier,
        ...(effectiveOllamaTier !== 'metrics_only_redaction'
          ? { PIXELOGY_LOCAL_VISION_ENDPOINT: 'http://127.0.0.1:11434' }
          : {}),
      };

      const ollamaProfile = {
        schemaVersion: 'pixelogy-ollama-mcp-v1',
        ollamaHost: 'http://127.0.0.1:11434',
        defaultModel: 'qwen2.5vl:7b',
        recommendedVisionModels: [
          'qwen2.5vl:7b',
          'qwen3-vl',
          'gemma3:12b',
          'llama3.2-vision',
        ],
        num_ctx: 16384,
        airgappedCompatible: true,
        mcpServer: {
          transport: 'stdio',
          command,
          args: [...scopedStdioArgs, '--privacy', ollamaSlug],
          env: ollamaEnv,
        },
      };
      const serialized = `${JSON.stringify(ollamaProfile, null, 2)}\n`;
      const existed = fs.existsSync(bridgePath);

      if (dryRun) {
        actions.push({
          host,
          configPath: bridgePath,
          format: 'json',
          transport: 'stdio',
          dryRun: true,
          status: 'dry_run',
          backupPath: null,
          wouldBackupPath: existed ? computeBackupPath(bridgePath) : null,
          warnings: [],
          previewContent: serialized,
        });
      } else {
        const writeRes = writeFileAtomicWithBackup(bridgePath, serialized, {
          dirMode: 0o700,
          fileMode: 0o600,
          allowedRootDir: homeDir,
          allowFollowSymlinks,
          validate: (s) => {
            JSON.parse(s);
          },
        });
        actions.push({
          host,
          configPath: writeRes.targetPath,
          format: 'json',
          transport: 'stdio',
          dryRun: false,
          status: writeRes.overwritten ? 'updated' : 'installed',
          backupPath: writeRes.backupPath,
          warnings: [],
        });
      }
    }
  }

  return {
    dryRun,
    privacyTier,
    scope,
    actions,
  };
}
