/**
 * Grounded structured content for the Pixelogy v0.3.0 Interactive Guide Book.
 *
 * Every benchmark value, model pack entry, MCP tool name, CLI command, and codec tier in this
 * module is transcribed directly from audited repository sources:
 * - docs/benchmarks/audited_benchmark_data.json
 * - docs/benchmarks/VV_MASTER_VERDICT.json
 * - packages/pixelogy-core/src/models/catalog.ts
 * - packages/mcp-server/src/{tools,v2-tools,v2-pathology-ai-tools,v3-tools}.ts
 * - crates/pixelogy-codecs/src/types.rs
 * - crates/pixelogy-cli/src/{lib,v2_commands,study_cli}.rs
 */

import type { ClockTask, GuardrailAssay } from './interactive-labs'

/* ------------------------------------------------------------------ Media theater */

export interface MediaClip {
  readonly id: string
  readonly title: string
  readonly badge: string
  readonly meta: string
  readonly kind: 'video' | 'webp'
  readonly src: string
  readonly poster: string
  readonly caption: string
}

export const MEDIA_CLIPS: readonly MediaClip[] = [
  {
    id: 'walkthrough-mp4',
    title: 'Walkthrough Video',
    badge: 'HD · MP4',
    meta: 'End-to-end tour',
    kind: 'video',
    src: './media/pixelogy-guide-walkthrough.mp4',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      'Guided tour of Pixelogy v0.3.0: Display != Quantification firewall, blot densitometry, 16-bit 3D confocal stacks, 16 pinned ONNX packs, local manuscript screening, and Slurm HPC parity.',
  },
  {
    id: 'launch-showcase',
    title: 'Launch Showcase',
    badge: 'v0.3.0',
    meta: 'Studio overview',
    kind: 'webp',
    src: './media/pixelogy-commercial.webp',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      'Pixelogy Studio across all 8 modes: 31.9 MiB macOS desktop app, WebGPU browser studio, static Slurm HPC binary, and 58 MCP AI tools running bit-identical pure-Rust math.',
  },
  {
    id: 'demo-3d-volume',
    title: '3D Volume & Nuclei',
    badge: 'Mode 2',
    meta: 'Confocal Z-stack',
    kind: 'webp',
    src: './media/demo-3d-volume-nuclei.webp',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      '16-bit confocal Z-stack inspection with orthogonal views, MIP/Sum projections, and 3D volumetric nuclear segmentation (35/35 exact count on held-out BBBC024 stacks with pixelogy-nuclei-3d).',
  },
  {
    id: 'demo-dense-nuclei',
    title: 'Dense Nuclei & Proofread',
    badge: 'Track A MIT',
    meta: 'ONNX + brush edit',
    kind: 'webp',
    src: './media/demo-dense-nuclei-proofread.webp',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      'First-party MIT MobileUNetV2 nuclear segmentation (6.7 MiB FP32 / 3.4 MiB FP16) with interactive proofreading, split/merge editing, and instant morphology measurements.',
  },
  {
    id: 'demo-sam-linked',
    title: 'SAM 2.1 & Linked Plot',
    badge: 'Interactive',
    meta: 'Prompt + scatter',
    kind: 'webp',
    src: './media/demo-sam-linked-plot.webp',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      'Apache-2.0 Meta SAM 2.1 Hiera-Tiny interactive box and point prompting (0.910 mean IoU across 20 held-out nuclei) synchronized with live single-cell scatter plots.',
  },
  {
    id: 'demo-model-zoo',
    title: 'Model Zoo & Spatial',
    badge: 'Mode 3',
    meta: '16 packs + Visium',
    kind: 'webp',
    src: './media/demo-model-zoo-spatial.webp',
    poster: './media/pixelogy-commercial-poster.png',
    caption:
      'Opt-in Model Zoo with 16 pinned Hugging Face ONNX packs (commit 9a3455f9, zero bundled weights), BioImage.IO rdf.yaml import, and native 10x Visium / AnnData .h5ad / SpatialData .zarr gene overlays.',
  },
]

/* ------------------------------------------------------------------ Quickstart surfaces */

export interface QuickstartSurface {
  readonly id: 'desktop' | 'web' | 'hpc' | 'mcp'
  readonly label: string
  readonly summary: string
  readonly steps: readonly string[]
  readonly note?: { readonly tone: 'amber' | 'teal'; readonly title: string; readonly body: string }
  readonly snippets: readonly { readonly title: string; readonly code: string }[]
}

export const QUICKSTART_SURFACES: readonly QuickstartSurface[] = [
  {
    id: 'desktop',
    label: 'Desktop',
    summary:
      'Native Tauri v2 workstation (31.9 MiB macOS app, < 35 MiB bundle cap) for multi-GB microscopy files, local ONNX acceleration, and Open Science Infra localhost bridges.',
    steps: [
      'Download the macOS (.dmg), Windows (.msi/.exe), or Linux (.AppImage/.deb) build from the Download portal.',
      'Drop any blot, 16-bit TIFF/OME-TIFF, Zeiss .czi/.lsm, Nikon .nd2, Leica .lif, Olympus .oir/.vsi, WSI (.svs/.ndpi/.mrxs), or DICOM/NIfTI volume onto the canvas.',
      'Inspect pre-interpolation HiLo clipping, run automated lane or cell quantification, and review the 11-rule Reviewer #2 audit.',
      'Export journal Source Data packs, standalone Python/IJM scripts, or push tables straight to SigCurve (:47841) and FlowCyto (:47831).',
    ],
    note: {
      tone: 'amber',
      title: 'macOS Signing Note (Ad-Hoc .dmg Download · Ed25519 In-App Updater)',
      body: 'Initial macOS .dmg downloads are ad-hoc signed (not Apple Developer ID notarized), while subsequent in-app Tauri updater bundles are Ed25519-cryptographically signed. After dragging Pixelogy.app into /Applications, allow it once in System Settings -> Privacy & Security -> Open Anyway, or run xattr -cr /Applications/Pixelogy.app once.',
    },
    snippets: [
      {
        title: 'macOS first-launch quarantine clearance (run once)',
        code: `xattr -cr /Applications/Pixelogy.app\nopen /Applications/Pixelogy.app`,
      },
      {
        title: 'Verify local Open Science Infra bridges & CLI health',
        code: `pixelogy doctor --json\n# Bridges: Pixelogy :47851 · SigCurve :47841 · FlowCyto :47831`,
      },
    ],
  },
  {
    id: 'web',
    label: 'WebGPU Studio',
    summary:
      'Zero-install browser workbench compiled from the exact same Rust core via WASM + SIMD128 and WebGPU shaders. All pixel math stays inside your browser tab.',
    steps: [
      'Open Web Studio directly in Chrome, Edge, Arc, or Safari—no account, upload, or installation needed.',
      'Click any of the 5 built-in 16-bit synthetic starter fixtures (Western blot, DNA gel, 4-ch confocal, 12-plex spatial IF, or colony/wound) to try a full workflow immediately.',
      'Drag local TIFF, PNG, OME-TIFF, CZI, ND2, ImageJ .roi/.zip, or QuPath .geojson files onto the window.',
      'Enable Fiji Classic Keymap via Workflow guides (⌘ / or Ctrl + /) if you prefer classic ImageJ shortcuts.',
    ],
    note: {
      tone: 'teal',
      title: 'Strict Local Execution & Zero Image Uploads',
      body: 'Image buffers never leave browser memory. Every measurement, Coloc2 p-value, and HiLo saturation check runs in client-side WebAssembly with 0-bit drift against Desktop and Slurm HPC.',
    },
    snippets: [
      {
        title: 'Run Web Studio locally from source (Node.js >= 20)',
        code: `git clone https://github.com/jameshyojaelee/Pixelogy.git && cd Pixelogy\nnpm install && npm run build\nnpm run dev`,
      },
      {
        title: 'Try built-in 16-bit starter fixtures from the CLI too',
        code: `pixelogy-hpc fixtures list\npixelogy-hpc quantify western_blot_dilution_v1 --mode blot --json`,
      },
    ],
  },
  {
    id: 'hpc',
    label: 'pixelogy-hpc CLI',
    summary:
      'Static musl Linux binary with zero GUI, zero glibc, zero Java, and zero Conda dependencies. Honors SLURM_CPUS_PER_TASK, SLURM_ARRAY_TASK_ID, and --airgapped out of the box.',
    steps: [
      'Unpack pixelogy-hpc-linux-x64.tar.gz onto any compute node or cluster home directory (no root privileges needed).',
      'Quantify 2D/3D nuclei, brightfield H&E/IHC (RUO), 3D RL deconvolution, or screen manuscript folders with structured --json output.',
      'Shard multi-thousand-slide cohorts across Slurm arrays via pixelogy-hpc batch --manifest samples.json --out ./batch_out.',
      'Pull verified ONNX packs on a transfer node (pixelogy-hpc models pull <id>) and execute offline on compute nodes with --airgapped.',
    ],
    snippets: [
      {
        title: 'First-run static HPC commands (classical, neural & forensics)',
        code: `tar -xzf pixelogy-hpc-linux-x64.tar.gz\n./pixelogy-hpc quantify ./nuclei_16bit.tif --mode segment --json\n./pixelogy-hpc quantify ./biopsy_he.tif --mode histology --stain he --json\n./pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --params '{"mode":"ki67"}' --json\n./pixelogy-hpc v2 objects3d ./confocal.ome.tif --json\n./pixelogy-hpc scan-manuscript ./manuscript_panels/ --json`,
      },
      {
        title: 'Slurm array batch & recipe ejection (Python / ImageJ macro)',
        code: `./pixelogy-hpc batch --manifest cohort.json --out ./batch_out --threads 8 --airgapped --json\npixelogy recipe transpile analysis.recipe.json --target python --out run_analysis.py\npixelogy recipe transpile analysis.recipe.json --target ijm --out run_analysis.ijm`,
      },
    ],
  },
  {
    id: 'mcp',
    label: '58 MCP Tools',
    summary:
      'Connect your existing Claude, Codex/ChatGPT, Gemini, or local Ollama host to 58 deterministic bio-imaging MCP tools behind a 3-tier Privacy Shield.',
    steps: [
      'Link @pixelogy/cli and @pixelogy/mcp-server locally from your checkout (no external npm account needed).',
      'Run pixelogy install-agent --host all --dry-run to preview host config merges (creates atomic .bak backups first).',
      'Choose your privacy tier: Metrics-Only (default; redacts PHI and blocks pixels), Open Local, or Air-Gapped (localhost Ollama/LM Studio/vLLM only).',
      'Review every AI-proposed lane, ROI, or mask in Studio as dashed geometry and click Accept, Edit/Nudge, or Reject.',
    ],
    snippets: [
      {
        title: 'Source-linked CLI + MCP setup for 6 AI hosts',
        code: `npm install && npm run build\nnpm link -w @pixelogy/cli -w @pixelogy/mcp-server\npixelogy init-agent . --with-project-mcp\npixelogy install-agent --host all --dry-run\npixelogy install-agent --host all\npixelogy doctor --json`,
      },
      {
        title: 'Start MCP server explicitly in Metrics-Only or Air-Gapped tier',
        code: `pixelogy mcp stdio --privacy metrics_only\npixelogy mcp stdio --privacy airgapped`,
      },
    ],
  },
]

/* ------------------------------------------------------------------ Starter fixtures */

export interface StarterFixture {
  readonly id: string
  readonly modality: string
  readonly scenario: string
}

export const STARTER_FIXTURES: readonly StarterFixture[] = [
  {
    id: 'western_blot_dilution_v1',
    modality: 'Western Blot (3-ch 16-bit)',
    scenario:
      '8 lanes with MW ladder, 2-fold serial dilution, GAPDH, Total Protein Stain, plus a deliberate saturated lane (Lane 7) to test INT-001.',
  },
  {
    id: 'dna_gel_digest_v1',
    modality: 'Agarose DNA Gel (16-bit)',
    scenario:
      '7 lanes: NEB 1 kb Plus ladder, EcoRI + BamHI digests, uncut supercoiled plasmid, 850 bp PCR amplicon, and H2O NTC.',
  },
  {
    id: 'confocal_4ch_3d_v1',
    modality: 'Confocal Z-Stack (4-ch 16-bit)',
    scenario:
      'DAPI / GFP / mCherry / Cy5 stack with ground-truth colocalized puncta and nuclear/cytoplasmic compartments.',
  },
  {
    id: 'multiplex_12plex_roi_v1',
    modality: 'Multiplex IF Spatial (12-ch 16-bit)',
    scenario:
      "Clustered CD3+CD8+ immune nests adjacent to panCK+ tumor islands for Ripley's K/L and FlowCyto gating.",
  },
  {
    id: 'assays_colony_wound_v1',
    modality: 'Colony & Wound Assay (16-bit)',
    scenario: 'Clonogenic plate colonies and a 0h / 6h / 12h / 24h scratch-wound closure time-series.',
  },
]

/* ------------------------------------------------------------------ Workflow Chooser */

export interface ChooserRoute {
  readonly id: string
  readonly data: string
  readonly goal: string
  readonly modeLabel: string
  readonly walkthroughId: string
  readonly engineNote: string
  readonly ruo?: boolean
  readonly why: string
  readonly command: string
}

export const CHOOSER_ROUTES: readonly ChooserRoute[] = [
  {
    id: 'route-blot',
    data: 'Western Blot / ChemiDoc / LI-COR',
    goal: 'Quantify bands, check clipping & assemble journal Source Data',
    modeLabel: 'Mode 1 · Blot & Gel',
    walkthroughId: 'western-blot-playbook',
    engineNote: 'Classical Viterbi curved lanes + optional pixelogy-gel-bands-2d (MIT, 4.2 MiB)',
    why: 'Opens in Light Print inverted grayscale with pre-interpolation HiLo ceiling checks (INT-001), monotonic PCHIP kDa curves, TPN normalization, and non-removable splice dividers.',
    command: `pixelogy-hpc quantify ./blot_16bit.tif --mode blot --json`,
  },
  {
    id: 'route-gel',
    data: 'Agarose DNA Gel / EMSA / DIGE / TLC',
    goal: 'Verify restriction digests against pStash or fit binding Kd',
    modeLabel: 'Mode 1 · Molecular Biology',
    walkthroughId: 'blot-gel',
    engineNote: 'Pure-Rust PCHIP ladder fit, Hill/Langmuir EMSA Kd, and pStash :47851 bridge',
    why: 'Matches observed fragments against expected construct sizes (MATCH_OK, Partial Digest, NTC_CONTAMINATION) and fits Hill/Langmuir curves in 29 ms.',
    command: `pixelogy-hpc v2 emsa ./gel_shift.tif --params '{"concentrations_nm":[0,1,3,10,30,100]}' --json`,
  },
  {
    id: 'route-fluo-2d',
    data: '2D Fluorescence Nuclei / Puncta',
    goal: 'Segment DAPI/Hoechst nuclei or count diffraction-limited spots',
    modeLabel: 'Mode 2 · Fluorescence',
    walkthroughId: 'fluorescence-3d',
    engineNote: 'Classical Rust (AP@0.5 0.851) or pixelogy-nuclei-2d-fluo (MIT, AP@0.5 0.891) / Spotiflow 2D',
    why: 'Zero blank-well false positives on untouched empty wells, 63 ms classical 1T CPU speed, and exact 0-diff parity between ORT and built-in tract-onnx.',
    command: `pixelogy-hpc quantify ./dapi_field.tif --mode segment --engine neural --model pixelogy-nuclei-2d-fluo --json`,
  },
  {
    id: 'route-3d-confocal',
    data: '3D Confocal Z-Stack (.ome.tif / .czi / .nd2 / .oir)',
    goal: '3D nuclear counts, Costes Coloc2, or 3D RL deconvolution',
    modeLabel: 'Mode 2 · Fluorescence & 3D',
    walkthroughId: 'fluorescence-3d',
    engineNote: 'Classical 3D watershed (9.0 s) or pixelogy-nuclei-3d (MIT, 35/35 exact BBBC024)',
    why: 'Decodes Zeiss, Nikon, Leica, Olympus, and OME-Zarr natively without Java, preserves physical voxel spacing, and runs pure-Rust 3D FFT RL deconvolution.',
    command: `pixelogy-hpc v2 objects3d ./confocal_stack.ome.tif --voxel-size-um 0.125,0.125,0.200 --json`,
  },
  {
    id: 'route-spatial',
    data: 'Multiplex IF / 10x Visium / .h5ad / SpatialData',
    goal: 'Overlay gene expression, train Brush RF, or sync gates with FlowCyto',
    modeLabel: 'Mode 3 · Spatial & Model Zoo',
    walkthroughId: 'spatial-ai',
    engineNote: 'Pure-Rust Spatial Omics reader + Brush RF + 16 pinned HF ONNX packs',
    why: 'Renders 40+ channels on GPU via texture_2d_array, exports lossless float32 FCS 3.1 to FlowCyto (:47831), and queries raw vs normalized gene layers directly.',
    command: `pixelogy-hpc v2 spatial-omics query-gene ./visium_sample/ --gene EPCAM --json`,
  },
  {
    id: 'route-pathology',
    data: 'Brightfield H&E / H-DAB IHC / WSI (.svs, .ndpi, .mrxs)',
    goal: 'Unmix stains, score Ki-67 / H-score / Allred, or find similar tissue',
    modeLabel: 'Mode 4 · Pathology (RUO)',
    walkthroughId: 'pathology-micro-live',
    engineNote: 'Ruifrok-Johnston H-DAB (3.72 pp MAE Breast Val) + pixelogy-nuclei-2d-brightfield (4.99 pp cross-organ)',
    ruo: true,
    why: 'Strictly Research Use Only (RUO). Supports custom stain eyedropper calibration, 0.0% false-100% tiles on DeepLIIF, tumor-margin distance bands, and serial-slide registration.',
    command: `pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --params '{"mode":"ki67"}' --json`,
  },
  {
    id: 'route-assays',
    data: 'Colony Plates / Scratch Wound / Organoids / Live Movies / EM',
    goal: 'Measure wound closure, CFU/PFU, calcium dF/F0, or myelin g-ratio',
    modeLabel: 'Modes 5–7 · Assays, Live & EM',
    walkthroughId: 'microbio-plates',
    engineNote: 'Classical pure-Rust + pixelogy-scratch-2d (MIT, 0.913 IoU on ScratchSeg)',
    why: 'Covers 24 specialized wet-lab assays from Kirby-Bauer halos and 96-well ELISPOT to LAP tracking, overhead behavior arenas, and TEM mitochondrial morphometry.',
    command: `pixelogy-hpc v2 assays --assay scratch ./wound_24h.tif --json`,
  },
  {
    id: 'route-integrity',
    data: 'Pre-Submission Manuscript Folder or Composite Figure',
    goal: 'Screen for accidental duplicates, flips, rotations & blot splices offline',
    modeLabel: 'Mode 8 · Manuscript Integrity',
    walkthroughId: 'integrity-preclinical',
    engineNote: '8-dihedral patch matcher + 1D splice detector (0.0% clean FPR across 238 images)',
    why: 'Runs 100% locally with zero cloud uploads. Pass --no-splice on abutting non-blot composites or lossy 8-bit JPEG/GIF figures to prevent DCT block false alerts.',
    command: `pixelogy-hpc scan-manuscript ./manuscript_panels/ --json`,
  },
]

/* ------------------------------------------------------------------ 10 Interactive Walkthroughs */

export type WalkthroughCategory =
  | 'all'
  | 'blots'
  | 'microscopy'
  | 'spatial-ai'
  | 'pathology-assays'
  | 'integrity-hpc'

export interface WalkthroughStep {
  readonly id: string
  readonly title: string
  readonly body: string
}

export interface Walkthrough {
  readonly id: string
  readonly modeTag: string
  readonly category: Exclude<WalkthroughCategory, 'all'>
  readonly title: string
  readonly summary: string
  readonly readTime: string
  readonly badges: readonly string[]
  readonly ruo?: boolean
  readonly thumbKind:
    | 'blot'
    | 'gel'
    | 'confocal'
    | 'spatial'
    | 'pathology'
    | 'plates'
    | 'live-em'
    | 'integrity'
    | 'ai-hpc'
    | 'study'
  readonly steps: readonly WalkthroughStep[]
  readonly expectedOutput: string
  readonly pitfalls: readonly string[]
  readonly code: {
    readonly studio: string
    readonly cli: string
    readonly python: string
    readonly mcp: string
  }
}

export const WALKTHROUGHS: readonly Walkthrough[] = [
  {
    id: 'western-blot-playbook',
    modeTag: 'Mode 1 · Western Blots',
    category: 'blots',
    title: 'Western Blot Densitometry & Source Data Playbook',
    summary:
      'Catch 12/16-bit sensor clipping with HiLo, track curved lanes via Viterbi, normalize with TPN, and emit journal-ready Source Data packs.',
    readTime: '4 min',
    badges: ['INT-001', 'Viterbi', 'PCHIP', 'TPN'],
    thumbKind: 'blot',
    steps: [
      {
        id: 'wb-clip',
        title: '1. Verify raw sensor clipping first',
        body: 'Drop a 16-bit blot (or load western_blot_dilution_v1). Magenta HiLo overlays mark exact detector ceiling hits (255, 4095, 16383, or 65535) detected before interpolation. Flag any saturated band (INT-001) and re-acquire at a shorter exposure.',
      },
      {
        id: 'wb-lanes',
        title: '2. Trace curved lanes & subtract background',
        body: 'Press ⌘1 / Ctrl+1 to run Viterbi curved-lane tracking. Nudge individual lane boxes interactively without touching raw pixels, then apply Sliding Paraboloid, Rolling-Ball, lane-border median, or Valley-to-Valley background modeling.',
      },
      {
        id: 'wb-norm',
        title: '3. Fit MW ladder & normalize cleanly',
        body: 'Calibrate kDa ladders using monotonic PCHIP interpolation. Normalize against Total Protein Normalization (TPN, JBC default) or a housekeeping channel (automatically audited if housekeeping CV exceeds 15%).',
      },
      {
        id: 'wb-export',
        title: '4. Emit journal Source Data & send to SigCurve',
        body: 'Open Export -> Figure composer, choose Nature, Cell, Science, JBC, EMBO, eLife, or PLOS, and exclude unused lanes. Pixelogy adds non-removable splice dividers and automatic "X" marks for PLOS S1_raw_images.pdf, and hands replicates to SigCurve (:47841).',
      },
    ],
    expectedOutput:
      'Per-lane integrated densities, net signal-to-background ratios, kDa assignments, INT-001..INT-011 audit verdict, uncropped raw source TIFF, and SigCurve SuperPlot table.',
    pitfalls: [
      '12-bit cameras saved inside 16-bit TIFF containers clip at 4095, not 65535. Verify the detector bit-depth selector so HiLo marks 4095.',
      'Adjusting contrast or inverting grayscale in Light Print mode never changes integrated densities (Display != Quantification firewall).',
      'Never crop tighter than 5 band widths above and below the signal (INT-005).',
    ],
    code: {
      studio: `# In Pixelogy Studio (Desktop or WebGPU):
1. Open western_blot_dilution_v1 (or drag your 16-bit .tif / .scn / .gel)
2. Toggle HiLo Clipping in Display -> confirm 0 magenta pixels on target bands
3. Press ⌘1 (Ctrl+1) -> Detect curved lanes & quantify bands
4. Normalize -> Total Protein Normalization (TPN)
5. Export -> Figure composer -> Preset: JBC / PLOS -> Save Source Data Pack
6. Bridges -> Send Replicates to SigCurve (:47841)`,
      cli: `# Quantify raw 16-bit blot & enforce Reviewer #2 journal preflight
pixelogy-hpc quantify ./western_blot_16bit.tif --mode blot --json
pixelogy-hpc v2 blot ./western_blot_16bit.tif --engine classical --json
pixelogy audit ./study.pixelogy.json --journal jbc --json`,
      python: `# Eject your recorded Studio recipe to standalone scikit-image + tifffile Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "blot_analysis.pixelogy.recipe.json",
        "--target",
        "python",
        "--out",
        "run_blot_quant.py",
    ],
    check=True,
)
subprocess.run(["python3", "run_blot_quant.py", "./western_blot_16bit.tif"], check=True)`,
      mcp: `{
  "tool": "quantify_bands",
  "arguments": {
    "assetId": "western_blot_dilution_v1",
    "backgroundMethod": "rolling_ball"
  }
}`,
    },
  },
  {
    id: 'blot-gel',
    modeTag: 'Mode 1 · Gels & MolBio',
    category: 'blots',
    title: 'Agarose DNA Gels (pStash), EMSA, 2D-PAGE, Cytokine & TLC',
    summary:
      'Match restriction digests against pStash construct plans, fit Hill/Langmuir EMSA binding Kd, align 2D-PAGE DIGE spots, and score tilted cytokine arrays.',
    readTime: '3 min',
    badges: ['pStash :47851', 'EMSA Kd', 'DIGE', 'TLC Rf'],
    thumbKind: 'gel',
    steps: [
      {
        id: 'gel-pstash',
        title: '1. Send digest plans from pStash or paste',
        body: 'Load dna_gel_digest_v1 or drop a 16-bit agarose gel (.tif/.gel/.scn). Cytiva Molecular Dynamics .gel files are automatically linearized via I = raw^2 * scale. Receive expected band sizes from pStash (:47851) or clipboard paste (⌘V).',
      },
      {
        id: 'gel-calls',
        title: '2. Automatic band verification calls',
        body: 'Pixelogy calibrates the ladder (e.g., NEB 1 kb Plus) with monotonic PCHIP and labels each lane as MATCH_OK, MISSING_BAND, Likely Partial Digest, SUPERCOILED_SHIFT_EXPECTED, or NTC_CONTAMINATION.',
      },
      {
        id: 'gel-subassays',
        title: '3. Molecular biology sub-assays',
        body: 'Switch sub-tabs for EMSA / Gel-Shift (bound vs free fraction + Hill/Langmuir Kd), 2D-PAGE / DIGE (Cy3/Cy5 ratios with Cy2 standard), Cytokine/Proteome arrays (auto-rotated tilted grids), and TLC retention factors (Rf).',
      },
    ],
    expectedOutput:
      'Fragment base-pair table with pass/fail construct calls, EMSA Kd with 0.08% SciPy parity (29 ms on 1T CPU), or normalized cytokine fold-change matrix.',
    pitfalls: [
      'Uncut supercoiled plasmid migrates faster than its linear base-pair size; confirm the expected SUPERCOILED_SHIFT_EXPECTED flag before rejecting a clone.',
      'Cytiva .gel square-root compression must be linearized before intensity integration—Pixelogy handles this automatically on decode.',
    ],
    code: {
      studio: `# In Pixelogy Studio:
1. Open dna_gel_digest_v1 (or drop a .gel / .scn / 16-bit .tif)
2. Assign Lane 1 as NEB 1 kb Plus ladder
3. Paste or receive pStash digest plan via localhost :47851
4. Review per-lane MATCH_OK / Partial Digest / NTC calls`,
      cli: `# EMSA Hill Kd, 2D-PAGE DIGE, Cytokine Array & TLC subcommands
pixelogy-hpc v2 emsa ./emsa_titration.tif --params '{"concentrations_nm":[0,1,3,10,30,100]}' --json
pixelogy-hpc v2 dige --ref-gel ./cy3_ref.tif --test-gel ./cy5_test.tif --json
pixelogy-hpc v2 cytokine-array ./membrane_array.tif --rows 8 --cols 12 --spot-radius 5 --json
pixelogy-hpc v2 tlc ./tlc_plate.tif --json`,
      python: `# Eject recipe to ImageJ macro (.ijm) or Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "gel_digest.pixelogy.recipe.json",
        "--target",
        "ijm",
        "--out",
        "verify_gel.ijm",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "match_pstash_gel",
  "arguments": {
    "handoff": {
      "protocol": "pstash-gel-ladder-v1",
      "sourceApp": "pStash",
      "studyTitle": "EcoRI/BamHI Digest Verification",
      "ladder": {
        "presetId": "NEB_1kb_Plus",
        "name": "NEB 1 kb Plus",
        "laneIndex": 1,
        "bandsBp": [10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 500]
      },
      "matchingDefaults": { "sizeTolerancePct": 8 },
      "lanes": [
        {
          "laneIndex": 2,
          "role": "sample",
          "label": "Clone A (EcoRI+BamHI)",
          "expectedFragmentsBp": [3200, 1450]
        }
      ]
    },
    "observedBandBpByLane": {
      "2": [3180, 1465]
    }
  }
}`,
    },
  },
  {
    id: 'fluorescence-3d',
    modeTag: 'Mode 2 · Fluorescence & 3D',
    category: 'microscopy',
    title: '16-Bit Confocal Z-Stacks, Coloc2, 3D RL Deconv & Biophysics',
    summary:
      'Navigate 4D OME-TIFF/CZI/ND2/LIF/OIR stacks at 60 fps, run Costes Coloc2, 3D FFT Richardson-Lucy deconvolution, 3D nuclear watershed, and FRAP/FLIM/SMLM.',
    readTime: '4 min',
    badges: ['0-Bit Coloc2', '3D RL FFT', '35/35 BBBC024', 'FRAP / FLIM'],
    thumbKind: 'confocal',
    steps: [
      {
        id: 'fl-nav',
        title: '1. Fast multi-channel & Z/T scrubbing',
        body: 'Drop any multi-channel OME-TIFF, OME-Zarr, .czi, .lsm, .nd2, .lif, .oir, or .vsi stack (or load confocal_4ch_3d_v1). Press 1–9 to toggle channels, Alt+1–9 to solo, 0 for composite, comma/period for Z-slices, and [/] for timepoints.',
      },
      {
        id: 'fl-coloc',
        title: '2. Deterministic Coloc2 & 3D Deconvolution',
        body: 'Run Costes Coloc2 for Pearson r, Manders tM1/tM2, Li ICQ, and ChaCha8Rng PSF-block randomization p-values (|Δr| = 1.1e-16 vs SciPy). Apply pure-Rust 2D/3D FFT Richardson-Lucy deconvolution with Gaussian or Gibson-Lanni PSFs and optional TV regularization.',
      },
      {
        id: 'fl-3d',
        title: '3. 3D Nuclear Segmentation & Morphometry',
        body: 'Segment 3D stacks with calibrated volume (µm³), Crofton surface area, and sphericity. Classical 3D watershed runs in 9.0 s on 1 CPU thread; pixelogy-nuclei-3d (MIT) achieves 35/35 exact count (F1 = 1.000) across crowded BBBC024 held-out stacks.',
      },
      {
        id: 'fl-biophys',
        title: '4. Biophysics: FRAP, smFISH/RNAscope (RUO), FLIM & SMLM',
        body: 'Fit double-normalized FRAP curves (Mf, t1/2; 22 ms), count diffraction-limited puncta with LoG or Spotiflow 2D/3D, inspect FLIM (g, s) phasor plots, and cluster SMLM localizations with DBSCAN + FRC resolution.',
      },
    ],
    expectedOutput:
      'Calibrated 3D object table (µm³, sphericity), Costes p-value & Manders coefficients, flux-conserving deconvolved stack (flux err < 1e-6), or FRAP mobile fraction & t1/2.',
    pitfalls: [
      'Always verify physical voxel spacing (dx, dy, dz in µm). Unitless TIFF ResolutionUnit=1 tags are intentionally rejected as uncalibrated rather than silently assumed to be µm.',
      'Avoid red/green-only fluorescence merges—Pixelogy flags deuteranopia/protanopia conflicts under INT-007 and defaults to CVD-safe palettes.',
    ],
    code: {
      studio: `# In Pixelogy Studio (Dark Studio Mode):
1. Open confocal_4ch_3d_v1 (or drop .czi / .nd2 / .lif / .oir / .ome.tif)
2. Press 1-4 to toggle channels, Alt+2 to solo GFP, "," / "." to scrub Z
3. Switch Projection -> MIP / Orthogonal XY-XZ-YZ
4. Run Coloc2 (Costes PSF blocks) or 3D Objects / RL Deconvolution`,
      cli: `# 3D nuclear objects, 3D FFT RL deconvolution, and FRAP curve fit
pixelogy-hpc v2 objects3d ./confocal.ome.tif --voxel-size-um 0.125,0.125,0.200 --json
pixelogy-hpc v2 deconv ./confocal.ome.tif --iterations 20 --threads 1 --json
pixelogy-hpc v2 frap --input ./frap_timelapse.ome.tif --bleach-mask ./bleach_roi.tif --json`,
      python: `# Eject confocal workflow to standalone Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "confocal_coloc.pixelogy.recipe.json",
        "--target",
        "python",
        "--out",
        "run_confocal.py",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "compute_colocalization",
  "arguments": {
    "assetId": "confocal_4ch_3d_v1",
    "channelAIndex": 1,
    "channelBIndex": 2,
    "seed": 42
  }
}`,
    },
  },
  {
    id: 'spatial-ai',
    modeTag: 'Mode 3 · Spatial & Model Zoo',
    category: 'spatial-ai',
    title: 'Multiplex IF, Spatial Omics (.h5ad/.zarr), Brush RF & 16 ONNX Packs',
    summary:
      'Render 40+ channels on GPU, query 10x Visium / AnnData / SpatialData genes, train zero-code Brush Random Forest, sync FlowCyto gates, and run 16 pinned ONNX packs.',
    readTime: '5 min',
    badges: ['16 HF Packs', 'Visium / .h5ad', 'FlowCyto :47831', 'Brush RF'],
    thumbKind: 'spatial',
    steps: [
      {
        id: 'sp-omics',
        title: '1. Multiplex IF, Visium & SpatialData overlays',
        body: 'Load multiplex_12plex_roi_v1 or open a 10x Visium CytAssist folder, AnnData .h5ad, or SpatialData .zarr store. Compute edge-corrected Ripley K(r) / Besag L(r) - r clustering and signed Tumor-Margin Distance Bands (cells/mm² when calibrated).',
      },
      {
        id: 'sp-flowcyto',
        title: '2. Lossless FCS 3.1 export & < 22 ms FlowCyto back-sync',
        body: 'Push single-cell marker intensities as lossless float32 ISAC FCS 3.1/3.2 files directly to FlowCyto (:47831). Polygon and cluster gates drawn in FlowCyto stream back onto Pixelogy’s tissue map over localhost :47851.',
      },
      {
        id: 'sp-rf',
        title: '3. Interactive Brush-to-Train Random Forest',
        body: 'Press B, paint sparse strokes for 2+ tissue/cell classes, and train a deterministic multi-scale pure-Rust Random Forest (Gaussian, LoG, Hessian, Sobel, local SD filters). Inspect live probability maps and OOB accuracy.',
      },
      {
        id: 'sp-onnx',
        title: '4. 16 Pinned Hugging Face ONNX Packs & BioImage.IO',
        body: 'Zero weights are bundled in the app (< 35 MiB cap). Pull any of 16 verified ONNX packs (pinned commit 9a3455f9: 8 first-party MIT + 8 permissive upstream) or import BioImage.IO rdf.yaml packages with constant-time SHA-256 and SPDX license lint.',
      },
    ],
    expectedOutput:
      'Single-cell phenotype CSV + lossless FCS 3.1, Ripley K/L curves, per-spot gene expression summary (honoring raw vs normalized layers), or SHA-256-verified ONNX segmentation masks.',
    pitfalls: [
      'Track B upstream InstanSeg ONNX adapters map bandwidth channels to a narrow sigma (~1–2 px), giving strong seed counts (r = 0.945–0.983) but AP@0.5 = 0.0 for full masks; use first-party MIT Track A models (pixelogy-nuclei-2d-*) for calibrated full-mask segmentation.',
      'License firewall verifies SPDX metadata and constant-time SHA-256; for custom BYO-ONNX checkpoints, verifying upstream training-data provenance remains the researcher’s responsibility.',
    ],
    code: {
      studio: `# In Pixelogy Studio:
1. Open multiplex_12plex_roi_v1 or a 10x Visium / .h5ad / .zarr dataset
2. Press B -> paint 2+ classes -> Train Brush Random Forest
3. Or open Model Zoo -> Pull pixelogy-nuclei-2d-fluo (MIT, 6.72 MiB)
4. Click Bridges -> Export FCS 3.1 to FlowCyto (:47831) for live spatial gating`,
      cli: `# List/pull verified ONNX packs, run neural segmentation, and query spatial omics
pixelogy-hpc models list --json
pixelogy-hpc models pull pixelogy-nuclei-2d-fluo
pixelogy-hpc quantify ./fluo_nuclei.tif --mode segment --engine neural --model pixelogy-nuclei-2d-fluo --json
pixelogy-hpc v2 spatial-omics inspect ./visium_cytassist/ --json
pixelogy-hpc v2 spatial-omics query-gene ./visium_cytassist/ --gene EPCAM --layer raw --json`,
      python: `# Export a custom permissive PyTorch model to opset-17 ONNX
import subprocess

subprocess.run(
    [
        "python3",
        "scripts/export_byo_onnx.py",
        "--model",
        "instanseg-2d-brightfield-nuclei-onnx",
        "--out",
        "./instanseg-2d-brightfield-nuclei-onnx.onnx",
        "--opset",
        "17",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "pixelogy_spatial_omics_query_gene",
  "arguments": {
    "datasetPath": "./visium_cytassist",
    "gene": "EPCAM",
    "layer": "raw"
  }
}`,
    },
  },
  {
    id: 'pathology-micro-live',
    modeTag: 'Mode 4 · Pathology (RUO)',
    category: 'pathology-assays',
    title: 'Histology, H-DAB IHC Scoring (Ki-67, HER2, Allred) & WSI AI',
    summary:
      'View Aperio .svs, Hamamatsu .ndpi, and MIRAX .mrxs pyramids, unmix H&E / H-DAB with custom stain vectors, score Ki-67 / H-score / Allred, and register serial slides.',
    readTime: '4 min',
    badges: ['RUO', 'H-DAB', 'Ki-67', 'SVS / NDPI / MRXS'],
    ruo: true,
    thumbKind: 'pathology',
    steps: [
      {
        id: 'path-stain',
        title: '1. Ruifrok-Johnston stain unmixing & custom eyedropper',
        body: 'Open an H&E or H-DAB brightfield slide (.svs, .ndpi, .mrxs, .qptiff, or TIFF/PNG). Use preset optical density matrices or sample reference hematoxylin and DAB regions with the Custom Stain Eyedropper.',
      },
      {
        id: 'path-ihc',
        title: '2. Dual-channel IHC & Special Stain scoring (RUO)',
        body: 'Quantify Ki-67 positivity %, 4-tier DAB OD Pixel H-score, HER2 (0–3+), ER/PR Allred (0–8), PD-L1 TPS/CPS, and 5 brightfield special stains (Masson’s Trichrome, Picrosirius Red, Oil Red O, Alizarin Red, SA-beta-gal) plus Cavalieri/Optical Fractionator stereology.',
      },
      {
        id: 'path-ai',
        title: '3. Pathology AI: Similar Tissue, Margin Bands & Serial Slides',
        body: 'Run multi-scale patch embeddings for 1-click "Find Similar Tissue", slide Attention-MIL, signed Tumor-Margin Distance Bands, Smart Tissue Wand, and rigid/non-rigid serial-section registration across H&E, IHC, and IF.',
      },
    ],
    expectedOutput:
      'RUO-tagged JSON & CSV containing nuclear counts, Ki-67 % positivity (3.72 pp MAE classical on DeepLIIF Breast Val; 4.99 pp MAE cross-organ with pixelogy-nuclei-2d-brightfield), Pixel H-score, Allred score, and tissue area coverage.',
    pitfalls: [
      'Strictly Research Use Only (RUO)—not cleared for clinical diagnosis. Every V2 pathology CLI/MCP output embeds a mandatory ruo_notice.',
      'For heterogeneous H&E slides where default 0.50/0.50 neural thresholds under-call dim nuclei, train-calibrated thresholds (seed 0.35 / cluster 0.40) raise held-out BBBC038 H&E F1 from 0.713 to 0.752.',
      'Pass --mask ./nuclei_labels.tif to v2 pathology --assay ihc to score DAB positivity inside any external or BYO-ONNX nuclear mask.',
    ],
    code: {
      studio: `# In Pixelogy Studio (Light Print Mode · RUO):
1. Open H-DAB or H&E tile / WSI pyramid (.svs, .ndpi, .mrxs)
2. Stain Deconvolution -> H-DAB (or calibrate with Custom Eyedropper)
3. Run Ki-67 / Pixel H-Score / Allred or Smart Tissue Wand (W)
4. Inspect Tumor-Margin Bands & export RUO-tagged report`,
      cli: `# Ki-67 IHC (classical, external --mask, or MIT neural) & Pathology AI commands
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --params '{"mode":"ki67"}' --json
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --mask ./nuclei_labels.tif --params '{"mode":"ki67"}' --json
pixelogy-hpc v2 similar-tissue ./ihc.png --positive '[[300,360]]' --json
pixelogy-hpc v2 smart-wand ./ihc.png --seeds '[[320,410]]' --json
pixelogy-hpc v2 register-slides --fixed ./he.png --moving ./ihc.png --json`,
      python: `# Eject brightfield histology recipe to standalone Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "ihc_ki67.pixelogy.recipe.json",
        "--target",
        "python",
        "--out",
        "score_ki67_ruo.py",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "pixelogy_pathology_analyze",
  "arguments": {
    "assay": "ihc",
    "filePath": "./ki67_tile.png",
    "params": { "mode": "ki67" }
  }
}`,
    },
  },
  {
    id: 'microbio-plates',
    modeTag: 'Mode 5 · Plates & Assays',
    category: 'pathology-assays',
    title: 'Clonogenic Colony, Scratch-Wound, Kirby-Bauer, Plaque & Organoids',
    summary:
      'Automate 9 microbiology and cell-culture plate assays: colony survival (PE%/SF), neural wound closure (0.913 IoU), antibiotic halos, ELISPOT, and organoid core-shell viability.',
    readTime: '3 min',
    badges: ['9 Assays', 'ScratchSeg 0.913 IoU', 'ELISPOT', 'Organoids'],
    thumbKind: 'plates',
    steps: [
      {
        id: 'mb-load',
        title: '1. Load plates or wound time-series',
        body: 'Open assays_colony_wound_v1 or drop 6/12/24/96-well plate scans and phase-contrast wound stacks. Calibrate physical mm/px or µm/px once for accurate halo diameters and wound areas.',
      },
      {
        id: 'mb-scratch',
        title: '2. Classical or MIT neural scratch-wound closure',
        body: 'Track 0h / 6h / 12h / 24h closure rate (µm/h and % closed). On challenging phase-contrast monolayers, the opt-in pixelogy-scratch-2d (MIT, 4.23 MiB) pack boosts held-out ScratchSeg IoU from 0.358 classical to 0.913 neural (+55.5 pp).',
      },
      {
        id: 'mb-catalog',
        title: '3. Full 9-assay plate suite',
        body: 'Run Clonogenic Colony (PE%/SF), Kirby-Bauer disk diffusion (halo mm), Viral Plaque/FFU (PFU/mL), Blue-White (X-Gal) & GFP colony screening, 96-Well ELISPOT/FluoroSpot, Hemocytometer/Trypan Blue viability, Transwell Invasion, and Organoid Core-Shell viability.',
      },
    ],
    expectedOutput:
      'Per-well colony counts, plating efficiency (PE%), surviving fraction (SF), wound closure trajectory table, or antibiotic inhibition zone diameters (mm).',
    pitfalls: [
      'Plate glare and well rim shadows can inflate false colony counts; apply circular well-rim masking (typically 5–8% inset) before counting.',
      'Classical local-variance wound segmentation struggles on low-contrast sparse cells—switch to pixelogy-scratch-2d for phase-contrast plates.',
    ],
    code: {
      studio: `# In Pixelogy Studio (Mode 5):
1. Open assays_colony_wound_v1 (or drop plate scan / phase-contrast series)
2. Select Assay -> Colony Survival / Scratch-Wound / Kirby-Bauer / Organoid
3. Inspect masked well boundaries & export CSV or push to SigCurve (:47841)`,
      cli: `# Plate & microbiology assays from pixelogy-hpc
pixelogy-hpc quantify ./colony_plate.tif --mode colony --json
pixelogy-hpc v2 microbio --assay kirby-bauer ./agar_plate.tif --um-per-px 100 --json
pixelogy-hpc v2 assays --assay scratch ./wound_series.ome.tif --json`,
      python: `# Eject plate quantification workflow to standalone Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "colony_assay.pixelogy.recipe.json",
        "--target",
        "python",
        "--out",
        "run_colony_counts.py",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "pixelogy_microbio_analyze",
  "arguments": {
    "assay": "kirby_bauer",
    "filePath": "./agar_plate.tif",
    "params": { "pixel_size_mm": 0.1 }
  }
}`,
    },
  },
  {
    id: 'live-kinetics-em',
    modeTag: 'Modes 6–7 · Live & EM',
    category: 'pathology-assays',
    title: 'Live Kinetics, Behavior Tracking, Neurites & TEM/SEM Ultrastructure',
    summary:
      'Measure calcium dF/F0, LAP cell tracks, overhead arena behavior, Frangi 2D/3D vesselness, Sholl neurites, Comet DNA damage, and TEM mitochondria or myelin g-ratios.',
    readTime: '4 min',
    badges: ['6 Live Assays', '9 EM/Bioeng', 'Frangi 2D/3D', 'TEM g-Ratio'],
    thumbKind: 'live-em',
    steps: [
      {
        id: 'lk-live',
        title: '1. Live kinetics, calcium imaging & behavior (Mode 6)',
        body: 'Analyze multi-frame TIFF, RIFF .avi, or browser .mp4/.webm streams for Calcium dF/F0 and ratiometric FRET traces, Miniscope spatial footprints, LAP multi-object cell tracking, Cardiomyocyte/Cilia beat frequency, Overhead Arena Behavior (zones, speed, freezing %), and CASA motility (VCL, VSL, VAP, LIN).',
      },
      {
        id: 'lk-morph',
        title: '2. Vesselness, neurites, Comet & HCS QC (Mode 7)',
        body: 'Run multi-scale Hessian Frangi 2D/3D vesselness (0.35 s vs 2.79 s fresh skimage CLI, max 0.65% err), Neurite Skeleton/Sholl & Dendritic Spine Typing, Comet Assay (% Tail DNA, Olive Tail Moment), Cell-Cycle/Micronucleus, and 96/384-Well HCS QC.',
      },
      {
        id: 'lk-em',
        title: '3. TEM/SEM ultrastructure & microfluidics',
        body: 'Measure mitochondrial aspect ratio/cristae, axonal myelin g-ratio, synaptic vesicles, 2D FFT radial d-spacing, plant root/leaf morphometry, and microfluidic droplet size / contact angle.',
      },
    ],
    expectedOutput:
      'Time-resolved ΔF/F0 traces, LAP track trajectories, arena occupancy heatmaps, Frangi vessel density, Sholl intersection profiles, or calibrated TEM ultrastructure tables.',
    pitfalls: [
      'Browser .mp4/.webm codecs decode via frame sampling for behavioral/motility tracking; for quantitative fluorescence intensity kinetics, always use lossless 16-bit TIFF or OME-TIFF stacks.',
    ],
    code: {
      studio: `# In Pixelogy Studio (Modes 6 & 7):
1. Drop time-lapse stack (.ome.tif / .avi / .mp4) or TEM micrograph (.tif)
2. Scrub frames with "[" and "]" -> run Calcium dF/F0, LAP Tracking, or Frangi Vesselness
3. Export traces / tracks to CSV or SigCurve (:47841)`,
      cli: `# Frangi vesselness, Comet assay, TEM/SEM & live physiology engines
pixelogy-hpc v2 vesselness ./angiogenesis_2d.tif --json
pixelogy-hpc v2 comet ./comet_slide.tif --json
pixelogy-hpc v2 em --assay myelin ./axon_mask.tif --secondary ./myelin_mask.tif --json
pixelogy-hpc v2 physio --assay miniscope --input ./gcamp_stack.ome.tif --json`,
      python: `# Eject Frangi vesselness recipe to standalone Python
import subprocess

subprocess.run(
    [
        "pixelogy",
        "recipe",
        "transpile",
        "vesselness.pixelogy.recipe.json",
        "--target",
        "python",
        "--out",
        "run_vesselness.py",
    ],
    check=True,
)`,
      mcp: `{
  "tool": "pixelogy_vesselness",
  "arguments": {
    "filePath": "./angiogenesis_2d.tif",
    "params": { "sigmas": [1.0, 2.0, 4.0] }
  }
}`,
    },
  },
  {
    id: 'integrity-preclinical',
    modeTag: 'Mode 8 · Forensics & 3D',
    category: 'integrity-hpc',
    title: 'Local Manuscript Integrity Scanner & Preclinical 3D (RUO)',
    summary:
      'Screen unpublished figure folders and multi-panel composites locally for 8-dihedral duplicates, clone stamps, and blot splices (0.0% clean FPR), plus DICOM/NIfTI Micro-CT & IVIS.',
    readTime: '4 min',
    badges: ['0.0% Clean FPR', 'INT-001..011', '8 Dihedral', 'Micro-CT RUO'],
    ruo: true,
    thumbKind: 'integrity',
    steps: [
      {
        id: 'int-scan',
        title: '1. Drop a folder of panels or a single composite',
        body: 'Mode 8 screens cross-panel, cross-folder, and intra-panel patch reuse across all 8 orthogonal dihedral symmetries (0°/90°/180°/270° rotations + H/V flips), partial crops, rescaling, contrast shifts, JPEG recompression, and 1D vertical/horizontal blot splices.',
      },
      {
        id: 'int-nosplice',
        title: '2. Know when to pass --no-splice',
        body: 'Audited at 0/238 (0.0%) clean FPR and 204/215 (94.88%) positive recall across 7 cohorts (12/12 lossless blot splices). Pass --no-splice on abutting non-blot multi-panel composites or lossy 8-bit JPEG/GIF folders so panel gutters and 8×8 JPEG DCT blocks are not flagged as blot splices.',
      },
      {
        id: 'int-ci',
        title: '3. Gate CI & inspect Preclinical 3D (RUO)',
        body: 'scan-manuscript and audit return exit code 4 on findings (override after documented review with --allow-flagged). Mode 8 also opens DICOM (.dcm) and NIfTI (.nii/.nii.gz) for IVIS photon flux, Micro-CT trabecular bone morphometry (BV/TV, Tb.Th, Tb.Sp, Tb.N), and 3D tumor volume (RUO).',
      },
    ],
    expectedOutput:
      'JSON findings listing matched panel pairs, symmetry transform, NCC score, splice coordinates, and INT-001..INT-011 preflight summary (exit code 0 clean, exit code 4 flagged).',
    pitfalls: [
      'Matching covers the 8 orthogonal 90°-increment dihedral symmetries—not arbitrary free-angle (e.g., 17°) rotations.',
      'Lossy JPEG recompression introduces 8×8 block boundaries that can resemble 1D blot splices; keep splice detection enabled on lossless 16-bit TIFF/PNG raw blots and pass --no-splice on lossy JPEG/GIF figures.',
    ],
    code: {
      studio: `# In Pixelogy Studio (Mode 8):
1. Drop a folder of manuscript figure panels OR a single multi-panel composite
2. Toggle "Blot splice check" off for abutting non-blot composites / lossy JPEGs
3. Review flagged match overlays (INT-009 / INT-004) & export local audit report`,
      cli: `# Screen manuscript panels (exit 4 on detections) & Preclinical 3D (RUO)
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json
pixelogy-hpc scan-manuscript ./figure2_composite.png --no-splice --json
pixelogy-hpc v2 preclinical --assay micro-ct ./femur_microct.nii.gz --json`,
      python: `# Gate a CI script on Pixelogy exit code 4
import subprocess, sys
res = subprocess.run(["pixelogy-hpc", "scan-manuscript", "./figures/", "--json"])
if res.returncode == 4:
    sys.exit("Integrity screening flagged panels for human review")`,
      mcp: `{
  "tool": "pixelogy_scan_manuscript",
  "arguments": {
    "filePaths": ["./manuscript_panels"],
    "params": { "detect_splice_seams": true }
  }
}`,
    },
  },
  {
    id: 'ai-hpc-biosuite',
    modeTag: 'AI · Privacy · HPC',
    category: 'integrity-hpc',
    title: '58 MCP Tools, 3-Tier Privacy Shield, Slurm HPC & Open Science Infra',
    summary:
      'Automate reproducible imaging pipelines from Claude, Codex, Gemini, or local Ollama with human-in-the-middle Proposed Overlays, PHI redaction, and localhost BioSuite bridges.',
    readTime: '4 min',
    badges: ['58 MCP Tools', 'Metrics-Only Default', 'Slurm', 'BioSuite'],
    thumbKind: 'ai-hpc',
    steps: [
      {
        id: 'ai-connect',
        title: '1. Register your AI hosts locally',
        body: 'Link @pixelogy/cli and @pixelogy/mcp-server from your local checkout and run pixelogy install-agent --host all --dry-run (supports claude-code, claude-desktop, codex, antigravity, chatgpt, and ollama).',
      },
      {
        id: 'ai-privacy',
        title: '2. Select your Privacy Shield tier',
        body: 'Metrics-Only (--privacy metrics_only) is the default across Desktop, MCP, and cloud installs: it hard-blocks pixel previews (PRIVACY_PIXEL_REDACTED) and scrubs PHI tags. Open Local allows downsampled calibrated PNG previews; Air-Gapped (--privacy airgapped) restricts traffic strictly to localhost Ollama/LM Studio/vLLM.',
      },
      {
        id: 'ai-overlay',
        title: '3. Human-in-the-middle Proposed Overlays',
        body: 'Every AI-generated ROI, lane, or mask enters Studio via push_proposed_overlay as dashed Proposed geometry. Researchers click Accept, Edit/Nudge, or Reject. Agents can never unlock shared contrast DisplayGroups or waive integrity blockers.',
      },
      {
        id: 'ai-suite',
        title: '4. Localhost Open Science Infra bridges',
        body: 'All bridges run strictly over 127.0.0.1: pStash digest plans -> Pixelogy (:47851), Pixelogy replicate tables -> SigCurve (:47841), and bidirectional lossless FCS 3.1 spatial gating with FlowCyto (:47831).',
      },
    ],
    expectedOutput:
      'Audited 0600 MCP logs (~/.pixelogy/mcp-audit.jsonl), verified host diagnostics via pixelogy doctor --json, and reproducible Slurm batch outputs.',
    pitfalls: [
      'If AI Studio does not see your Claude, Codex, or Gemini CLI, confirm you are not in Air-Gapped mode (which intentionally blocks cloud CLIs).',
      'On deployed HTTPS web origins only, Web Studio sends one anonymous cookie-free studio_open ping per tab session; Desktop signed update checks can be disabled in Preferences and are hard-blocked in Air-Gapped mode (and absent from pixelogy-hpc).',
    ],
    code: {
      studio: `# In Pixelogy Studio:
1. Open AI Studio or Privacy Shield (⌘J for Copilot)
2. Pick Privacy Tier: Metrics-Only (default) / Open Local / Air-Gapped
3. Inspect dashed Proposed Overlays from MCP -> Accept, Edit, or Reject
4. Open BioSuite panel to verify :47851 / :47841 / :47831 bridge status`,
      cli: `# Register AI hosts, verify diagnostics & run air-gapped Slurm array
pixelogy install-agent --host all --dry-run
pixelogy install-agent --host all
pixelogy doctor --json
pixelogy-hpc batch --manifest samples.json --out ./out --airgapped --json`,
      python: `# Launch the local MCP stdio server in Metrics-Only mode (58 tools)
import subprocess

proc = subprocess.Popen(
    ["pixelogy", "mcp", "stdio", "--privacy", "metrics_only"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)`,
      mcp: `{
  "tool": "get_privacy_policy",
  "arguments": {}
}`,
    },
  },
  {
    id: 'study-export',
    modeTag: 'Reproducibility · Studies',
    category: 'integrity-hpc',
    title: '.pixelogy-study Bundles, Recipe Ejection (Python/IJM) & Sandboxed Plugins',
    summary:
      'Package images, masks, CSV tables, and SHA-256 + BLAKE3 manifests into portable .pixelogy-study archives, eject zero-lock-in code, and run sandboxed JS/WASM plugins.',
    readTime: '3 min',
    badges: ['.pixelogy-study', 'SHA-256 + BLAKE3', 'Python / IJM', 'Plugin SDK'],
    thumbKind: 'study',
    steps: [
      {
        id: 'st-bundle',
        title: '1. Portable .pixelogy-study archives',
        body: 'Export entire multi-image studies with study.json manifests, mask TIFFs, and CSV measurement tables verified by cryptographic SHA-256 digests. Inspect, sort/query tables, and verify tamper-resistance from Desktop, CLI, or MCP.',
      },
      {
        id: 'st-eject',
        title: '2. Zero-lock-in Python & ImageJ macro ejection',
        body: 'Every interactive click records a canonical .pixelogy.recipe.json. Transpile any recipe with one click into standalone Python (scikit-image + tifffile) or an ImageJ macro (.ijm), and exchange .roi/.zip and .geojson annotations bidirectionally.',
      },
      {
        id: 'st-plugin',
        title: '3. Sandboxed @pixelogy/plugin-sdk',
        body: 'Author permissive-licensed JS/WASM plugins receiving an immutable read-only RawPlaneView inside Worker + VM isolation (includes built-in radial-intensity-profile and line-gradient-profile reference plugins).',
      },
    ],
    expectedOutput:
      'Cryptographically verified .pixelogy-study directory, standalone .py or .ijm script, or lossless SVG / zero-JPEG PDF / PLOS-PACE LZW TIFF figure export.',
    pitfalls: [
      'Modifying a CSV table inside a .pixelogy-study archive without regenerating its manifest causes pixelogy-hpc study verify and study query to reject the file on SHA-256 mismatch.',
    ],
    code: {
      studio: `# In Pixelogy Studio:
1. File -> Export .pixelogy-study bundle (manifests + masks + CSVs)
2. Open Recipe Inspector -> Transpile to Python (.py) or ImageJ (.ijm)
3. Export -> Figure composer -> SVG / zero-JPEG PDF / PLOS LZW TIFF`,
      cli: `# Inspect, verify, and query a portable .pixelogy-study archive
pixelogy-hpc study inspect ./cohort.pixelogy-study --json
pixelogy-hpc study verify ./cohort.pixelogy-study --json
pixelogy-hpc study query ./cohort.pixelogy-study --table nuclei --sort-by area_um2 --desc --json
pixelogy-hpc export-figure ./fig1.scene.json --format pdf --out ./fig1.pdf`,
      python: `# Load & verify a .pixelogy-study bundle with the Python SDK (see also pixelogy_study.R)
from pixelogy_study import load_mask, load_study, load_table, to_anndata, verify_study

report = verify_study("./cohort.pixelogy-study")
assert report.valid, report.errors
manifest = load_study("./cohort.pixelogy-study")
mask = load_mask("./cohort.pixelogy-study", "nuclei_mask")
table = load_table("./cohort.pixelogy-study", "nuclei")
adata = to_anndata("./cohort.pixelogy-study", "nuclei")`,
      mcp: `{
  "tool": "pixelogy_study_verify",
  "arguments": {
    "studyDir": "./cohort.pixelogy-study"
  }
}`,
    },
  },
]

/* ------------------------------------------------------------------ 11 Integrity Rules */

export interface IntegrityRule {
  readonly id: string
  readonly check: string
  readonly detail: string
}

export const INTEGRITY_RULES: readonly IntegrityRule[] = [
  {
    id: 'INT-001',
    check: 'Detector saturation',
    detail:
      'Raw pixels hitting the sensor ceiling (8/12/14/16-bit). Re-acquire at shorter exposure or disclose excluded saturated lane.',
  },
  {
    id: 'INT-002',
    check: 'Linear display gamma',
    detail:
      'Non-linear gamma (!= 1.0) applied to a quantitative figure without explicit Methods disclosure.',
  },
  {
    id: 'INT-003',
    check: 'Matched display windows',
    detail:
      'Unequal B&C min/max windows across panels belonging to a locked comparison DisplayGroup.',
  },
  {
    id: 'INT-004',
    check: 'Lane continuity & splicing',
    detail: 'Non-adjacent lanes stitched together without a non-removable structural splice divider.',
  },
  {
    id: 'INT-005',
    check: 'Blot crop margins',
    detail: 'Tight blot crops failing journal 5-band-width vertical margin guidelines.',
  },
  {
    id: 'INT-006',
    check: 'Calibrated scale bar',
    detail:
      'Missing physical µm/px calibration or illegible scale bar font size for the target journal column width.',
  },
  {
    id: 'INT-007',
    check: 'CVD palette safety',
    detail:
      'Red/green-only fluorescence merges that fail deuteranopia/protanopia accessibility (switch to magenta/cyan/green/amber).',
  },
  {
    id: 'INT-008',
    check: 'Background & clipping bias',
    detail: 'Zero-clamped backgrounds or display-modified values leaking into quantification.',
  },
  {
    id: 'INT-009',
    check: 'Duplication screening',
    detail:
      'Cross-panel, cross-folder, or intra-panel near-duplicate patches detected across all 8 dihedral symmetries.',
  },
  {
    id: 'INT-010',
    check: 'Normalization & provenance',
    detail:
      'Missing source SHA-256 digest, housekeeping CV > 15%, or anti-pseudoreplication replicate warning.',
  },
  {
    id: 'INT-011',
    check: 'Journal technical preflight',
    detail:
      'Final figure physical width (mm), minimum font pt, and vector/DPI compliance check for Nature, Cell, Science, JBC, EMBO, eLife, PLOS.',
  },
]

/* ------------------------------------------------------------------ Guardrail CLI builder */

export function buildGuardrailCommand(state: {
  assay: GuardrailAssay
  exposure: number
  gamma: number
  spliceDivider: boolean
  duplicated: boolean
  threshold: number
  seedDistance: number
  airGapped: boolean
}): string {
  const air = state.airGapped ? ' --airgapped' : ''
  const gammaFlag =
    Math.abs(state.gamma - 1) > 0.005
      ? ` # INT-002: disclose display gamma=${state.gamma.toFixed(2)}`
      : ''

  if (state.assay === 'blot') {
    const expNote =
      state.exposure * (0.07 + 0.8 * 1.32) >= 0.958
        ? ' # INT-001: saturated lane detected -> exit 4'
        : ' # clean raw ceiling'
    return `pixelogy-hpc quantify ./blot_16bit.tif --mode blot${air} --json${expNote}\npixelogy-hpc audit ./blot_16bit.tif${air} --json${gammaFlag}`
  }
  if (state.assay === 'splice') {
    const spliceNote = state.spliceDivider
      ? ' # INT-004 satisfied: structural divider recorded'
      : ' # INT-004 flagged: unmarked lane splice -> exit 4'
    return `pixelogy-hpc scan-manuscript ./western_panel.tif${air} --json${spliceNote}${gammaFlag}`
  }
  if (state.assay === 'duplication') {
    const dupNote = state.duplicated
      ? ' # INT-009 flagged: mirrored panel reuse -> exit 4'
      : ' # INT-009 clean: 0 duplicate patches'
    return `pixelogy-hpc scan-manuscript ./panel_A.tif ./panel_B.tif --no-splice${air} --json${dupNote}${gammaFlag}`
  }
  const gammaNote =
    Math.abs(state.gamma - 1) > 0.005 ? `; INT-002: disclose display gamma=${state.gamma.toFixed(2)}` : ''
  return `pixelogy-hpc quantify ./dapi_field.tif --mode segment --recipe ./nuclei_params.recipe.json${air} --json # threshold=${state.threshold.toFixed(2)}, min_distance_px=${Math.round(state.seedDistance)}${gammaNote}`
}

/* ------------------------------------------------------------------ Audited Benchmarks */

export interface BenchBarRow {
  readonly label: string
  readonly sub: string
  readonly valueText: string
  /** Normalized 0..1 bar fill. */
  readonly fraction: number
  readonly isPixelogy: boolean
}

export interface BenchTab {
  readonly id: string
  readonly label: string
  readonly metricNote: string
  readonly footnote: string
  readonly rows: readonly BenchBarRow[]
}

export const BENCHMARK_TABS: readonly BenchTab[] = [
  {
    id: 'bbbc039',
    label: '2D Fluo (BBBC039)',
    metricNote: 'AP@0.5 on strict held-out BBBC039 eval (n=39 across 30 untouched wells). Higher is better.',
    footnote:
      'All methods measured locally on 1 CPU thread. Pixelogy Classical runs in 63.2 ms (101 MB RSS, 0 blank-well FPs); Pixelogy Neural MIT (6.72 MB ONNX) reaches AP@0.5 = 0.8911 (F1 = 0.9415, r = 0.9910, 0 blank-well FPs). Track B upstream InstanSeg ONNX maps bandwidth to narrow sigma (~1–2 px), yielding strong seed counts (r = 0.9671) but AP@0.5 = 0.0 for full masks—use Track A MIT packs for calibrated full masks.',
    rows: [
      {
        label: 'Cellpose 3.1.1.3 (cyto3)',
        sub: 'PyTorch CPU · 13,429 ms · 2.26 GB RSS · 0 blank FP',
        valueText: '0.9207',
        fraction: 0.9207,
        isPixelogy: false,
      },
      {
        label: 'StarDist 0.9.2',
        sub: 'TensorFlow · 357 ms · 1.00 GB RSS · 1 blank FP',
        valueText: '0.9096',
        fraction: 0.9096,
        isPixelogy: false,
      },
      {
        label: 'Pixelogy 0.3.0 Neural (MIT)',
        sub: '6.72 MB ONNX · 341 ms ORT · 0 blank FP · r = 0.991',
        valueText: '0.8911',
        fraction: 0.8911,
        isPixelogy: true,
      },
      {
        label: 'Pixelogy 0.3.0 Classical',
        sub: 'Zero ML weights · 63.2 ms · 101 MB RSS · 0 blank FP',
        valueText: '0.8511',
        fraction: 0.8511,
        isPixelogy: true,
      },
      {
        label: 'scikit-image 0.26.0',
        sub: 'Otsu + EDT watershed · 24.7 ms · 379 blank FPs',
        valueText: '0.6187',
        fraction: 0.6187,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'bbbc038-fluo',
    label: '2D Fluo (BBBC038)',
    metricNote: 'AP@0.5 on strict held-out BBBC038 stage1_test fluorescence (n=53). Higher is better.',
    footnote:
      'Cellpose 4.3 (cpsam_v2 ViT-L) required >66 s/image on CPU-only Broadwell nodes, so full 923-image CPU benchmarking used Cellpose 3.1.1.3 (cyto3). Pixelogy Neural (MIT) shows exact 0-diff object count parity between ORT and built-in tract-onnx CLI.',
    rows: [
      {
        label: 'Cellpose 3.1.1.3 (cyto3)',
        sub: 'F1@0.5 = 0.8610 · r = 0.9909 · 13.4 s/img',
        valueText: '0.7912',
        fraction: 0.7912,
        isPixelogy: false,
      },
      {
        label: 'StarDist 0.9.2',
        sub: 'F1@0.5 = 0.8625 · r = 0.9929 · 357 ms/img',
        valueText: '0.7766',
        fraction: 0.7766,
        isPixelogy: false,
      },
      {
        label: 'Pixelogy 0.3.0 Neural (MIT)',
        sub: 'F1@0.5 = 0.8167 · r = 0.9819 · 251 ms (n=50)',
        valueText: '0.7182',
        fraction: 0.7182,
        isPixelogy: true,
      },
      {
        label: 'Pixelogy 0.3.0 Classical',
        sub: 'F1@0.5 = 0.7588 · r = 0.9791 · 61.8 ms (n=50)',
        valueText: '0.6639',
        fraction: 0.6639,
        isPixelogy: true,
      },
      {
        label: 'scikit-image 0.26.0',
        sub: 'F1@0.5 = 0.6421 · r = 0.9636',
        valueText: '0.5317',
        fraction: 0.5317,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'bbbc038-he',
    label: '2D H&E (BBBC038)',
    metricNote: 'AP@0.5 on strict held-out BBBC038 brightfield H&E (n=23). Higher is better.',
    footnote:
      'Calibrated vs default caveat: Pixelogy Neural (MIT) achieves AP@0.5 = 0.6291 (F1 = 0.7523, r = 0.9890) using thresholds calibrated on the H&E train split only (seed = 0.35, cluster = 0.40); at default 0.50/0.50 thresholds it scores AP@0.5 = 0.5664 (F1 = 0.7127, r = 0.8851). Outperforms StarDist 2D_versatile_he (0.4886) while trailing Cellpose cyto3 (0.7663, ~40× slower on CPU).',
    rows: [
      {
        label: 'Cellpose 3.1.1.3 (cyto3)',
        sub: 'F1@0.5 = 0.8599 · r = 0.9797 · 13.4 s/img CPU',
        valueText: '0.7663',
        fraction: 0.7663,
        isPixelogy: false,
      },
      {
        label: 'Pixelogy 0.3.0 Neural (MIT, cal.)',
        sub: 'seed 0.35 / cluster 0.40 (train-only) · F1 = 0.7523 · r = 0.989',
        valueText: '0.6291',
        fraction: 0.6291,
        isPixelogy: true,
      },
      {
        label: 'Pixelogy 0.3.0 Neural (default 0.50)',
        sub: 'Unmodified 0.50/0.50 thresholds · F1 = 0.7127 · r = 0.885',
        valueText: '0.5664',
        fraction: 0.5664,
        isPixelogy: true,
      },
      {
        label: 'Pixelogy 0.3.0 Classical',
        sub: 'Zero ML weights · F1 = 0.6906 · r = 0.9745',
        valueText: '0.5526',
        fraction: 0.5526,
        isPixelogy: true,
      },
      {
        label: 'StarDist 0.9.2 (versatile_he)',
        sub: 'F1@0.5 = 0.6406 · r = 0.9656',
        valueText: '0.4886',
        fraction: 0.4886,
        isPixelogy: false,
      },
      {
        label: 'scikit-image 0.26.0',
        sub: 'F1@0.5 = 0.4283 · r = 0.6769',
        valueText: '0.3009',
        fraction: 0.3009,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'ki67-ihc',
    label: 'Ki-67 IHC (RUO)',
    metricNote: 'DeepLIIF Ki-67 positivity MAE in percentage points (pp) on Cross-Organ Bladder/Lung (n=91). Lower error is better.',
    footnote:
      'Research Use Only (RUO). On Cross-Organ Bladder/Lung (n=91), Pixelogy Neural (MIT) achieves the lowest MAE (4.99 pp, median AE 1.64 pp, r = 0.9782). On held-out Breast Validation (n=66), Pixelogy Classical achieves 3.72 pp MAE (56 MB RAM, 0.0% false-100% tiles) vs QuPath 0.5.1 Hematoxylin 28.16 pp (1.54 GB RAM) and StarDist + DAB 28.44 pp; Pixelogy Neural achieves 7.64 pp MAE with the highest correlation (r = 0.9842) and 84.0% nuclear recall.',
    rows: [
      {
        label: 'Pixelogy 0.3.0 Neural (MIT)',
        sub: 'Cross-organ Bladder/Lung · median AE 1.64 pp · r = 0.9782',
        valueText: '4.99 pp',
        fraction: 4.99 / 12,
        isPixelogy: true,
      },
      {
        label: 'QuPath 0.5.1 (OD sum)',
        sub: 'Warm JVM · median AE 3.64 pp · 1.58 GB RAM',
        valueText: '6.36 pp',
        fraction: 6.36 / 12,
        isPixelogy: false,
      },
      {
        label: 'scikit-image (Hematox.)',
        sub: 'Warm Python · median AE 5.06 pp · 63.3 pp Breast Val MAE',
        valueText: '7.05 pp',
        fraction: 7.05 / 12,
        isPixelogy: false,
      },
      {
        label: 'StarDist + DAB',
        sub: 'Warm Python · median AE 3.93 pp · 11.5% false-100% (Breast n=451)',
        valueText: '7.09 pp',
        fraction: 7.09 / 12,
        isPixelogy: false,
      },
      {
        label: 'Pixelogy 0.3.0 Classical',
        sub: 'Fresh CLI · 244 ms · 56 MB RAM · 3.72 pp Breast Val MAE',
        valueText: '7.70 pp',
        fraction: 7.7 / 12,
        isPixelogy: true,
      },
      {
        label: 'QuPath 0.5.1 (Hematox.)',
        sub: 'Warm JVM · median AE 6.22 pp · 1.54 GB RAM',
        valueText: '8.57 pp',
        fraction: 8.57 / 12,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'vol3d',
    label: '3D Nuclei (BBBC024)',
    metricNote: 'Exact-count stack rate on 35 held-out crowded 3D BBBC024 stacks (129×565×807, 58.8M voxels, c00–c75 lowSNR). Higher is better.',
    footnote:
      'Pixelogy Native Neural 3D (8.76 MB MIT ResUNet) matches 700/700 nuclei with 35/35 exact-count stacks and 1.000 mask IoU@0.75 F1 across all 5 crowding/SNR tiers (123.7 s 1T CPU, 1.64 GB RSS). Pixelogy Classical 3D finishes in 9.02 s (1.22 GB RSS, centroid F1 = 0.9914)—5.77× faster than SimpleITK (52.0 s) and 1.91× faster than skimage+scipy (17.2 s, 2.92 GB RSS).',
    rows: [
      {
        label: 'Pixelogy 0.3.0 Neural 3D (MIT)',
        sub: '35/35 stacks · 700/700 GT · mask IoU@0.75 F1 = 1.000 · 1.64 GB',
        valueText: '100.0%',
        fraction: 1.0,
        isPixelogy: true,
      },
      {
        label: 'SimpleITK 2.6.0',
        sub: '33/35 stacks · centroid F1 = 0.9979 · 52.0 s · 2.17 GB',
        valueText: '94.3%',
        fraction: 0.9429,
        isPixelogy: false,
      },
      {
        label: 'Pixelogy 0.3.0 Classical 3D',
        sub: '26/35 stacks · centroid F1 = 0.9914 · 9.02 s · 1.22 GB',
        valueText: '74.3%',
        fraction: 0.7429,
        isPixelogy: true,
      },
      {
        label: 'scikit-image + scipy',
        sub: '7/35 stacks · centroid F1 = 0.9511 · 17.2 s · 2.92 GB',
        valueText: '20.0%',
        fraction: 0.2,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'forensics',
    label: 'Forensics (INT-009/004)',
    metricNote: 'Positive recall across 215 manipulated cases (with 0.0% clean FPR across 238 unmodified images). Higher is better.',
    footnote:
      'Fixed single threshold across all 4 clean cohorts (n=238) and 3 positive cohorts (n=215); zero per-cohort tuning. Pixelogy catches 12/12 lossless blot splices and 204/215 total positives with 0/238 false positives. Known limit (Pillar 4, 46/47 pass): lossy JPEG 8×8 DCT seams can mimic 1D blot splices—pass --no-splice on lossy JPEG/GIF figures.',
    rows: [
      {
        label: 'Pixelogy 0.3.0 Scanner',
        sub: '0/238 clean FP (0.0% FPR) · 12/12 blot splices · 204/215 TP',
        valueText: '94.9%',
        fraction: 0.9488,
        isPixelogy: true,
      },
      {
        label: 'pHash 5.0.3 (8-dihedral)',
        sub: '6/238 clean FP (2.52% FPR) · 0/12 splices · 125/215 TP',
        valueText: '58.1%',
        fraction: 0.5814,
        isPixelogy: false,
      },
      {
        label: 'scikit-image SSIM (8-dihedral)',
        sub: '9/238 clean FP (3.78% FPR) · 4/12 incidental · 116/215 TP',
        valueText: '54.0%',
        fraction: 0.5395,
        isPixelogy: false,
      },
      {
        label: 'OpenCV ORB + RANSAC',
        sub: '7/238 clean FP (2.94% FPR) · 0/12 splices · 111/215 TP',
        valueText: '51.6%',
        fraction: 0.5163,
        isPixelogy: false,
      },
    ],
  },
  {
    id: 'specialists',
    label: 'Specialist ONNX Packs',
    metricNote: 'Held-out accuracy across Pixelogy first-party MIT & verified permissive upstream ONNX packs.',
    footnote:
      'All 16 hosted packs are pinned to Hugging Face commit 9a3455f9 with zero bundled weights in the installer. Pixelogy Denoise 2D lifts noisy BBBC039 PSNR from 21.29 dB to 34.49 dB (+13.21 dB, SSIM 0.396 -> 0.948). Virtual DAPI (RUO) achieves r = 0.8678 (21.84 dB PSNR) on DeepLIIF bc_validation (n=66).',
    rows: [
      {
        label: 'pixelogy-gel-bands-2d (MIT)',
        sub: 'Synthetic gel held-out (n=40) · F1@0.5 · count MAE 0.275 · 139 ms',
        valueText: '0.9967',
        fraction: 0.9967,
        isPixelogy: true,
      },
      {
        label: 'spotiflow-2d-synth-complex (BSD-3)',
        sub: '20 2D puncta fields (782 GT spots) · F1 · RMSE 0.57 px · 107 ms',
        valueText: '0.9726',
        fraction: 0.9726,
        isPixelogy: true,
      },
      {
        label: 'pixelogy-denoise-2d (MIT)',
        sub: 'BBBC039 held-out (n=39) · SSIM (0.396 -> 0.948, +13.21 dB PSNR)',
        valueText: '0.9482',
        fraction: 0.9482,
        isPixelogy: true,
      },
      {
        label: 'pixelogy-scratch-2d (MIT)',
        sub: 'ScratchSeg held-out (n=92) · IoU (+55.5 pp vs 0.358 classical)',
        valueText: '0.9132',
        fraction: 0.9132,
        isPixelogy: true,
      },
      {
        label: 'meta-sam2-hvit-tiny (Apache-2.0)',
        sub: '20 held-out nuclei box prompts · mean IoU (0.949 fluo / 0.871 H&E)',
        valueText: '0.9104',
        fraction: 0.9104,
        isPixelogy: true,
      },
    ],
  },
]

/** Exact 10 single-task 1T CPU speedups from docs/benchmarks/audited_benchmark_data.json. */
export const CLOCK_TASKS: readonly ClockTask[] = [
  {
    id: 'curve_fit_frap',
    label: 'FRAP Fit (SciPy)',
    ref_library: 'scipy 1.17.1',
    pixelogy_ms: 22.0,
    ref_cli_ms: 940.79,
    ref_inproc_ms: 7.83,
    parity_short: 't½ 0.0% err',
  },
  {
    id: 'curve_fit_emsa',
    label: 'EMSA Hill Kd (SciPy)',
    ref_library: 'scipy 1.17.1',
    pixelogy_ms: 29.26,
    ref_cli_ms: 1070.18,
    ref_inproc_ms: 7.25,
    parity_short: 'Kd 0.08% err',
  },
  {
    id: 'coloc_costes',
    label: 'Coloc + Costes (SciPy)',
    ref_library: 'scipy 1.17.1 + numpy 2.4.6',
    pixelogy_ms: 178.78,
    ref_cli_ms: 2132.17,
    ref_inproc_ms: 208.25,
    parity_short: '|Δr|=1.1e-16',
  },
  {
    id: 'vesselness_2d_frangi',
    label: '2D Frangi (skimage)',
    ref_library: 'scikit-image 0.26.0',
    pixelogy_ms: 349.47,
    ref_cli_ms: 2787.51,
    ref_inproc_ms: 893.43,
    parity_short: 'max 0.65% err',
  },
  {
    id: 'vol3d_vs_simpleitk',
    label: '3D Objects vs SimpleITK',
    ref_library: 'SimpleITK 2.6.0',
    pixelogy_ms: 8283.5,
    ref_cli_ms: 62673.1,
    ref_inproc_ms: null,
    parity_short: 'F1 0.999 vs 1.00',
  },
  {
    id: 'rf_pixel_classifier',
    label: 'RF Pixel Classifier (sklearn)',
    ref_library: 'scikit-learn 1.9.1 + skimage 0.26.0',
    pixelogy_ms: 734.17,
    ref_cli_ms: 2465.96,
    ref_inproc_ms: 608.33,
    parity_short: '|ΔFG|=0.06 pp',
  },
  {
    id: 'vol3d_vs_skimage',
    label: '3D Objects vs skimage',
    ref_library: 'scikit-image 0.26.0 + scipy 1.17.1',
    pixelogy_ms: 8283.5,
    ref_cli_ms: 20939.3,
    ref_inproc_ms: null,
    parity_short: 'F1 0.999 vs 0.97',
  },
  {
    id: 'deconv_3d_rl_20',
    label: '3D RL Deconv 20-iter (skimage)',
    ref_library: 'scikit-image 0.26.0',
    pixelogy_ms: 11845.96,
    ref_cli_ms: 17741.19,
    ref_inproc_ms: 16104.52,
    parity_short: 'r=0.99991, flux<1e-06',
  },
  {
    id: 'deconv_3d_rl_10',
    label: '3D RL Deconv 10-iter (skimage)',
    ref_library: 'scikit-image 0.26.0',
    pixelogy_ms: 6744.56,
    ref_cli_ms: 8851.37,
    ref_inproc_ms: 7902.05,
    parity_short: 'r=0.99999, flux<1e-06',
  },
  {
    id: 'hdab_stain_unmixing',
    label: 'H-DAB Unmix (skimage)',
    ref_library: 'scikit-image 0.26.0',
    pixelogy_ms: 449.9,
    ref_cli_ms: 464.0,
    ref_inproc_ms: 90.42,
    parity_short: '0.0% OD err',
  },
]

export interface ProofFigure {
  readonly id: string
  readonly title: string
  readonly src: string
  readonly caption: string
}

export const PROOF_FIGURES: readonly ProofFigure[] = [
  {
    id: 'proof-accuracy',
    title: '2D/3D Nuclei & Ki-67 Accuracy',
    src: './media/pixelogy-accuracy-benchmarks.png',
    caption:
      'Audited v0.3.0 zero-leakage held-out benchmarks across BBBC039 (n=39), BBBC038 fluo (n=53) & H&E (n=23), DeepLIIF Ki-67 IHC (RUO), and crowded 3D BBBC024 stacks (n=35).',
  },
  {
    id: 'proof-forensics-speed',
    title: 'Forensics ROC & 1T CPU Speedups',
    src: './media/pixelogy-forensics-and-speed.png',
    caption:
      'Manuscript duplication & splice screening (0.0% clean FPR across 238 images, 94.9% recall across 215 positives) plus 1-thread CPU timings vs fresh subprocess and warm Python.',
  },
  {
    id: 'proof-qualitative',
    title: 'Qualitative Visual Proof Grid',
    src: './media/pixelogy-qualitative-visual-grid.png',
    caption:
      'Side-by-side held-out crops: dense BBBC038 H&E, crowded BBBC039 fluorescence, 3D BBBC024/BBBC034, SAM 2.1 interactive box prompts, denoising + scratch-wound, and Visium gene overlay.',
  },
]

/* ------------------------------------------------------------------ Reference Catalog */

export type CatalogTabId = 'cli' | 'mcp' | 'models' | 'formats' | 'shortcuts'

export interface CatalogEntry {
  readonly code: string
  readonly title: string
  readonly meta: string
  readonly desc: string
}

export const CLI_CATALOG: readonly CatalogEntry[] = [
  {
    code: 'pixelogy-hpc sniff <path>',
    title: 'Format Sniff',
    meta: 'Tier 1/2/3',
    desc: 'Magic-byte format classification across all 36 recognized bio-imaging containers and OME-Zarr stores.',
  },
  {
    code: 'pixelogy-hpc fixtures list|generate',
    title: 'Starter Fixtures',
    meta: '5 16-bit datasets',
    desc: 'List or materialize the 5 deterministic 16-bit synthetic fixtures (blots, DNA gels, confocal, spatial, colony).',
  },
  {
    code: 'pixelogy-hpc quantify <input> --mode <m>',
    title: 'Core Quantification',
    meta: 'classical | neural',
    desc: 'Run blot, coloc, segment, spatial, histology (--stain he|hdab), or colony quantification with optional --engine neural --model <id>.',
  },
  {
    code: 'pixelogy-hpc audit <input>',
    title: 'Reviewer #2 Audit',
    meta: 'exit 4 on ERROR',
    desc: 'Execute INT-001..INT-011 integrity audit on an image, study JSON, or fixture (--allow-flagged to permit exit 0).',
  },
  {
    code: 'pixelogy-hpc scan-manuscript <files...>',
    title: 'Manuscript Scanner',
    meta: '8-dihedral + splice',
    desc: 'Local cross-panel, cross-folder, intra-panel duplicate and blot-splice scanner (--no-splice for composites/JPEGs; exit 4 on hits).',
  },
  {
    code: 'pixelogy-hpc batch --manifest <file> --out <dir>',
    title: 'Slurm Array Batch',
    meta: 'Rayon parallel',
    desc: 'Shard cohorts automatically via SLURM_ARRAY_TASK_ID / --shard-index and --threads / SLURM_CPUS_PER_TASK.',
  },
  {
    code: 'pixelogy-hpc export-figure <scene> --format svg|pdf|tiff',
    title: 'Publication Export',
    meta: 'Preflight gated',
    desc: 'Export FigureSceneIR JSON to SVG, zero-JPEG PDF, or PLOS-PACE LZW TIFF with journal DPI/width preflight.',
  },
  {
    code: 'pixelogy-hpc models list | pull | verify | remove',
    title: 'Model Zoo Manager',
    meta: '16 HF + BioImage.IO',
    desc: 'Download, SHA-256-verify, list, or import-bioimageio rdf.yaml ONNX packs into ~/.pixelogy/models (0700/0600).',
  },
  {
    code: 'pixelogy-hpc study inspect|query|verify <dir>',
    title: 'Study Archives',
    meta: 'SHA-256 verified',
    desc: 'Inspect manifests, verify cryptographic checksums, and sort/paginate CSV tables inside .pixelogy-study bundles.',
  },
  {
    code: 'pixelogy-hpc v2 deconv <input> --iterations <n>',
    title: '2D/3D RL Deconvolution',
    meta: 'Pure-Rust FFT',
    desc: 'Richardson-Lucy 2D/3D FFT deconvolution with Gaussian or Gibson-Lanni PSF and optional TV regularization.',
  },
  {
    code: 'pixelogy-hpc v2 objects3d <input>',
    title: '3D Objects & Morphometry',
    meta: 'Volume + sphericity',
    desc: '3D connected-components and watershed segmentation with calibrated volume (µm³), Crofton surface area, and sphericity.',
  },
  {
    code: 'pixelogy-hpc v2 pathology --assay ihc|stain|cavalieri|fractionator',
    title: 'Pathology & IHC (RUO)',
    meta: 'RUO · optional --mask',
    desc: 'Ki-67 %, HER2, ER/PR Allred, PD-L1 TPS/CPS, 5 brightfield special stains, and stereology.',
  },
  {
    code: 'pixelogy-hpc v2 similar-tissue | smart-wand | register-slides',
    title: 'Pathology AI Engines (RUO)',
    meta: '4 native commands',
    desc: 'Multi-scale tissue patch search, edge-snapping wand, tumor-margin-bands (cells/mm²), and serial-slide registration.',
  },
  {
    code: 'pixelogy-hpc v2 spatial-omics inspect | query-gene <path>',
    title: 'Spatial Omics',
    meta: 'Visium / .h5ad / .zarr',
    desc: 'Inspect spatial transcriptomics stores and query per-spot gene expression honoring raw vs normalized layers.',
  },
  {
    code: 'pixelogy-hpc v2 emsa | dige | cytokine-array | tlc | blot',
    title: 'Molecular Biology V2',
    meta: '5 gel/blot engines',
    desc: 'EMSA Hill/Langmuir Kd, 2D-PAGE DIGE spot matching, tilted cytokine arrays, TLC Rf, and blot normalization.',
  },
  {
    code: 'pixelogy-hpc v2 microbio | assays | em | physio | onnx-run',
    title: 'Full V2 Assay & Neural Suite',
    meta: '26 Rust subcommands',
    desc: 'Headless suite: microbio, assays, fish (RUO), comet, frap, physio, em, preclinical (RUO), biophysics, vesselness, classify-pixels, restore, and onnx-run.',
  },
  {
    code: 'pixelogy recipe transpile <file> --target python|ijm',
    title: 'Zero-Lock-In Ejection',
    meta: 'Node CLI',
    desc: 'Transpile any recorded RecipeV1 JSON into standalone Python (scikit-image + tifffile) or ImageJ macro (.ijm).',
  },
  {
    code: 'pixelogy init-agent / install-agent / doctor / mcp',
    title: 'AI Agent & MCP Setup',
    meta: '6 hosts · 58 tools',
    desc: 'Scaffold project rules, register Claude/Codex/Gemini/ChatGPT/Ollama safely with .bak backups, and serve MCP over stdio.',
  },
]

export const MCP_CATALOG: readonly CatalogEntry[] = [
  // 30 Core tools (packages/mcp-server/src/tools.ts)
  { code: 'sniff_format', title: 'Format Sniff', meta: 'Core (1/30)', desc: 'Classify magic bytes across all 36 recognized bio-imaging formats.' },
  { code: 'inspect_image', title: 'Inspect Image', meta: 'Core (2/30)', desc: 'Return OME calibration, dimensions, bit depth, and scrubbed metadata.' },
  { code: 'list_fixtures', title: 'List Fixtures', meta: 'Core (3/30)', desc: 'List the 5 deterministic 16-bit synthetic starter fixtures.' },
  { code: 'load_fixture', title: 'Load Fixture', meta: 'Core (4/30)', desc: 'Generate and load a synthetic 16-bit fixture into the active workspace.' },
  { code: 'get_provenance', title: 'Get Provenance', meta: 'Core (5/30)', desc: 'Return immutable raw SHA-256 digest, calibration, and audit log metadata.' },
  { code: 'get_privacy_policy', title: 'Privacy Policy', meta: 'Core (6/30)', desc: 'Inspect active server-enforced privacy tier (open / metrics_only / airgapped).' },
  { code: 'get_biosuite_status', title: 'BioSuite Status', meta: 'Core (7/30)', desc: 'Probe local Open Science Infra bridges (:47851, :47841, :47831).' },
  { code: 'render_preview_png', title: 'Render Preview PNG', meta: 'Core (8/30)', desc: 'Render annotated PNG preview (blocked in metrics_only privacy tier).' },
  { code: 'set_display_lut', title: 'Set Display LUT', meta: 'Core (9/30)', desc: 'Update display LUT and contrast window without altering raw buffers.' },
  { code: 'toggle_hilo', title: 'Toggle HiLo', meta: 'Core (10/30)', desc: 'Enable or disable pre-interpolation cyan floor / magenta ceiling overlay.' },
  { code: 'set_cvd_mode', title: 'Set CVD Mode', meta: 'Core (11/30)', desc: 'Simulate linear-RGB Vienot/Brettel color-vision deficiency.' },
  { code: 'detect_lanes', title: 'Detect Lanes', meta: 'Core (12/30)', desc: 'Detect vertical/curved blot or gel lanes on raw 16-bit pixels.' },
  { code: 'quantify_bands', title: 'Quantify Bands', meta: 'Core (13/30)', desc: 'Integrate band densities across lanes with per-band saturation audit.' },
  { code: 'calibrate_mw', title: 'Calibrate MW', meta: 'Core (14/30)', desc: 'Fit ladder migration positions to kDa or base-pair standards.' },
  { code: 'normalize_blot', title: 'Normalize Blot', meta: 'Core (15/30)', desc: 'Normalize target bands against Total Protein (TPN) or housekeeping controls.' },
  { code: 'compute_colocalization', title: 'Compute Coloc2', meta: 'Core (16/30)', desc: 'Compute Pearson r, Manders tM1/tM2, Li ICQ, and seeded Costes p-value.' },
  { code: 'detect_puncta', title: 'Detect Puncta', meta: 'Core (17/30)', desc: 'Detect diffraction-limited fluorescence spots with calibrated µm coordinates.' },
  { code: 'segment_cells', title: 'Segment Cells', meta: 'Core (18/30)', desc: 'Deterministic WASM Otsu + H-maxima watershed cell/nuclear segmentation.' },
  { code: 'compute_spatial_metrics', title: 'Spatial Metrics', meta: 'Core (19/30)', desc: 'Compute nearest-neighbor distances and edge-corrected Ripley K / Besag L.' },
  { code: 'quantify_assay', title: 'Quantify Assay', meta: 'Core (20/30)', desc: 'Run clonogenic colony survival, spheroid viability, or wound closure.' },
  { code: 'run_reviewer2_audit', title: 'Reviewer #2 Audit', meta: 'Core (21/30)', desc: 'Run deterministic INT-001..INT-011 scientific integrity audit.' },
  { code: 'generate_methods_text', title: 'Generate Methods', meta: 'Core (22/30)', desc: 'Draft Nature Reporting Summary / Cell STAR Methods / QUAREP-LiMi text.' },
  { code: 'compose_figure', title: 'Compose Figure', meta: 'Core (23/30)', desc: 'Build millimeter/point FigureSceneIR using journal presets (Nature..PLOS).' },
  { code: 'export_figure_package', title: 'Export Source Pack', meta: 'Core (24/30)', desc: 'Assemble lossless submission manifest with vector figure & raw source data.' },
  { code: 'apply_recipe', title: 'Apply Recipe', meta: 'Core (25/30)', desc: 'Validate RecipeV1 JSON enforcing the Display != Quantification firewall.' },
  { code: 'transpile_recipe', title: 'Transpile Recipe', meta: 'Core (26/30)', desc: 'Export RecipeV1 to standalone Python (scikit-image) or ImageJ macro (.ijm).' },
  { code: 'push_proposed_overlay', title: 'Proposed Overlay', meta: 'Core (27/30)', desc: 'Stage dashed AI-proposed ROI/lane/mask in Studio for Accept/Edit/Reject.' },
  { code: 'handoff_sigcurve', title: 'Handoff SigCurve', meta: 'Core (28/30)', desc: 'Emit replicate-first SuperPlot sigcurve-handoff-v1 payload (:47841).' },
  { code: 'handoff_flowcyto', title: 'Handoff FlowCyto', meta: 'Core (29/30)', desc: 'Generate flowcyto-handoff-v1 lossless float32 FCS 3.1 payload (:47831).' },
  { code: 'match_pstash_gel', title: 'Match pStash Gel', meta: 'Core (30/30)', desc: 'Verify observed agarose gel fragments against pStash digest/PCR plans.' },
  // 15 V2 tools (packages/mcp-server/src/v2-tools.ts)
  { code: 'pixelogy_scan_manuscript', title: 'Scan Manuscript', meta: 'V2 (31/58)', desc: 'Local 8-dihedral duplicate, intra-panel clone, and blot-splice scanner.' },
  { code: 'pixelogy_deconvolve', title: '2D/3D Deconvolve', meta: 'V2 (32/58)', desc: 'Pure-Rust 2D/3D Richardson-Lucy deconvolution with Gaussian/Gibson-Lanni PSF.' },
  { code: 'pixelogy_objects_3d', title: '3D Objects', meta: 'V2 (33/58)', desc: '3D watershed & connected components reporting µm³ volume and sphericity.' },
  { code: 'pixelogy_vesselness', title: 'Frangi Vesselness', meta: 'V2 (34/58)', desc: 'Multi-scale Hessian 2D/3D Frangi vesselness / tubeness filter.' },
  { code: 'pixelogy_classify_pixels', title: 'Pixel Classifier', meta: 'V2 (35/58)', desc: 'Train/run deterministic ChaCha8 Random Forest multi-scale pixel classifier.' },
  { code: 'pixelogy_molbio_analyze', title: 'MolBio Analyze', meta: 'V2 (36/58)', desc: 'EMSA Hill Kd, 2D-PAGE DIGE spot match, tilted cytokine array, and TLC Rf.' },
  { code: 'pixelogy_cellbio_analyze', title: 'CellBio Analyze', meta: 'V2 (37/58)', desc: 'RNAscope/smFISH/DNA-FISH (RUO), FRAP, Comet, and cell-cycle/micronucleus.' },
  { code: 'pixelogy_microbio_analyze', title: 'MicroBio Analyze', meta: 'V2 (38/58)', desc: 'Kirby-Bauer halos, viral plaque/FFU, blue-white/GFP, ELISPOT, and organoids.' },
  { code: 'pixelogy_pathology_analyze', title: 'Pathology Analyze', meta: 'V2 RUO (39/58)', desc: 'RUO H&E/H-DAB unmixing, Ki-67, HER2, Allred, PD-L1, special stains, stereology.' },
  { code: 'pixelogy_em_analyze', title: 'EM Analyze', meta: 'V2 (40/58)', desc: 'TEM/SEM mitochondria, ER contact, myelin g-ratio, vesicles, and 2D FFT d-spacing.' },
  { code: 'pixelogy_physiology_analyze', title: 'Physiology Analyze', meta: 'V2 (41/58)', desc: 'Calcium dF/F0, FRET, cardiomyocyte/cilia beat, arena behavior, and CASA.' },
  { code: 'pixelogy_preclinical_analyze', title: 'Preclinical Analyze', meta: 'V2 RUO (42/58)', desc: 'RUO IVIS photon flux, Micro-CT bone morphometry, and 3D tumor volume.' },
  { code: 'pixelogy_biophysics_analyze', title: 'Biophysics Analyze', meta: 'V2 (43/58)', desc: 'FLIM (g,s) phasor lifetimes and SMLM DBSCAN + FRC resolution.' },
  { code: 'pixelogy_models_list', title: 'Models List', meta: 'V2 (44/58)', desc: 'List commercial-safe permissive ONNX packs and BYO-ONNX templates.' },
  { code: 'pixelogy_models_inspect', title: 'Models Inspect', meta: 'V2 (45/58)', desc: 'Inspect catalog metadata or lint a user-supplied ONNX manifest.' },
  // 6 V2 Pathology AI tools (packages/mcp-server/src/v2-pathology-ai-tools.ts)
  { code: 'pixelogy_tumor_margin_bands', title: 'Tumor Margin Bands', meta: 'PathAI RUO (46/58)', desc: 'Compute signed interior/exterior distance band areas and cells/mm².' },
  { code: 'pixelogy_find_similar_tissue', title: 'Find Similar Tissue', meta: 'PathAI RUO (47/58)', desc: 'Multi-scale tissue patch embeddings & 1-click morphology similarity search.' },
  { code: 'pixelogy_slide_embeddings_mil', title: 'Slide Attention-MIL', meta: 'PathAI RUO (48/58)', desc: 'Pure-Rust gated Attention-MIL classifier over tissue patch embeddings.' },
  { code: 'pixelogy_phenotype_cells', title: 'Phenotype Cells', meta: 'PathAI RUO (49/58)', desc: 'Extract core and microenvironment ring features for multi-class phenotyping.' },
  { code: 'pixelogy_register_serial_slides', title: 'Register Serial Slides', meta: 'PathAI RUO (50/58)', desc: 'Align moving serial slide onto fixed reference across H&E, IHC, and IF.' },
  { code: 'pixelogy_smart_tissue_wand', title: 'Smart Tissue Wand', meta: 'PathAI RUO (51/58)', desc: 'Grow edge-snapping, hole-filled tissue ROI polygon from seed coordinates.' },
  // 7 v0.3.0 tools (packages/mcp-server/src/v3-tools.ts)
  { code: 'pixelogy_models_verify', title: 'Models Verify', meta: 'v0.3.0 (52/58)', desc: 'Constant-time SHA-256 and SPDX license lint verification of local ONNX weights.' },
  { code: 'pixelogy_models_run', title: 'Models Run', meta: 'v0.3.0 (53/58)', desc: 'Verify and execute a local ONNX pack against a workspace image.' },
  { code: 'pixelogy_study_inspect', title: 'Study Inspect', meta: 'v0.3.0 (54/58)', desc: 'Inspect a .pixelogy-study bundle manifest and table inventory.' },
  { code: 'pixelogy_study_query', title: 'Study Query', meta: 'v0.3.0 (55/58)', desc: 'Verify SHA-256 and run sorted/paginated queries on .pixelogy-study CSV tables.' },
  { code: 'pixelogy_study_verify', title: 'Study Verify', meta: 'v0.3.0 (56/58)', desc: 'Full cryptographic SHA-256 verification of study.json, masks, and CSVs.' },
  { code: 'pixelogy_spatial_omics_inspect', title: 'Spatial Omics Inspect', meta: 'v0.3.0 (57/58)', desc: 'Inspect 10x Visium CytAssist, AnnData .h5ad, or SpatialData .zarr stores.' },
  { code: 'pixelogy_spatial_omics_query_gene', title: 'Spatial Query Gene', meta: 'v0.3.0 (58/58)', desc: 'Query per-spot gene expression and summary stats honoring raw vs normalized layers.' },
]

export const MODEL_ZOO_CATALOG: readonly CatalogEntry[] = [
  // 8 First-Party MIT Native Packs (pinned HF commit 9a3455f9)
  { code: 'pixelogy-nuclei-2d-fluo', title: 'Pixelogy Nuclei 2D Fluorescence', meta: 'MIT · 6.7 MB · Tier A', desc: 'Pinned HF first-party MobileUNetV2 fluorescence nuclei (FP16 3.41 MB, tract-onnx). AP@0.5 = 0.891 on held-out BBBC039.' },
  { code: 'pixelogy-nuclei-2d-brightfield', title: 'Pixelogy Nuclei 2D Brightfield H&E/IHC', meta: 'MIT · 6.7 MB · Tier A', desc: 'Pinned HF first-party RGB brightfield H&E & IHC nuclei (FP16 3.41 MB, tract-onnx). 4.99 pp cross-organ Ki-67 MAE.' },
  { code: 'pixelogy-nuclei-3d', title: 'Pixelogy Nuclei 3D Anisotropic ResUNet', meta: 'MIT · 8.8 MB · Tier B', desc: 'Pinned HF 5-channel [fg, boundary, dz, dy, dx] 3D nuclei (FP16 4.39 MB, ORT). 35/35 exact BBBC024 stacks.' },
  { code: 'pixelogy-cells-2d-dual', title: 'Pixelogy Cells + Nuclei 2D Dual-Head', meta: 'MIT · 6.7 MB · Tier A', desc: 'Pinned HF 8-channel dual-head joint nuclei + whole-cell segmentation from cytoplasm + DAPI (FP16 3.41 MB).' },
  { code: 'pixelogy-scratch-2d', title: 'Pixelogy Scratch Wound 2D Phase Contrast', meta: 'MIT · 4.2 MB · Tier A', desc: 'Pinned HF phase-contrast wound-gap segmentation (FP16 2.15 MB, tract-onnx). 0.913 IoU on held-out ScratchSeg.' },
  { code: 'pixelogy-virtual-dapi-2d', title: 'Pixelogy Virtual DAPI 2D', meta: 'MIT · 4.2 MB · Tier A', desc: 'Pinned HF virtual DAPI synthesis from brightfield IHC/H&E for exploration & localization (r = 0.868).' },
  { code: 'pixelogy-gel-bands-2d', title: 'Pixelogy Western Blot & DNA Gel Bands 2D', meta: 'MIT · 4.2 MB · Tier A', desc: 'Pinned HF curved, smiling, and doublet band segmentation via boundary-watershed decoding (F1 = 0.997).' },
  { code: 'pixelogy-denoise-2d', title: 'Pixelogy Denoise 2D Fluorescence', meta: 'MIT · 5.4 MB · Tier A', desc: 'Pinned HF self-supervised Poisson-Gaussian restoration (+13.21 dB PSNR, SSIM 0.948 on BBBC039).' },
  // 8 Verified Permissive Upstream Packs (pinned HF commit 9a3455f9)
  { code: 'instanseg-2d-brightfield-nuclei-onnx', title: 'InstanSeg 2D Brightfield Nuclei', meta: 'Apache-2.0 · 14.6 MB', desc: 'Pinned HF upstream InstanSeg brightfield ONNX pack (Tier A). Strong seed counts (r = 0.945); narrow-sigma caveat for full masks.' },
  { code: 'instanseg-2d-single-channel-nuclei-onnx', title: 'InstanSeg 2D Fluorescence Nuclei', meta: 'Apache-2.0 · 14.6 MB', desc: 'Pinned HF upstream InstanSeg DAPI/Hoechst ONNX pack (Tier A). Strong seed counts (r = 0.967–0.983); narrow-sigma caveat for full masks.' },
  { code: 'spotiflow-2d-synth-complex-onnx', title: 'Spotiflow 2D Synthetic Complex Puncta', meta: 'BSD-3 · 36.2 MB', desc: 'Pinned HF subpixel 2D smFISH/puncta detector (Tier A; F1 = 0.973, RMSE 0.57 px across 20 test fields).' },
  { code: 'spotiflow-2d-hybiss-onnx', title: 'Spotiflow 2D HybISS Fluorescence Spots', meta: 'BSD-3 · 36.2 MB', desc: 'Pinned HF HybISS-trained subpixel fluorescence puncta detector via built-in tract-onnx (Tier A).' },
  { code: 'stardist-2d-versatile-fluo-onnx', title: 'StarDist 2D Versatile Fluorescence', meta: 'BSD-3 · 5.5 MB', desc: 'Pinned HF star-convex polygon nuclear segmentation trained on DSB 2018 fluorescence (CC0, Tier A).' },
  { code: 'meta-sam2-hvit-tiny-onnx', title: 'Meta SAM 2.1 Hiera-Tiny Interactive', meta: 'Apache-2.0 · 120 MB', desc: 'Pinned HF interactive encoder (104.3 MB) + decoder (15.8 MB) for WebGPU/ORT point & box prompts (0.910 mean IoU).' },
  { code: 'cellseg3d-wnet3d-onnx', title: 'CellSeg3D WNet3D Lightsheet/Confocal', meta: 'MIT · 392 MB · Tier B', desc: 'Pinned HF self-supervised 3D WNet3D cell segmentation trained on mesoSPIM whole-brain volumes (ORT).' },
  { code: 'spotiflow-3d-synth-onnx', title: 'Spotiflow 3D Volumetric Puncta', meta: 'BSD-3 · 108 MB · Tier B', desc: 'Pinned HF 3D stereographic flow regression for volumetric smFISH and diffraction-limited puncta (ORT).' },
  // 6 Additional BYO-ONNX Architecture Templates
  { code: 'instanseg-2d-multiplex-if-cells-onnx', title: 'InstanSeg 2D Multiplex IF Cells', meta: 'Apache-2.0 · BYO', desc: 'Supply your own channel-invariant multiplex IF .onnx + SHA-256 via scripts/export_byo_onnx.py (Tier A).' },
  { code: 'careamics-n2v2-2d-denoise-onnx', title: 'CAREamics N2V2 2D Denoising', meta: 'BSD-3 · BYO', desc: 'Supply your own self-supervised N2V2 .onnx + SHA-256 trained on your microscope (Tier A).' },
  { code: 'panseg-2d-confocal-boundary-onnx', title: 'PlantSeg 2D Confocal Boundary', meta: 'MIT · BYO', desc: 'Supply your own 2D confocal boundary watershed .onnx + SHA-256 (Tier A).' },
  { code: 'nnunet-v2-2d-byo-onnx', title: 'nnU-Net v2 2D PlainConvUNet', meta: 'Apache-2.0 · BYO', desc: 'Supply your own user-trained nnU-Net v2 2D boundary watershed .onnx + SHA-256 (Tier A).' },
  { code: 'panseg-3d-confocal-onnx', title: 'PlantSeg 3D Confocal/Lightsheet', meta: 'MIT · BYO · Tier B', desc: 'Supply your own 3D confocal/lightsheet boundary .onnx + SHA-256 for browser ORT / dynamic GPU.' },
  { code: 'trackastra-byo-clean-onnx', title: 'Trackastra Cell Tracking Transformer', meta: 'BSD-3 · BYO · Tier B', desc: 'Supply your own Trackastra .onnx + SHA-256 trained on synthetic or CC-BY-4.0 tracks.' },
]

export const FORMAT_CATALOG: readonly CatalogEntry[] = [
  // 27 Tier-1 Native
  { code: 'TIFF (.tif / .tiff)', title: 'Standard Scientific TIFF', meta: 'Tier 1 Native', desc: '8/12/14/16-bit & float32, LZW/Deflate/Uncompressed, 2D & 3D stacks.' },
  { code: 'BigTIFF (.btf / .tif)', title: '64-Bit BigTIFF', meta: 'Tier 1 Native', desc: 'Large (>4 GiB) microscopy and whole-slide containers.' },
  { code: 'OME-TIFF (.ome.tif)', title: 'OME-TIFF 5D', meta: 'Tier 1 Native', desc: 'Preserves OME-XML physical calibration (µm/px), channels, Z, and T axes.' },
  { code: 'OME-Zarr v0.4 (.zarr)', title: 'OME-NGFF v0.4', meta: 'Tier 1 Native', desc: 'Chunked multiscale pyramids and HCS plate layouts.' },
  { code: 'OME-Zarr v0.5 (.zarr)', title: 'OME-NGFF v0.5', meta: 'Tier 1 Native', desc: 'Zarr v3 metadata & multiscale coordinate transforms.' },
  { code: 'ImageJ TIFF (.tif)', title: 'ImageJ 5D Hyperstack', meta: 'Tier 1 Native', desc: 'Reads ImageJ hyperstack axes, LUTs, and physical micron spacing.' },
  { code: 'ImageJ ROI (.roi)', title: 'ImageJ Single ROI', meta: 'Tier 1 Native', desc: 'Bidirectional import/export of Fiji rectangle, oval, line, polygon & freehand ROIs.' },
  { code: 'ImageJ ROI Archive (.zip)', title: 'ImageJ ROI Manager Zip', meta: 'Tier 1 Native', desc: 'Multi-ROI Fiji archives imported straight onto the active image.' },
  { code: 'Cytiva Gel (.gel)', title: 'Molecular Dynamics GEL', meta: 'Tier 1 Native', desc: 'Automatic square-root linearization (I = raw^2 * scale) for accurate densitometry.' },
  { code: 'LI-COR TIFF (.tif)', title: 'LI-COR Odyssey TIFF', meta: 'Tier 1 Native', desc: '16-bit multi-channel infrared Western blot containers.' },
  { code: 'LI-COR Archive (.zip)', title: 'LI-COR Study Zip', meta: 'Tier 1 Native', desc: 'Bundled multi-channel LI-COR Odyssey blot packages.' },
  { code: 'Akoya QPTIFF (.qptiff)', title: 'Akoya Multiplex QPTIFF', meta: 'Tier 1 Native', desc: 'High-plex fluorescence whole-slide pyramids and biomarker metadata.' },
  { code: 'Aperio SVS (.svs)', title: 'Aperio Whole-Slide', meta: 'Tier 1 Native', desc: 'JPEG & JPEG2000 pathology whole-slide pyramids with MPP calibration.' },
  { code: 'Zeiss CZI (.czi)', title: 'Zeiss ZISRAW CZI', meta: 'Tier 1 Native', desc: 'Multi-channel fluorescence, Z-stacks, and physical scaling without Java.' },
  { code: 'Zeiss LSM (.lsm)', title: 'Zeiss LSM Confocal', meta: 'Tier 1 Native', desc: 'Legacy Zeiss confocal laser-scanning stacks and voxel sizes.' },
  { code: 'PNG (.png)', title: 'Lossless PNG', meta: 'Tier 1 Native', desc: '8-bit and 16-bit lossless grayscale/RGB scientific figures and tiles.' },
  { code: 'JPEG (.jpg / .jpeg)', title: 'JPEG Raster', meta: 'Tier 1 Native', desc: 'Standard brightfield/camera raster (use --no-splice in manuscript scanner).' },
  { code: 'GIF (.gif)', title: 'GIF Raster / Frames', meta: 'Tier 1 Native', desc: 'Legacy web figures and multi-frame raster sequences.' },
  { code: 'BMP (.bmp)', title: 'Windows Bitmap', meta: 'Tier 1 Native', desc: 'Uncompressed grayscale and RGB camera captures.' },
  { code: 'DICOM (.dcm)', title: 'Medical DICOM (RUO)', meta: 'Tier 1 Native', desc: 'Preclinical Micro-CT and volumetric imaging with slice spacing.' },
  { code: 'NIfTI (.nii / .nii.gz)', title: 'NIfTI 3D Volume (RUO)', meta: 'Tier 1 Native', desc: '3D/4D preclinical and neuroimaging volumes with affine voxel spacing.' },
  { code: 'NRRD (.nrrd)', title: 'Nearly Raw Raster Data', meta: 'Tier 1 Native', desc: '3D biomedical volumes with explicit space directions and units.' },
  { code: 'RIFF AVI (.avi)', title: 'Scientific AVI Video', meta: 'Tier 1 Native', desc: 'MJPG, BI_RGB, and Y800 uncompressed microscopy and behavior movies.' },
  { code: 'Imaris (.ims)', title: 'Bitplane Imaris HDF5', meta: 'Tier 1 Native', desc: 'Multi-resolution 3D/4D confocal and lightsheet HDF5 pyramids.' },
  { code: 'AnnData (.h5ad)', title: 'AnnData Spatial Omics', meta: 'Tier 1 Native', desc: 'Embedded tissue imagery + gene expression matrices (raw & normalized layers).' },
  { code: 'SpatialData (.zarr)', title: 'scverse SpatialData Zarr', meta: 'Tier 1 Native', desc: 'Multiscale tissue imagery, labels, shapes, and gene tables.' },
  { code: '10x Visium CytAssist', title: '10x Visium Directory', meta: 'Tier 1 Native', desc: 'Tissue H&E + scalefactors + spot coordinates and feature matrices.' },
  // 8 Tier-2 Native
  { code: 'Nikon ND2 (.nd2)', title: 'Nikon NIS-Elements', meta: 'Tier 2 Native', desc: 'Native pure-Rust chunk/frame reader for Nikon fluorescence and Z-stacks.' },
  { code: 'Leica LIF (.lif)', title: 'Leica Image Format', meta: 'Tier 2 Native', desc: 'Multi-series Leica confocal containers without Java Bio-Formats.' },
  { code: 'Bio-Rad SCN (.scn)', title: 'Bio-Rad Image Lab SCN', meta: 'Tier 2 Native', desc: 'ChemiDoc and Gel Doc 16-bit raw blot/gel acquisitions.' },
  { code: 'Hamamatsu NDPI (.ndpi)', title: 'Hamamatsu NanoZoomer', meta: 'Tier 2 Native', desc: 'Whole-slide brightfield pathology pyramids.' },
  { code: '3DHISTECH MRXS (.mrxs)', title: 'MIRAX Whole-Slide', meta: 'Tier 2 Native', desc: 'Pathology slide index + companion .dat tile pyramid reader.' },
  { code: 'Olympus VSI (.vsi)', title: 'Olympus CellSens VSI', meta: 'Tier 2 Native', desc: 'Native VSI reader (multi-GB .ets companions emit structured exit 3 guidance).' },
  { code: 'Olympus OIB (.oib)', title: 'Olympus FluoView OIB', meta: 'Tier 2 Native', desc: 'Compound binary FluoView confocal stacks.' },
  { code: 'Olympus OIR (.oir)', title: 'Olympus FluoView OIR', meta: 'Tier 2 Native', desc: 'Native REF_LSM0 chunk decoder verified on real confocal volumes.' },
  // 1 Tier-3 External Bridge
  { code: 'Leica WSI SCN (.scn)', title: 'Leica Slide Scanner SCN', meta: 'Tier 3 Bridge (exit 3)', desc: 'Returns structured ExternalBridgeRequired recommending 16-bit OME-TIFF or bioformats2raw.' },
]

export const SHORTCUT_CATALOG: readonly CatalogEntry[] = [
  { code: '⌘K (Fiji: ⌘⇧P)', title: 'Command Palette', meta: 'Studio Global', desc: 'Search all 8 Studio modes, 35+ assays, starter fixtures, and actions.' },
  { code: '⌘O / ⌘J', title: 'Open Image / Copilot', meta: 'Studio Global', desc: 'Open local image files or toggle the AI Copilot drawer.' },
  { code: '⌘/ or ?', title: 'Workflow Guides & Keymap', meta: 'Studio Global', desc: 'Switch between Pixelogy Default and Fiji Classic Keymap; open Guide Book.' },
  { code: '1–9 / Alt+1–9 / 0', title: 'Channels · Solo · Composite', meta: 'Multi-Channel', desc: 'Toggle individual channels, solo one channel (or Alt+Click eye), or restore composite.' },
  { code: ', / . and [ / ]', title: 'Scrub Z-Slice / Timepoint', meta: '3D / 4D', desc: 'Step smoothly through Z planes and timepoints at 60 fps.' },
  { code: '⇧K (Fiji: ⌘K) / ⌘M', title: 'Plot Profile / Measure Raw', meta: 'Quantification', desc: 'Inspect raw pixel line profiles or measure active ROI on immutable raw buffers.' },
  { code: '⌘0 / ⌘1 / ⇧Z', title: 'Fit / 1:1 / Display Panel', meta: 'Viewport', desc: 'Fit image to viewport, jump to 1:1 native pixels, or open Display channels.' },
  { code: '⌘Z / ⌘⇧Z', title: 'Undo / Redo', meta: 'History', desc: 'Unlimited event-sourced undo/redo history.' },
  { code: 'V R O L P F B W C H', title: 'ROI, Brush & Navigation Tools', meta: 'Canvas Tools', desc: 'Select, Rect, Oval, Line, Polygon, Freehand, Brush RF, Smart Wand, Points, Pan.' },
]

/* ------------------------------------------------------------------ Honest comparison & Migration */

export interface HonestRow {
  readonly situation: string
  readonly useInstead: string
  readonly reason: string
}

export const HONEST_TABLE_ROWS: readonly HonestRow[] = [
  {
    situation: 'Clinical pathology diagnosis or patient care',
    useInstead: 'Cleared IVD / clinical viewer',
    reason: 'Pixelogy pathology, FISH, and preclinical modules are strictly Research Use Only (RUO) and not FDA/CE cleared.',
  },
  {
    situation: 'Deep custom ImageJ plugin pipelines (e.g., TrackMate, BigStitcher, MorphoLibJ)',
    useInstead: 'Fiji / ImageJ2',
    reason: 'Fiji has decades of community plugins. Pixelogy exchanges .roi/.zip and transpiles .ijm macros so you can use both.',
  },
  {
    situation: 'Interactive gigapixel WSI annotation & Groovy scripting across multi-GB slides',
    useInstead: 'QuPath',
    reason: 'QuPath excels at multi-hour WSI curation and TMA dearraying. Exchange annotations with Pixelogy via standard .geojson.',
  },
  {
    situation: 'Training new neural models or iterating over thousands of small NumPy arrays in memory',
    useInstead: 'Python / PyTorch / napari',
    reason: 'Warm in-process Python outperforms a fresh CLI subprocess on 4 of 8 measured CPU tasks (e.g., FRAP 7.8 ms vs 22 ms). Train in PyTorch and export to ONNX.',
  },
  {
    situation: 'High-content plate screening with complex multi-step relational SQL schemas',
    useInstead: 'CellProfiler',
    reason: 'CellProfiler’s module graph is battle-tested for large pharmaceutical plate databases; Pixelogy focuses on fast single-binary workflows.',
  },
  {
    situation: 'Detecting arbitrary free-angle (non-90°) forensic rotations in published PDFs',
    useInstead: 'Specialized forensic audit tools',
    reason: 'Pixelogy’s local scanner checks all 8 orthogonal 90°-increment dihedral symmetries and 1D blot splices, not arbitrary non-90° rotations.',
  },
]

export interface MigrationRow {
  readonly legacy: string
  readonly pixelogy: string
  readonly detail: string
}

export const MIGRATION_ROWS: readonly MigrationRow[] = [
  {
    legacy: 'Fiji: Image -> Adjust -> Brightness/Contrast (risk of Apply)',
    pixelogy: 'Display panel (⇧Z) — Display != Quantification Firewall',
    detail: 'GPU-only display windowing and gamma. Raw 16-bit buffers are compile-time read-only for quantification.',
  },
  {
    legacy: 'Fiji: Analyze -> Gels -> Select First Lane + Plot Lanes',
    pixelogy: 'Mode 1 · Detect Curved Lanes (⌘1) + TPN + HiLo',
    detail: 'Viterbi curved-lane tracking, pre-interpolation HiLo ceiling check (INT-001), monotonic PCHIP kDa fit, and PLOS "X" Source Data.',
  },
  {
    legacy: 'Fiji: Plugins -> Coloc 2 (Costes randomization)',
    pixelogy: 'Mode 2 · Coloc2 (Costes + ChaCha8Rng PSF blocks)',
    detail: '0-bit drift across Desktop, WebGPU, and Slurm CLI; |Δr| = 1.1e-16 against SciPy in 179 ms.',
  },
  {
    legacy: 'Fiji: ROI Manager (.roi / .zip) & Plot Profile (⌘K)',
    pixelogy: 'Drag .roi/.zip onto canvas + Fiji Classic Keymap (⌘/)',
    detail: 'Full bidirectional .roi/.zip import/export and optional 1-click Fiji Classic shortcuts (⌘K Plot Profile, ⌘⇧P Command Finder).',
  },
  {
    legacy: 'QuPath: Stain Vectors + Positive Cell Detection (H-DAB)',
    pixelogy: 'Mode 4 · H-DAB Unmixing + Custom Eyedropper + Ki-67 (RUO)',
    detail: 'Ruifrok-Johnston unmixing, 3.72 pp MAE on DeepLIIF Breast Val (56 MB RAM vs 1.54 GB JVM), and bidirectional .geojson ROIs.',
  },
  {
    legacy: 'CellProfiler: IdentifyPrimaryObjects -> ExportToSpreadsheet',
    pixelogy: 'Mode 2/3 · Segment (Classical or MIT ONNX) -> .pixelogy-study / Batch',
    detail: 'Single static binary on Slurm arrays with SHA-256 manifests and 1-click standalone Python/IJM recipe ejection.',
  },
]

/* ------------------------------------------------------------------ FAQ */

export interface FaqItem {
  readonly q: string
  readonly a: string
}

export const FAQ_ITEMS: readonly FaqItem[] = [
  {
    q: 'macOS says "Pixelogy.app is damaged" or blocks first launch',
    a: 'Initial macOS .dmg / Pixelogy.app downloads are ad-hoc signed (not Apple Developer ID notarized; subsequent in-app Tauri updater bundles are Ed25519-cryptographically signed) and receive a browser quarantine flag. After dragging Pixelogy.app into /Applications, run xattr -cr /Applications/Pixelogy.app once in Terminal, or open System Settings -> Privacy & Security -> Open Anyway.',
  },
  {
    q: 'My 12-bit blot shows magenta HiLo pixels even though bands look dim',
    a: 'Many scientific cameras store 12-bit (max 4,095) or 14-bit (max 16,383) sensor readings inside a 16-bit TIFF container. Pixelogy checks exact raw detector ceilings before interpolation so hidden saturation is never missed. Verify the detector bit-depth selector in Display settings, and re-expose or use a shorter exposure frame if raw counts hit the ceiling.',
  },
  {
    q: 'Does adjusting Brightness/Contrast, Gamma, or LUT alter my measurements?',
    a: 'Never. Pixelogy enforces a compile-time Display != Quantification firewall: display sliders run purely in GPU shaders, while densitometry, Coloc2, H-scores, and TSV/SigCurve exports always read the immutable raw 16-bit/float32 buffer bound to its SHA-256 source hash.',
  },
  {
    q: 'My multi-panel composite or mixed JPEG/GIF folder shows blot-splice warnings',
    a: 'Abutting multi-panel microscopy/histology composites have sharp panel borders, and lossy 8-bit JPEG compression introduces 8×8 DCT block seams that resemble vertical membrane splices. Pass --no-splice when screening single multi-panel non-blot composites or lossy JPEG/GIF figures (pixelogy-hpc scan-manuscript ./figure2_composite.png --no-splice --json), and keep full blot-splice detection enabled on lossless 16-bit TIFF or PNG source blots.',
  },
  {
    q: "AI Studio doesn't detect my Claude, Codex, or Gemini CLI",
    a: 'First confirm you are not in Air-Gapped mode (which intentionally blocks cloud CLIs and permits localhost Ollama / LM Studio / vLLM only). Then link the local CLI from your checkout (npm install && npm run build && npm link -w @pixelogy/cli -w @pixelogy/mcp-server) and run pixelogy doctor --json to verify detected host paths.',
  },
  {
    q: 'Can collaborators keep using ImageJ / Fiji or QuPath on the same project?',
    a: 'Yes. Pixelogy imports and exports ImageJ .roi/.zip archives and QuPath .geojson annotations bidirectionally, supports a 1-click Fiji Classic Keymap (⌘/), and transpiles every recorded .pixelogy.recipe.json into standalone Python (scikit-image) or ImageJ macro (.ijm) scripts.',
  },
]
