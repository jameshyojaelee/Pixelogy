import type {
  ArenaZone,
  GundersenCountingFrame,
  StereologyObject,
} from '@pixelogy/data'
import { clamp, extraModes, modes, type AnyMode, type Dataset, type Samples } from './model'

export const RUO_NOTICE_TEXT =
  'Research Use Only: Not for Clinical Diagnosis (RUO).'

export interface AssaySpec {
  id: string
  label: string
  shortLabel: string
  mode: AnyMode
  quickGuide: string
  ruo?: boolean
  keywords?: string[]
}

export const STUDIO_ASSAYS: readonly AssaySpec[] = [
  // Mode 1: Blot & Gel
  {
    id: 'blot',
    label: 'Western / Gel',
    shortLabel: 'Western',
    mode: modes[0],
    quickGuide: 'Auto-detect curved lanes, drag top handle to nudge, Alt+Click to add bands.',
    keywords: ['western', 'blot', 'gel', 'densitometry', 'viterbi', 'tpn'],
  },
  {
    id: 'emsa',
    label: 'EMSA (Kd → SigCurve)',
    shortLabel: 'EMSA',
    mode: modes[0],
    quickGuide: 'Enter lane ligand concentrations (nM) to fit bound fraction & Hill Kd in WASM.',
    keywords: ['emsa', 'gel shift', 'kd', 'hill', 'binding', 'sigcurve'],
  },
  {
    id: 'dige',
    label: '2D-PAGE / DIGE',
    shortLabel: '2D-DIGE',
    mode: modes[0],
    quickGuide: 'LoG spot matching + Hungarian assignment across reference & test 2D gels.',
    keywords: ['2d-page', 'dige', 'spot', 'gel', 'proteomics'],
  },
  {
    id: 'cytokine',
    label: 'Cytokine Array',
    shortLabel: 'Cytokine',
    mode: modes[0],
    quickGuide: 'Auto-register tilted array grids, average duplicates & rank fold change vs ref spots.',
    keywords: ['cytokine', 'proteome', 'array', 'dot blot'],
  },
  {
    id: 'tlc',
    label: 'TLC Plate (Rf)',
    shortLabel: 'TLC',
    mode: modes[0],
    quickGuide: 'Quantify retention factor (Rf) and relative integrated spot area per lane.',
    keywords: ['tlc', 'rf', 'thin layer chromatography'],
  },

  // Mode 2: Fluorescence & 3D
  {
    id: 'coloc',
    label: 'Coloc & Z-Stack',
    shortLabel: 'Coloc',
    mode: modes[1],
    quickGuide: 'Costes PSF-block colocalization, 3D MIP volume view & LoG puncta counts.',
    keywords: ['colocalization', 'costes', 'pearson', 'manders', 'mip', 'z-stack'],
  },
  {
    id: 'deconv',
    label: 'RL Deconvolution',
    shortLabel: 'Deconv',
    mode: modes[1],
    quickGuide: 'Richardson–Lucy 2D/3D deconvolution with Gaussian or Gibson–Lanni PSF + TV.',
    keywords: ['deconvolution', 'richardson-lucy', 'psf', 'gibson-lanni', 'huygens'],
  },
  {
    id: 'objects3d',
    label: '3D Objects (MorphoLibJ)',
    shortLabel: '3D Obj',
    mode: modes[1],
    quickGuide: '3D watershed connected components: volume (µm³), surface area & sphericity.',
    keywords: ['3d objects', 'morpholibj', 'watershed', 'volume', 'sphericity', 'imaris'],
  },
  {
    id: 'frap',
    label: 'FRAP (Mf, t½)',
    shortLabel: 'FRAP',
    mode: modes[1],
    quickGuide: 'Phair double normalization + Levenberg–Marquardt single/bi-exp recovery fit.',
    keywords: ['frap', 'photobleaching', 'mobile fraction', 't1/2', 'recovery'],
  },
  {
    id: 'fish',
    label: 'RNAscope / FISH',
    shortLabel: 'FISH',
    mode: modes[1],
    ruo: true,
    quickGuide: 'Assign subpixel LoG puncta per cell: RNAscope 0–4 bins & HER2/CEP17 ratio.',
    keywords: ['rnascope', 'smfish', 'dna-fish', 'her2', 'cep17', 'break-apart'],
  },
  {
    id: 'flim',
    label: 'FLIM Phasor / Decay',
    shortLabel: 'FLIM',
    mode: modes[1],
    quickGuide: 'Universal semicircle phasor (g, s) unmixing & Poisson TCSPC lifetime fitting.',
    keywords: ['flim', 'phasor', 'lifetime', 'tcspc', 'tau'],
  },
  {
    id: 'smlm',
    label: 'SMLM DBSCAN & FRC',
    shortLabel: 'SMLM',
    mode: modes[1],
    quickGuide: 'Spatial-grid 2D/3D DBSCAN nano-clustering & Fourier Ring Correlation resolution.',
    keywords: ['smlm', 'storm', 'palm', 'dbscan', 'frc', 'super-resolution'],
  },

  // Mode 3: Spatial IF & AI
  {
    id: 'spatial',
    label: 'Gate Tree & Ripley',
    shortLabel: 'Spatial',
    mode: modes[2],
    quickGuide: 'Hierarchical multi-marker gate tree, Cross-NND & Ripley L(r)−r CSR envelope.',
    keywords: ['spatial', 'ripley', 'gate tree', 'multiplex', 'flowcyto'],
  },
  {
    id: 'classifier',
    label: 'Brush Pixel Classifier',
    shortLabel: 'Brush RF',
    mode: modes[2],
    quickGuide: 'Pick Class 1–4, paint brush strokes on the image, then click Train & Predict.',
    keywords: ['pixel classifier', 'random forest', 'brush', 'ilastik', 'weka', 'segmentation'],
  },
  {
    id: 'similar_tissue',
    label: 'Embeddings & Search',
    shortLabel: 'Similar',
    mode: modes[2],
    quickGuide: 'Click any tissue spot to find similar morphology, inspect PCA RGB maps, or cluster regions.',
    keywords: ['embeddings', 'similar tissue', 'morphology search', 'pca', 'clustering', 'mil'],
  },
  {
    id: 'phenotyper',
    label: 'Cell Phenotyper',
    shortLabel: 'Phenotype',
    mode: modes[2],
    quickGuide: 'Train CPU cell-type classifiers with spatial-gap buffer or leave-slide-out holdout validation.',
    keywords: ['phenotype', 'cell type', 'holdout', 'spatial gap', 'immune', 'tumor'],
  },
  {
    id: 'margin_bands',
    label: 'Margin Bands',
    shortLabel: 'Margins',
    mode: modes[2],
    quickGuide: 'Quantify signed interior/exterior distance band cell densities (cells/mm2) around a ROI border.',
    keywords: ['tumor margin', 'distance bands', 'infiltration', 'border', 'spatial'],
  },
  {
    id: 'serial_align',
    label: 'Serial Alignment',
    shortLabel: 'Align',
    mode: modes[2],
    quickGuide: 'Align serial H&E, IHC, or Multiplex IF slides with split-curtain wipe and ROI transfer.',
    keywords: ['registration', 'serial section', 'alignment', 'stain', 'warp', 'curtain'],
  },
  {
    id: 'onnx',
    label: 'Local ONNX Models',
    shortLabel: 'ONNX AI',
    mode: modes[2],
    quickGuide:
      'Opt-in BYO-ONNX templates (InstanSeg, Spotiflow, StarDist, CAREamics, PanSeg, nnU-Net, SAM 2, CellSeg3D, Trackastra) with SPDX & SHA-256 checks.',
    keywords: [
      'onnx',
      'instanseg',
      'spotiflow',
      'stardist',
      'careamics',
      'panseg',
      'plantseg',
      'nnunet',
      'nnu-net',
      'sam 2',
      'sam2',
      'micro-sam',
      'cellseg3d',
      'trackastra',
      'deep learning',
      'models',
    ],
  },

  // Mode 4: Histology & Pathology (RUO)
  {
    id: 'hdab',
    label: 'H-DAB & Deconv',
    shortLabel: 'H-DAB',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Ruifrok–Johnston stain separation, custom eyedropper & 4-tier OD H-score.',
    keywords: ['hdab', 'h&e', 'deconvolution', 'eyedropper', 'histology'],
  },
  {
    id: 'ihc',
    label: 'IHC Scoring',
    shortLabel: 'IHC',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Quantitative Ki-67 %, HER2 0–3+ membrane completeness, Allred & PD-L1 TPS/CPS.',
    keywords: ['ihc', 'ki-67', 'her2', 'allred', 'pd-l1', 'tps', 'cps', 'pathology'],
  },
  {
    id: 'stains',
    label: '5 Brightfield Stains',
    shortLabel: '5 Stains',
    mode: modes[3],
    ruo: true,
    quickGuide: "Masson's Trichrome, Picrosirius Red, Oil Red O, Alizarin Red & SA-β-gal presets.",
    keywords: ['trichrome', 'picrosirius', 'oil red o', 'alizarin', 'sa-beta-gal', 'fibrosis'],
  },
  {
    id: 'stereology',
    label: 'Stereology Grid',
    shortLabel: 'Stereology',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Unbiased Cavalieri SURS point grid & Optical Fractionator frames + Gundersen CE.',
    keywords: ['stereology', 'cavalieri', 'fractionator', 'gundersen', 'grid'],
  },
  {
    id: 'patho_similar',
    label: 'Embeddings & Search',
    shortLabel: 'Similar',
    mode: modes[3],
    ruo: true,
    quickGuide: '1-click morphology similarity heatmap, 3-channel PCA RGB tissue map, and k-means clustering.',
    keywords: ['embeddings', 'similar tissue', 'morphology search', 'pca', 'histology'],
  },
  {
    id: 'patho_margins',
    label: 'Tumor Margin Bands',
    shortLabel: 'Margins',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Signed concentric distance bands (cells/mm2) inside and outside a tumor ROI margin.',
    keywords: ['tumor margin', 'distance bands', 'infiltration', 'border', 'pathology'],
  },
  {
    id: 'patho_phenotype',
    label: 'Cell Phenotyper',
    shortLabel: 'Phenotype',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Train CPU cell-type classifiers with spatial-gap buffer or leave-slide-out holdout validation.',
    keywords: ['cell phenotype', 'holdout', 'spatial gap', 'histology', 'pathology'],
  },
  {
    id: 'patho_align',
    label: 'Serial Alignment',
    shortLabel: 'Align',
    mode: modes[3],
    ruo: true,
    quickGuide: 'Pure-Rust serial H&E / IHC / Multiplex IF registration with split-curtain QA and GeoJSON ROI transfer.',
    keywords: ['registration', 'serial section', 'alignment', 'stain', 'curtain'],
  },

  // Mode 5: Microbiology & Plates
  {
    id: 'colony',
    label: 'Colony & Wound',
    shortLabel: 'Colony',
    mode: modes[4],
    quickGuide: 'Multi-well clonogenic survival, spheroid morphometry & scratch-wound kinetics.',
    keywords: ['colony', 'wound', 'scratch', 'spheroid', 'plating efficiency'],
  },
  {
    id: 'kirby',
    label: 'Kirby–Bauer Disk',
    shortLabel: 'Kirby',
    mode: modes[4],
    ruo: true,
    quickGuide: 'Measure antibiotic inhibition halo diameter (mm) & S/I/R susceptibility category.',
    keywords: ['kirby-bauer', 'disk diffusion', 'antibiotic', 'halo', 'zone'],
  },
  {
    id: 'plaque',
    label: 'Viral Plaque / FFU',
    shortLabel: 'Plaque',
    mode: modes[4],
    quickGuide: 'Count viral plaques or foci with dilution & inoculum volume → PFU/mL or FFU/mL.',
    keywords: ['viral', 'plaque', 'pfu', 'ffu', 'titer'],
  },
  {
    id: 'bluewhite',
    label: 'Blue–White & GFP',
    shortLabel: 'X-Gal/GFP',
    mode: modes[4],
    quickGuide: 'Classify X-Gal blue vs white or dual-channel GFP+ vs GFP− colonies automatically.',
    keywords: ['blue-white', 'x-gal', 'gfp', 'colony screening'],
  },
  {
    id: 'elispot',
    label: 'ELISPOT / FluoroSpot',
    shortLabel: 'ELISPOT',
    mode: modes[4],
    quickGuide: 'Quantify spot-forming units (SFU/10⁶ cells) & multi-color cytokine co-expression.',
    keywords: ['elispot', 'fluorospot', 'sfu', '96-well', 'cytokine'],
  },
  {
    id: 'hemocytometer',
    label: 'Hemocytometer',
    shortLabel: 'Hemocyto',
    mode: modes[4],
    quickGuide: 'Neubauer grid auto-detect & Trypan Blue live/dead viability → cells/mL.',
    keywords: ['hemocytometer', 'trypan blue', 'neubauer', 'viability', 'cell count'],
  },
  {
    id: 'transwell',
    label: 'Transwell Invasion',
    shortLabel: 'Transwell',
    mode: modes[4],
    quickGuide: 'Count migrating/invading cells while rejecting membrane pores by size & circularity.',
    keywords: ['transwell', 'invasion', 'migration', 'pore rejection', 'boyden'],
  },
  {
    id: 'organoid',
    label: 'Organoid Core–Shell',
    shortLabel: 'Organoid',
    mode: modes[4],
    quickGuide: 'Radial Calcein-AM vs PI viability profile & necrotic core diameter quantification.',
    keywords: ['organoid', 'core-shell', 'calcein', 'propidium iodide', 'necrotic'],
  },

  // Mode 6: Live, Kinetics & Behavior
  {
    id: 'kinetics',
    label: 'ΔF/F0 & FRET',
    shortLabel: 'ΔF/F0',
    mode: extraModes[0],
    quickGuide: 'Multi-ROI baseline-normalized ΔF/F0 spike kinetics & Ch1/Ch2 ratiometric FRET.',
    keywords: ['kinetics', 'calcium', 'fret', 'df/f0', 'traces'],
  },
  {
    id: 'tracking',
    label: 'Cell Tracking (LAP)',
    shortLabel: 'Cell Tracking',
    mode: extraModes[0],
    quickGuide: 'Linear Assignment Problem cell tracking with MSD curve & chemotaxis rose plot.',
    keywords: ['tracking', 'lap', 'msd', 'chemotaxis', 'rose plot'],
  },
  {
    id: 'miniscope',
    label: 'Miniscope CNMF-lite',
    shortLabel: 'CNMF',
    mode: extraModes[0],
    quickGuide: 'Extract sparse neural spatial footprints & demixed ΔF/F0 calcium traces in WASM.',
    keywords: ['miniscope', 'cnmf', 'neuron', 'calcium', 'footprint'],
  },
  {
    id: 'beat',
    label: 'Beat & Contraction',
    shortLabel: 'Beat BPM',
    mode: extraModes[0],
    quickGuide: 'Cardiomyocyte / cilia beat rate (BPM), arrhythmia CV% & contraction velocity.',
    keywords: ['beat', 'cardiomyocyte', 'cilia', 'bpm', 'contraction', 'arrhythmia'],
  },
  {
    id: 'arena',
    label: 'Arena Behavior',
    shortLabel: 'Arena',
    mode: extraModes[0],
    quickGuide: 'Overhead animal tracking with live zone polygons, dwell %, freezing & heatmap.',
    keywords: ['arena', 'behavior', 'open field', 'maze', 'freezing', 'heatmap', 'ethovision'],
  },
  {
    id: 'casa',
    label: 'CASA Motility',
    shortLabel: 'CASA',
    mode: extraModes[0],
    quickGuide: 'WHO curvilinear/straight-line velocity (VCL/VSL/VAP), LIN, STR & % progressive.',
    keywords: ['casa', 'motility', 'vcl', 'vsl', 'vap', 'sperm'],
  },

  // Mode 7: Morphology, EM & Bioeng
  {
    id: 'skeleton',
    label: 'Skeleton & Sholl',
    shortLabel: 'Skeleton',
    mode: extraModes[1],
    quickGuide: 'Zhang–Suen thinning, branch/endpoint counts & concentric Sholl intersection curve.',
    keywords: ['skeleton', 'sholl', 'neurite', 'branches'],
  },
  {
    id: 'cell-cycle',
    label: 'Cell Cycle',
    shortLabel: 'Cell Cycle',
    mode: extraModes[1],
    quickGuide: '64-bin integrated DNA histogram (Sub-G1/G1/S/G2-M/Polyploid) & micronuclei.',
    keywords: ['cell cycle', 'dna', 'g1', 'g2/m', 'micronucleus', 'fcs'],
  },
  {
    id: 'hcs',
    label: 'HCS Plate QC',
    shortLabel: 'HCS Plate',
    mode: extraModes[1],
    quickGuide: '96-well heatmap, Z′-factor, SSMD & signal-to-background assay QC.',
    keywords: ['hcs', '96-well', 'z-prime', 'ssmd', 'plate'],
  },
  {
    id: 'vesselness',
    label: 'Frangi Vesselness',
    shortLabel: 'Vesselness',
    mode: extraModes[1],
    quickGuide: 'Multi-scale Hessian tubeness enhancement for vasculature, axons & filaments.',
    keywords: ['frangi', 'vesselness', 'tubeness', 'hessian', 'vascular'],
  },
  {
    id: 'spines',
    label: 'Dendritic Spines',
    shortLabel: 'Spines',
    mode: extraModes[1],
    quickGuide: 'Classify mushroom, stubby, thin & filopodia spines and density per 10 µm.',
    keywords: ['dendritic', 'spine', 'mushroom', 'stubby', 'filopodia', 'neuro'],
  },
  {
    id: 'comet',
    label: 'Comet Assay',
    shortLabel: 'Comet',
    mode: extraModes[1],
    quickGuide: 'Single-cell DNA damage: % Tail DNA, Tail Length (µm) & Olive Tail Moment.',
    keywords: ['comet', 'dna damage', 'olive tail moment', 'tail dna'],
  },
  {
    id: 'em',
    label: 'TEM / SEM Suite',
    shortLabel: 'TEM/SEM',
    mode: extraModes[1],
    quickGuide: 'Mitochondria/ER contacts, Myelin g-ratio, Vesicles/NP sizing & FFT d-spacing.',
    keywords: ['tem', 'sem', 'electron microscopy', 'mitochondria', 'myelin', 'g-ratio', 'fft', 'd-spacing'],
  },
  {
    id: 'plant',
    label: 'Plant Root / Leaf',
    shortLabel: 'Plant',
    mode: extraModes[1],
    quickGuide: 'Root skeleton length/diameter classes & HSV leaf healthy vs diseased area %.',
    keywords: ['plant', 'root', 'leaf', 'chlorosis', 'winrhizo'],
  },
  {
    id: 'microfluidics',
    label: 'Droplets & Angle',
    shortLabel: 'Microfluid',
    mode: extraModes[1],
    quickGuide: 'Microfluidic droplet CV%/encapsulation & sessile-drop contact angle (°).',
    keywords: ['microfluidics', 'droplet', 'encapsulation', 'contact angle', 'sessile'],
  },

  // Mode 8: Preclinical 3D & Integrity
  {
    id: 'manuscript',
    label: 'Manuscript Scanner',
    shortLabel: 'Integrity',
    mode: extraModes[2],
    quickGuide: '100% local cross-panel duplication (rot/flip/crop) & blot-splice seam audit.',
    keywords: ['manuscript', 'integrity', 'proofig', 'imagetwin', 'duplication', 'splice', 'clone'],
  },
  {
    id: 'ivis',
    label: 'IVIS Photon Flux',
    shortLabel: 'IVIS',
    mode: extraModes[2],
    ruo: true,
    quickGuide: 'Bioluminescence/fluorescence radiance calibration → ROI total flux (p/s) & SBR.',
    keywords: ['ivis', 'bioluminescence', 'photon flux', 'radiance', 'preclinical'],
  },
  {
    id: 'microct',
    label: 'Micro-CT & Tumor',
    shortLabel: 'Micro-CT',
    mode: extraModes[2],
    ruo: true,
    quickGuide: '3D trabecular bone morphometry (BV/TV, Tb.Th, BMD) & RECIST 3D tumor volume.',
    keywords: ['micro-ct', 'bone', 'bv/tv', 'tb.th', 'bmd', 'tumor', 'recist', 'dicom', 'nifti'],
  },
] as const

export function assaysForMode(mode: AnyMode): AssaySpec[] {
  return STUDIO_ASSAYS.filter((a) => a.mode === mode)
}

export function defaultAssayForMode(mode: AnyMode): string {
  return assaysForMode(mode)[0]?.id ?? 'blot'
}

export function resolveAssayForMode(mode: AnyMode, subMode?: string): AssaySpec {
  const list = assaysForMode(mode)
  return list.find((a) => a.id === subMode) ?? list[0]!
}

// ---------------------------------------------------------------------------
// Active Plane / Stack Extractors & Honest Deterministic Test Samples
// ---------------------------------------------------------------------------

/** Extract active 2D plane as Float32Array (immutable copy). */
export function activePlaneF32(d: Dataset, z: number, ch: number): Float32Array {
  const slice = d.planes[clamp(z, 0, d.planes.length - 1)] ?? d.planes[0]!
  const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
  if (plane instanceof Float32Array) return new Float32Array(plane)
  const out = new Float32Array(plane.length)
  for (let i = 0; i < plane.length; i++) out[i] = plane[i]!
  return out
}

/** Extract active 2D plane as Float64Array (immutable copy). */
export function activePlaneF64(d: Dataset, z: number, ch: number): Float64Array {
  const slice = d.planes[clamp(z, 0, d.planes.length - 1)] ?? d.planes[0]!
  const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
  const out = new Float64Array(plane.length)
  for (let i = 0; i < plane.length; i++) out[i] = plane[i]!
  return out
}

/** Extract active RGB planes normalized to 0..255 Float32Arrays (if single-channel, replicates to RGB). */
export function activeRgb255(
  d: Dataset,
  z: number,
): { r: Float32Array; g: Float32Array; b: Float32Array; isNativeRgb: boolean } {
  const slice = d.planes[clamp(z, 0, d.planes.length - 1)] ?? d.planes[0]!
  const n = d.width * d.height
  const scale = Number.isFinite(d.ceiling) && d.ceiling > 0 ? 255 / d.ceiling : 1
  const to255 = (src: Samples) => {
    const out = new Float32Array(n)
    for (let i = 0; i < n; i++) out[i] = clamp(src[i]! * scale, 0, 255)
    return out
  }
  if (slice.length >= 3) {
    return { r: to255(slice[0]!), g: to255(slice[1]!), b: to255(slice[2]!), isNativeRgb: true }
  }
  const gray = to255(slice[0]!)
  return { r: gray, g: new Float32Array(gray), b: new Float32Array(gray), isNativeRgb: false }
}

/** Flatten a 3D Z-stack for a single channel into Float64Array [z * h * w + y * w + x]. */
export function activeZStackF64(
  d: Dataset,
  ch: number,
  maxDim = 128,
): { volume: Float64Array; width: number; height: number; depth: number; downsampled: boolean } {
  const depth = d.planes.length
  const scale = Math.min(1, maxDim / Math.max(d.width, d.height))
  const width = Math.max(8, Math.round(d.width * scale))
  const height = Math.max(8, Math.round(d.height * scale))
  const downsampled = width !== d.width || height !== d.height
  const volume = new Float64Array(depth * width * height)
  for (let z = 0; z < depth; z++) {
    const slice = d.planes[z]!
    const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
    const base = z * width * height
    for (let y = 0; y < height; y++) {
      const sy = Math.min(d.height - 1, Math.floor((y * d.height) / height))
      for (let x = 0; x < width; x++) {
        const sx = Math.min(d.width - 1, Math.floor((x * d.width) / width))
        volume[base + y * width + x] = plane[sy * d.width + sx]!
      }
    }
  }
  return { volume, width, height, depth, downsampled }
}

/** Flatten time-lapse frames for active Z & channel into Float32Array [t * h * w + y * w + x]. */
export function activeTimeStackF32(
  d: Dataset,
  z: number,
  ch: number,
  maxDim = 128,
  maxFrames = 64,
): {
  frames: Float32Array
  frameCount: number
  width: number
  height: number
  isDemo: boolean
  demoReason?: 'z_slices' | 'single_frame'
} {
  const tps = d.timepoints
  if (tps && tps.length >= 4) {
    const frameCount = Math.min(tps.length, maxFrames)
    const scale = Math.min(1, maxDim / Math.max(d.width, d.height))
    const width = Math.max(8, Math.round(d.width * scale))
    const height = Math.max(8, Math.round(d.height * scale))
    const frames = new Float32Array(frameCount * width * height)
    for (let t = 0; t < frameCount; t++) {
      const stack = tps[t]!
      const slice = stack[clamp(z, 0, stack.length - 1)] ?? stack[0]!
      const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
      const base = t * width * height
      for (let y = 0; y < height; y++) {
        const sy = Math.min(d.height - 1, Math.floor((y * d.height) / height))
        for (let x = 0; x < width; x++) {
          const sx = Math.min(d.width - 1, Math.floor((x * d.width) / width))
          frames[base + y * width + x] = plane[sy * d.width + sx]!
        }
      }
    }
    return { frames, frameCount, width, height, isDemo: false }
  }
  // Fallback: single-timepoint 3D Z-stack -> repurpose Z slices as time frames (explicitly marked demo)
  if (d.planes.length >= 4) {
    const frameCount = Math.min(d.planes.length, maxFrames)
    const scale = Math.min(1, maxDim / Math.max(d.width, d.height))
    const width = Math.max(8, Math.round(d.width * scale))
    const height = Math.max(8, Math.round(d.height * scale))
    const frames = new Float32Array(frameCount * width * height)
    for (let t = 0; t < frameCount; t++) {
      const plane = d.planes[t]![clamp(ch, 0, d.planes[t]!.length - 1)] ?? d.planes[t]![0]!
      const base = t * width * height
      for (let y = 0; y < height; y++) {
        const sy = Math.min(d.height - 1, Math.floor((y * d.height) / height))
        for (let x = 0; x < width; x++) {
          const sx = Math.min(d.width - 1, Math.floor((x * d.width) / width))
          frames[base + y * width + x] = plane[sy * d.width + sx]!
        }
      }
    }
    return { frames, frameCount, width, height, isDemo: true, demoReason: 'z_slices' }
  }
  return {
    frames: activePlaneF32(d, z, ch),
    frameCount: 1,
    width: d.width,
    height: d.height,
    isDemo: true,
    demoReason: 'single_frame',
  }
}

/** Deterministic PRNG (Mulberry32) for repeatable numeric demo inputs when specialized data isn't loaded. */
export function seededRng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Build deterministic FRAP photobleaching trace (Phair double-norm compatible). */
export function buildDemoFrapTraces(): {
  timeS: number[]
  bleach: number[]
  reference: number[]
  background: number[]
} {
  const rng = seededRng(202601)
  const timeS: number[] = []
  const bleach: number[] = []
  const reference: number[] = []
  const background: number[] = []
  const mf = 0.78
  const k = Math.LN2 / 6.5 // t_half = 6.5 s
  for (let i = 0; i < 40; i++) {
    const t = i * 1.0
    timeS.push(t)
    const bg = 45 + (rng() - 0.5) * 2
    const refDecay = 950 * Math.exp(-0.0025 * t)
    const refVal = bg + refDecay + (rng() - 0.5) * 4
    let sig: number
    if (i < 5) {
      sig = 1000 * Math.exp(-0.0025 * t)
    } else {
      const dt = t - 5
      const frac = 0.15 + (1 - 0.15) * mf * (1 - Math.exp(-k * dt))
      sig = 1000 * Math.exp(-0.0025 * t) * frac
    }
    bleach.push(bg + sig + (rng() - 0.5) * 6)
    reference.push(refVal)
    background.push(bg)
  }
  return { timeS, bleach, reference, background }
}

/** Build deterministic TCSPC FLIM decay stack (16x16x64 bins, 2-component 1.2 ns + 3.8 ns). */
export function buildDemoFlimData(): {
  width: number
  height: number
  timeBins: number
  decayStack: Float64Array
  timeNs: Float64Array
  counts: Float64Array
} {
  const width = 16
  const height = 16
  const timeBins = 64
  const dtNs = 0.2
  const decayStack = new Float64Array(timeBins * width * height)
  const timeNs = new Float64Array(timeBins)
  const counts = new Float64Array(timeBins)
  const rng = seededRng(202602)
  for (let b = 0; b < timeBins; b++) {
    const t = b * dtNs
    timeNs[b] = t
    let sum = 0
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const f1 = x < width / 2 ? 0.75 : 0.35
        const val =
          800 * (f1 * Math.exp(-t / 1.2) + (1 - f1) * Math.exp(-t / 3.8)) +
          4 +
          (rng() - 0.5) * 6
        const clamped = Math.max(0, val)
        decayStack[b * width * height + y * width + x] = clamped
        sum += clamped
      }
    }
    counts[b] = sum
  }
  return { width, height, timeBins, decayStack, timeNs, counts }
}

/** Build deterministic SMLM nanocluster localizations (nm) for DBSCAN & FRC. */
export function buildDemoSmlmCoords(): { xNm: Float64Array; yNm: Float64Array } {
  const rng = seededRng(202603)
  const centers: [number, number][] = [
    [420, 380],
    [760, 410],
    [540, 740],
    [980, 680],
    [1220, 450],
    [880, 1020],
  ]
  const xs: number[] = []
  const ys: number[] = []
  for (const [cx, cy] of centers) {
    for (let i = 0; i < 45; i++) {
      const a = rng() * Math.PI * 2
      const r = Math.sqrt(-2 * Math.log(Math.max(1e-6, rng()))) * 22
      xs.push(cx + Math.cos(a) * r)
      ys.push(cy + Math.sin(a) * r)
    }
  }
  // Background unclustered localizations
  for (let i = 0; i < 40; i++) {
    xs.push(150 + rng() * 1300)
    ys.push(150 + rng() * 1100)
  }
  return { xNm: Float64Array.from(xs), yNm: Float64Array.from(ys) }
}

/** Build default arena zones scaled to image dimensions. */
export function defaultArenaZones(width: number, height: number): ArenaZone[] {
  const x0 = Math.round(width * 0.25)
  const x1 = Math.round(width * 0.75)
  const y0 = Math.round(height * 0.25)
  const y1 = Math.round(height * 0.75)
  return [
    {
      name: 'Center Zone',
      polygon_px: [
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
      ],
    },
    {
      name: 'North Quadrant',
      polygon_px: [
        [0, 0],
        [width - 1, 0],
        [width - 1, Math.round(height * 0.3)],
        [0, Math.round(height * 0.3)],
      ],
    },
  ]
}

/** Build deterministic overhead arena video stack (24 frames of moving dark mouse silhouette). */
export function buildDemoArenaStack(
  width = 64,
  height = 64,
  frameCount = 24,
): { frames: Float32Array; width: number; height: number; frameCount: number } {
  const frames = new Float32Array(frameCount * width * height)
  for (let t = 0; t < frameCount; t++) {
    const base = t * width * height
    // Circular patrol with brief freeze in frames 14..18
    const effT = t >= 14 && t <= 18 ? 14 : t
    const theta = (effT / frameCount) * Math.PI * 2
    const cx = width * 0.5 + Math.cos(theta) * width * 0.28
    const cy = height * 0.5 + Math.sin(theta * 1.5) * height * 0.24
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const d2 = (x - cx) ** 2 + (y - cy) ** 2
        frames[base + y * width + x] = d2 < 22 ? 28 : 215
      }
    }
  }
  return { frames, width, height, frameCount }
}

/** Build deterministic Gundersen stereology counting frames over an image. */
export function buildStereologyFrames(
  width: number,
  height: number,
  cols = 3,
  rows = 3,
  frameFraction = 0.45,
): GundersenCountingFrame[] {
  const frames: GundersenCountingFrame[] = []
  const stepX = width / cols
  const stepY = height / rows
  const fw = Math.max(12, Math.round(stepX * frameFraction))
  const fh = Math.max(12, Math.round(stepY * frameFraction))
  let idx = 1
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = (c + 0.5) * stepX
      const cy = (r + 0.5) * stepY
      frames.push({
        frame_id: `F${idx++}`,
        x0: Math.round(cx - fw / 2),
        y0: Math.round(cy - fh / 2),
        x1: Math.round(cx + fw / 2),
        y1: Math.round(cy + fh / 2),
      })
    }
  }
  return frames
}

/** Build deterministic stereology test objects if no nuclei table exists. */
export function buildDemoStereologyObjects(width: number, height: number): StereologyObject[] {
  const rng = seededRng(202604)
  const objects: StereologyObject[] = []
  for (let i = 0; i < 42; i++) {
    objects.push({
      x: 8 + rng() * Math.max(16, width - 16),
      y: 8 + rng() * Math.max(16, height - 16),
      radius: 3.5,
    })
  }
  return objects
}

/** Build deterministic 3D trabecular bone / tumor phantom (32x32x24) in HU for Micro-CT/Tumor RUO demo. */
export function buildDemoMicroCtVolume(): {
  volumeHu: Float64Array
  tumorMask: Uint8Array
  width: number
  height: number
  depth: number
} {
  const width = 32
  const height = 32
  const depth = 24
  const volumeHu = new Float64Array(width * height * depth)
  const tumorMask = new Uint8Array(width * height * depth)
  for (let z = 0; z < depth; z++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = z * width * height + y * width + x
        // Trabecular lattice + spherical lesion
        const dx = x - 16
        const dy = y - 16
        const dz = z - 12
        const r = Math.sqrt(dx * dx + dy * dy + dz * dz)
        const trab =
          Math.sin(x * 0.7) * Math.cos(y * 0.7) + Math.sin(z * 0.8) > 0.35 && r < 13
        volumeHu[idx] = trab ? 920 : -80
        if (r <= 8.5) {
          tumorMask[idx] = 1
          volumeHu[idx] = r <= 3.5 ? 25 : 420 // necrotic core vs viable rim
        }
      }
    }
  }
  return { volumeHu, tumorMask, width, height, depth }
}

/** Build deterministic synthetic dendrite + spines binary mask (96x64) for spine typing demo. */
export function buildDemoDendriteMask(): {
  mask: Uint8Array
  width: number
  height: number
} {
  const width = 96
  const height = 64
  const mask = new Uint8Array(width * height)
  // Horizontal shaft at y = 30..34
  for (let y = 30; y <= 34; y++) {
    for (let x = 6; x < 90; x++) mask[y * width + x] = 1
  }
  // Mushroom spine at x=22 (narrow neck + round head)
  for (let y = 18; y <= 30; y++) mask[y * width + 22] = 1
  for (let y = 12; y <= 18; y++) {
    for (let x = 19; x <= 25; x++) {
      if ((x - 22) ** 2 + (y - 15) ** 2 <= 9) mask[y * width + x] = 1
    }
  }
  // Stubby spine at x=44 (wide short bump)
  for (let y = 24; y <= 30; y++) {
    for (let x = 41; x <= 47; x++) mask[y * width + x] = 1
  }
  // Thin spine at x=64
  for (let y = 16; y <= 30; y++) mask[y * width + 64] = 1
  for (let y = 14; y <= 17; y++) {
    for (let x = 63; x <= 65; x++) mask[y * width + x] = 1
  }
  // Filopodia at x=80 (long thin protrusion)
  for (let y = 35; y <= 55; y++) mask[y * width + 80] = 1
  return { mask, width, height }
}
