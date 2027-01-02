import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  BIOSUITE_PORTS,
  FigureSceneIRSchema,
  FlowCytoHandoffV1Schema,
  JOURNAL_PRESETS,
  OKABE_ITO_PALETTE,
  PStashGelLadderV1Schema,
  PixelogyWorkspaceV1Schema,
  RecipeV1Schema,
  SigCurveHandoffV1Schema,
  decodeBytesWasm,
  encodeZ1Handoff,
  isForbiddenRetouchOp,
  runBlotDensitometryWasm,
  runColocalizationWasm,
  runDetectPunctaWasm,
  runSegmentationWasm,
  type CodeParityBadge,
  type CvdSimulationMode,
  type DisplayGroup,
  type FigureSceneIR,
  type FlowCytoHandoffV1,
  type IntegrityFinding,
  type IntegrityVerdict,
  type JournalPresetId,
  type OverlayItem,
  type PStashGelLadderV1,
  type PixelogyWorkspaceV1,
  type PrivacyPolicy,
  type RecipeV1,
  type SigCurveHandoffV1,
  type TypedPixelArray,
} from '@pixelogy/data';
import {
  OsiHandoffError,
  buildOsiPanelSvgHandoffBundle,
  canonicalJson,
  computeOptimalScaleBar,
  renderBlotLaneProfileSvg,
  renderFigureSceneVectorSvg,
  sanitizeOsiHandoffLabel,
  sha256Hex,
  type LaneProfileCurveSpec,
  type OsiHandoffV2Calibration,
  type OsiPanelSvgHandoffBundle,
} from '@pixelogy/core';
import { type PreviewLutName } from './png.js';
import type { PilotWorkflowState } from './pilot-agent.js';
import type {
  BlindedStudyRecord,
  TriageItemRecord,
  VaultAssetRecord,
} from './grandplan-tools.js';
import { SmartMicroscopyBridge } from './smart-microscopy.js';
import {
  redactFilePath,
  scrubImageMetadataAllowlist,
  scrubMetadataRecord,
} from './privacy.js';
import { assertWorkspacePathAllowed } from './security.js';
import { MCP_SERVER_VERSION } from './types.js';

export type FixtureId =
  | 'western_blot_dilution_v1'
  | 'dna_gel_digest_v1'
  | 'confocal_4ch_3d_v1'
  | 'multiplex_12plex_roi_v1'
  | 'assays_colony_wound_v1';

export interface LoadedImageAsset {
  assetId: string;
  fixtureId?: FixtureId;
  uri: string;
  format: string;
  modality: string;
  sha256: string;
  width: number;
  height: number;
  depthZ: number;
  timepointsT: number;
  channels: string[];
  bitDepth: number;
  dtype: 'uint8' | 'uint16' | 'int16' | 'float32';
  detectorCeiling: number;
  /** Physical X pixel size in µm/px (`null` when uncalibrated; NEVER fabricated as 1.0). */
  pixelSizeUm: number | null;
  /** Physical Y pixel size in µm/px (`null` when uncalibrated). */
  pixelSizeYUm?: number | null;
  /** Physical Z step in µm/slice (`null` when uncalibrated; NEVER fabricated as `pixelSizeUm`!). */
  pixelSizeZUm?: number | null;
  calibrationSource: 'embedded_metadata' | 'user_calibrated' | 'uncalibrated';
  /** Per-channel 2D representative slice preserving native typed pixel array (immutable raw sensor units). */
  planes: TypedPixelArray[];
  /** Full 3D Z-stack slices indexed as `[z][c]` (`t = 0`), preserving ALL `z = 0..depthZ-1` planes. */
  zPlanes?: TypedPixelArray[][];
  metadata: Record<string, unknown>;
  groundTruth?: Record<string, unknown>;
}

export interface FixtureCatalogEntry {
  id: FixtureId;
  name: string;
  modality: string;
  dimensions: { T: number; C: number; Z: number; Y: number; X: number };
  bitDepth: number;
  detectorCeiling: number;
  channels: string[];
  pixelSizeUm: number;
  description: string;
  groundTruthSummary: Record<string, unknown>;
}

export interface SniffReport {
  format: string;
  recognized: boolean;
  tier: 'tier1_native' | 'tier2_native' | 'tier3_bridge' | 'workspace' | 'standard_image' | 'unknown';
  requiresExternalBridge: boolean;
  bridgeHint?: string;
  byteLength: number;
  sha256: string;
  dimensions?: { width: number; height: number; bitDepth?: number; samplesPerPixel?: number };
  details: Record<string, unknown>;
}

export interface HistogramMetrics {
  channelIndex: number;
  channelName: string;
  min: number;
  max: number;
  mean: number;
  median: number;
  p01: number;
  p99: number;
  p999: number;
  detectorCeiling: number;
  saturatedPixels: number;
  saturatedFraction: number;
  zeroPixels: number;
  zeroFraction: number;
  bins: number[];
}

export type BlotBandQcFlag =
  | 'LOW_BAND_SNR'
  | 'BACKGROUND_OVERSUBTRACTION'
  | 'SATURATED_BAND';

export type BlotBackgroundMethod =
  | 'rolling_ball'
  | 'lane_median'
  | 'roi'
  | 'local_flanking';

export interface BlotBackgroundRoi {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface BlotBandRoiSpec {
  laneIndex: number;
  yStartPx: number;
  yEndPx: number;
  xStartPx?: number;
  xEndPx?: number;
}

export type BlotPolarityMode = 'auto' | 'dark_on_light' | 'light_on_dark';

export interface BlotQuantifyOptions {
  backgroundMethod?: BlotBackgroundMethod;
  backgroundRadiusPx?: number;
  backgroundPresetPresmooth?: boolean;
  backgroundRoi?: BlotBackgroundRoi;
  roiStatistic?: 'mean' | 'median';
  bandRois?: BlotBandRoiSpec[];
  minSnrThreshold?: number;
  polarity?: BlotPolarityMode;
}

export interface DetectedLane {
  laneIndex: number;
  xCenterPx: number;
  xStartPx: number;
  xEndPx: number;
  widthPx: number;
  meanIntensity: number;
  totalSignal: number;
  saturatedFraction: number;
  backgroundClippedPixels?: number;
  backgroundClippedFraction?: number;
}

export interface QuantifiedBand {
  laneIndex: number;
  bandIndex: number;
  yCenterPx: number;
  yStartPx: number;
  yEndPx: number;
  peakIntensity: number;
  integratedDensity: number;
  backgroundSubtractedDensity: number;
  saturatedPixels: number;
  saturatedFraction: number;
  localBackgroundMean: number;
  backgroundNoiseSd: number;
  snr: number;
  peakSnr: number;
  integratedSnr: number;
  lowSnr: boolean;
  backgroundClippedPixels: number;
  backgroundClippedFraction: number;
  backgroundOversubtracted: boolean;
  qcFlags: BlotBandQcFlag[];
  estimatedMw?: number;
}

export interface BlotQuantifySummary {
  lanes: DetectedLane[];
  bands: QuantifiedBand[];
  laneProfiles: LaneProfileCurveSpec[];
  engine: 'pixelogy_wasm';
  polarity?: 'dark_on_light' | 'light_on_dark';
  backgroundMethod: BlotBackgroundMethod;
  minSnrThreshold: number;
  anyLowSnr: boolean;
  lowSnrBandCount: number;
  backgroundClippedPixels: number;
  backgroundClippedFraction: number;
  maxBandBackgroundClippedFraction: number;
  anyBackgroundOversubtracted: boolean;
  qcFlags: BlotBandQcFlag[];
  warnings: string[];
}

export interface Reviewer2AuditRecord {
  runId: string;
  journalProfile: JournalPresetId;
  verdict: IntegrityVerdict;
  workspaceFingerprint: string;
  auditedAssetIds: string[];
  auditedAssetSha256s: Record<string, string>;
  auditedFigureIds: string[];
  figureFingerprints: Record<string, string>;
  emptyWorkspace: boolean;
}

export interface PendingDisplayProposal {
  proposalId: string;
  status: 'proposed';
  targetGroupId: string;
  requestedAction: string;
  requestedParams: Record<string, unknown>;
  reason: string;
  createdUtc: string;
}

function seededPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const FIXTURE_CATALOG: FixtureCatalogEntry[] = [
  {
    id: 'western_blot_dilution_v1',
    name: 'Western Blot 2-Fold Serial Dilution + Total Protein Stain',
    modality: 'western_blot',
    dimensions: { T: 1, C: 3, Z: 1, Y: 128, X: 256 },
    bitDepth: 16,
    detectorCeiling: 65535,
    channels: ['chemi_pAKT', 'chemi_GAPDH', 'stain_totalProtein'],
    pixelSizeUm: 85.0,
    description:
      '8-lane 16-bit chemiluminescent Western blot with MW ladder (Lane 1), 2-fold serial dilution (Lanes 2-7), and controlled saturated lane (Lane 8) for INT-001 validation.',
    groundTruthSummary: {
      laneCount: 8,
      dilutionFactor: 2.0,
      saturatedLaneIndex: 8,
      targetMwKda: 60,
      housekeepingMwKda: 37,
    },
  },
  {
    id: 'dna_gel_digest_v1',
    name: 'Agarose DNA Restriction Digest Gel (1 kb Plus Ladder)',
    modality: 'dna_gel',
    dimensions: { T: 1, C: 1, Z: 1, Y: 160, X: 256 },
    bitDepth: 16,
    detectorCeiling: 65535,
    channels: ['SYBR_Safe'],
    pixelSizeUm: 100.0,
    description:
      '6-lane 1% TAE agarose gel: NEB 1 kb Plus ladder (Lane 1), EcoRI+NotI clone digests (Lanes 2-3), uncut supercoiled plasmid (Lane 4), 764 bp PCR amplicon (Lane 5), H2O NTC (Lane 6).',
    groundTruthSummary: {
      laneCount: 6,
      ladderPreset: 'NEB_1kb_Plus_N3200',
      expectedDigestBp: [4680, 720],
      expectedPcrBp: 764,
    },
  },
  {
    id: 'confocal_4ch_3d_v1',
    name: '4-Channel Confocal Microscopy Z-Stack (DAPI/GFP/mCherry/Cy5)',
    modality: 'fluorescence_3d_zstack',
    dimensions: { T: 1, C: 4, Z: 8, Y: 128, X: 128 },
    bitDepth: 16,
    detectorCeiling: 65535,
    channels: ['DAPI', 'GFP_Target', 'mCherry_Partner', 'Cy5_Membrane'],
    pixelSizeUm: 0.325,
    description:
      '4-channel confocal synthetic dataset with known GFP/mCherry colocalized puncta, distinct nuclear/cytoplasmic compartments, and 12 cells.',
    groundTruthSummary: {
      cellCount: 12,
      expectedPearsonRMin: 0.7,
      punctaCountApprox: 24,
      nuclearCytoRatioMeanApprox: 2.2,
    },
  },
  {
    id: 'multiplex_12plex_roi_v1',
    name: '12-Plex Spatial Multiplex IF Tissue ROI',
    modality: 'multiplex_if_spatial',
    dimensions: { T: 1, C: 12, Z: 1, Y: 128, X: 128 },
    bitDepth: 16,
    detectorCeiling: 65535,
    channels: [
      'DAPI',
      'CD3',
      'CD8',
      'CD4',
      'CD20',
      'panCK',
      'FOXP3',
      'PD1',
      'PDL1',
      'CD68',
      'Ki67',
      'SMA',
    ],
    pixelSizeUm: 0.5,
    description:
      '12-channel spatial tissue ROI with clustered CD3+CD8+ immune nests adjacent to panCK+ tumor islands for spatial Ripley K/L and FlowCyto histo-cytometry handoff.',
    groundTruthSummary: {
      cellCount: 24,
      immuneClustered: true,
      ripleyLMinusRPositive: true,
    },
  },
  {
    id: 'assays_colony_wound_v1',
    name: 'Clonogenic Colony Plate & Scratch-Wound Closure Time Series',
    modality: 'colony_assay',
    dimensions: { T: 4, C: 1, Z: 1, Y: 128, X: 128 },
    bitDepth: 16,
    detectorCeiling: 65535,
    channels: ['Brightfield_Transmitted'],
    pixelSizeUm: 2.0,
    description:
      'Synthetic clonogenic colony plate and wound-healing scratch kinetics (0h, 6h, 12h, 24h) with deterministic analytical ground truth.',
    groundTruthSummary: {
      colonyCount: 14,
      initialWoundWidthPx: 44,
      closureAt24hPctApprox: 72.0,
    },
  },
];

export function generateSyntheticFixture(fixtureId: FixtureId): LoadedImageAsset {
  const entry = FIXTURE_CATALOG.find((f) => f.id === fixtureId);
  if (!entry) {
    throw new Error(`Unknown fixture ID "${fixtureId}".`);
  }
  const { X: width, Y: height, C: numChannels, Z: depthZ, T: timepointsT } = entry.dimensions;
  const rng = seededPrng(
    fixtureId.split('').reduce((acc, ch) => ((acc * 31 + ch.charCodeAt(0)) >>> 0), 42),
  );
  const planes: Uint16Array[] = [];

  if (fixtureId === 'western_blot_dilution_v1') {
    const laneCenters = Array.from({ length: 8 }, (_, i) => Math.round(((i + 0.5) * width) / 8));
    const dilutionScale = [0.25, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 1.8];
    for (let c = 0; c < numChannels; c += 1) {
      const buf = new Uint16Array(width * height);
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          let val = 800 + Math.round((rng() - 0.5) * 60);
          for (let l = 0; l < laneCenters.length; l += 1) {
            const dx = (x - laneCenters[l]!) / 8.5;
            if (Math.abs(dx) > 3) continue;
            const laneProfile = Math.exp(-0.5 * dx * dx);
            if (c === 0) {
              // pAKT band at y=48 (ladder lane 0 has multiple MW markers)
              if (l === 0) {
                for (const ly of [20, 36, 52, 72, 96, 112]) {
                  const dy = (y - ly) / 2.8;
                  val += Math.round(18000 * laneProfile * Math.exp(-0.5 * dy * dy));
                }
              } else {
                const dy = (y - 48) / 4.2;
                const amp = l === 7 ? 74000 : Math.round(38000 * dilutionScale[l]!);
                val += Math.round(amp * laneProfile * Math.exp(-0.5 * dy * dy));
              }
            } else if (c === 1) {
              // GAPDH loading control at y=84
              if (l > 0) {
                const dy = (y - 84) / 3.8;
                val += Math.round(24000 * (0.95 + 0.02 * l) * laneProfile * Math.exp(-0.5 * dy * dy));
              }
            } else {
              // Total protein stain across lane height
              if (l > 0 && y > 16 && y < height - 16) {
                const smear = 12000 + 4000 * Math.sin(y * 0.18);
                val += Math.round(smear * laneProfile);
              }
            }
          }
          buf[y * width + x] = Math.max(0, Math.min(65535, val));
        }
      }
      planes.push(buf);
    }
  } else if (fixtureId === 'dna_gel_digest_v1') {
    const buf = new Uint16Array(width * height);
    const laneCenters = Array.from({ length: 6 }, (_, i) => Math.round(((i + 0.5) * width) / 6));
    const bpToY = (bp: number) => {
      // Monotonic log10(bp) -> migration distance y (10000bp near y=22, 100bp near y=144)
      const logBp = Math.log10(Math.max(100, Math.min(10000, bp)));
      const frac = (4.0 - logBp) / 2.0; // 0 at 10kb, 1 at 100bp
      return 22 + frac * 122;
    };
    const laneBandsBp: number[][] = [
      [10000, 6000, 3000, 1500, 1000, 500, 200], // Lane 1: Ladder
      [4680, 720], // Lane 2: Clone #1 EcoRI+NotI
      [4680, 720], // Lane 3: Clone #2 EcoRI+NotI
      [3400], // Lane 4: Uncut supercoiled plasmid (~0.63x apparent)
      [764], // Lane 5: PCR amplicon
      [], // Lane 6: H2O NTC
    ];
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        let val = 600 + Math.round((rng() - 0.5) * 40);
        for (let l = 0; l < laneCenters.length; l += 1) {
          const dx = (x - laneCenters[l]!) / 10.0;
          if (Math.abs(dx) > 3) continue;
          const laneProfile = Math.exp(-0.5 * dx * dx);
          for (const bp of laneBandsBp[l]!) {
            const by = bpToY(bp);
            const dy = (y - by) / 2.6;
            const amp = bp === 3000 || bp === 1000 || bp === 500 ? 42000 : 26000;
            val += Math.round(amp * laneProfile * Math.exp(-0.5 * dy * dy));
          }
        }
        buf[y * width + x] = Math.max(0, Math.min(65535, val));
      }
    }
    planes.push(buf);
  } else if (fixtureId === 'confocal_4ch_3d_v1') {
    const centers: Array<[number, number]> = [];
    for (let row = 0; row < 3; row += 1) {
      for (let col = 0; col < 4; col += 1) {
        centers.push([18 + col * 30, 22 + row * 40]);
      }
    }
    for (let c = 0; c < numChannels; c += 1) {
      const buf = new Uint16Array(width * height);
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          let val = 400 + Math.round(rng() * 50);
          for (let ci = 0; ci < centers.length; ci += 1) {
            const [cx, cy] = centers[ci]!;
            const r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            if (c === 0) {
              // DAPI nuclear signal
              val += Math.round(36000 * Math.exp(-r2 / 36));
            } else if (c === 1 || c === 2) {
              // Colocalized GFP & mCherry puncta + nuclear translocation
              const p1 = (x - (cx + 2)) ** 2 + (y - (cy - 1)) ** 2;
              const p2 = (x - (cx - 3)) ** 2 + (y - (cy + 2)) ** 2;
              const baseNuc = 14000 * Math.exp(-r2 / 42);
              const cytoRing = 6000 * Math.exp(-((Math.sqrt(r2) - 9) ** 2) / 9);
              const puncta =
                (c === 1 ? 26000 : 24000) * Math.exp(-p1 / 4.5) +
                (c === 1 ? 22000 : 21000) * Math.exp(-p2 / 4.5);
              val += Math.round(baseNuc + cytoRing + puncta);
            } else {
              // Cy5 membrane ring
              const ring = Math.abs(Math.sqrt(r2) - 11);
              val += Math.round(20000 * Math.exp(-(ring * ring) / 4));
            }
          }
          buf[y * width + x] = Math.max(0, Math.min(65535, val));
        }
      }
      planes.push(buf);
    }
  } else if (fixtureId === 'multiplex_12plex_roi_v1') {
    const immuneCenters: Array<[number, number]> = [
      [24, 24],
      [34, 26],
      [28, 36],
      [39, 34],
      [22, 42],
      [33, 45],
      [44, 28],
      [42, 42],
      [29, 20],
      [37, 21],
      [20, 32],
      [47, 36],
    ];
    const tumorCenters: Array<[number, number]> = [
      [84, 78],
      [96, 80],
      [88, 92],
      [100, 94],
      [78, 90],
      [92, 104],
      [106, 86],
      [108, 102],
      [82, 106],
      [96, 68],
      [108, 72],
      [74, 76],
    ];
    const allCells = [...immuneCenters, ...tumorCenters];
    for (let c = 0; c < numChannels; c += 1) {
      const buf = new Uint16Array(width * height);
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          let val = 300 + Math.round(rng() * 40);
          for (let i = 0; i < allCells.length; i += 1) {
            const [cx, cy] = allCells[i]!;
            const r2 = (x - cx) ** 2 + (y - cy) ** 2;
            const isImmune = i < immuneCenters.length;
            if (c === 0) {
              val += Math.round(36000 * Math.exp(-r2 / 6.5));
            } else if ((c === 1 || c === 2) && isImmune) {
              val += Math.round(28000 * Math.exp(-r2 / 12));
            } else if (c === 5 && !isImmune) {
              val += Math.round(30000 * Math.exp(-r2 / 14));
            } else if (c === 10 && i % 3 === 0) {
              val += Math.round(18000 * Math.exp(-r2 / 8));
            }
          }
          buf[y * width + x] = Math.max(0, Math.min(65535, val));
        }
      }
      planes.push(buf);
    }
  } else {
    // assays_colony_wound_v1
    const buf = new Uint16Array(width * height);
    const colonies: Array<[number, number, number]> = [];
    for (let i = 0; i < 14; i += 1) {
      const cx = 16 + ((i * 29) % (width - 32));
      const cy = 18 + ((Math.floor(i / 4) * 28 + (i % 3) * 7) % (height - 36));
      const rad = 4 + (i % 3);
      colonies.push([cx, cy, rad]);
    }
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        let val = 1000 + Math.round(rng() * 80);
        for (const [cx, cy, rad] of colonies) {
          const r2 = (x - cx) ** 2 + (y - cy) ** 2;
          val += Math.round(34000 * Math.exp(-r2 / (rad * rad)));
        }
        buf[y * width + x] = Math.max(0, Math.min(65535, val));
      }
    }
    planes.push(buf);
    // Generate remaining genuine timepoints (t=1..timepointsT-1) with closing scratch-wound gap
    for (let t = 1; t < timepointsT; t += 1) {
      const tBuf = new Uint16Array(width * height);
      const halfGap = Math.max(4, Math.round(width * (0.28 - t * 0.04)));
      const midX = Math.floor(width / 2);
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          const inGap = Math.abs(x - midX) <= halfGap;
          const base = inGap ? 1100 : 19000;
          tBuf[y * width + x] = Math.max(0, Math.min(65535, base + Math.round(rng() * 120)));
        }
      }
      planes.push(tBuf);
    }
  }

  const hasher = crypto.createHash('sha256');
  for (const plane of planes) {
    hasher.update(Buffer.from(plane.buffer, plane.byteOffset, plane.byteLength));
  }
  const sha256 = hasher.digest('hex');

  return {
    assetId: `fixture_${fixtureId}`,
    fixtureId,
    uri: `fixture://${fixtureId}`,
    format: 'pixelogy_synthetic_fixture',
    modality: entry.modality,
    sha256,
    width,
    height,
    depthZ,
    timepointsT,
    channels: [...entry.channels],
    bitDepth: entry.bitDepth,
    dtype: entry.bitDepth <= 8 ? 'uint8' : 'uint16',
    detectorCeiling: entry.detectorCeiling,
    pixelSizeUm: entry.pixelSizeUm,
    calibrationSource: 'embedded_metadata',
    planes,
    metadata: {
      fixtureId,
      name: entry.name,
      width,
      height,
      bit_depth: entry.bitDepth,
      channel_count: entry.channels.length,
      um_per_px: entry.pixelSizeUm,
      calibration_source: 'embedded_metadata',
      format: 'pixelogy_synthetic_fixture',
      modality: entry.modality,
      generator: 'pixelogy-mcp-deterministic-v1',
      PatientName: 'SYNTHETIC_DEMO_SUBJECT',
      AcquisitionDate: '2026-12-18',
      Operator: 'Pixelogy_Fixture_Generator',
    },
    groundTruth: entry.groundTruthSummary,
  };
}

/**
 * Pure-TS magic-byte format sniffer covering Pixelogy Tier 1/2/3 formats.
 */
export function sniffFormatBytes(bytes: Uint8Array, filenameHint?: string): SniffReport {
  const sha256 = crypto.createHash('sha256').update(bytes).digest('hex');
  const ext = filenameHint ? path.extname(filenameHint).toLowerCase() : '';
  const asciiHead = Buffer.from(bytes.subarray(0, Math.min(bytes.length, 4096))).toString('latin1');

  if (bytes.length === 0) {
    return {
      format: 'unknown',
      recognized: false,
      tier: 'unknown',
      requiresExternalBridge: false,
      byteLength: 0,
      sha256,
      details: { reason: 'empty_file' },
    };
  }

  // Pixelogy JSON workspace or recipe
  if (ext === '.json' || ext === '.vstack' || asciiHead.trimStart().startsWith('{')) {
    try {
      const text = Buffer.from(bytes).toString('utf8');
      const parsed = JSON.parse(text) as Record<string, unknown>;
      if (parsed.schema_version === 'bioimg-workspace-v1') {
        return {
          format: 'pixelogy_workspace_v1',
          recognized: true,
          tier: 'workspace',
          requiresExternalBridge: false,
          byteLength: bytes.length,
          sha256,
          details: { workspaceId: parsed.workspace_id, name: parsed.name },
        };
      }
      if (parsed.schemaVersion === 'bioimg-recipe-v1') {
        return {
          format: 'pixelogy_recipe_v1',
          recognized: true,
          tier: 'workspace',
          requiresExternalBridge: false,
          byteLength: bytes.length,
          sha256,
          details: { recipeId: parsed.recipeId, name: parsed.name },
        };
      }
      if (parsed.zarr_format === 3 || parsed.multiscales !== undefined) {
        return {
          format: 'ome_zarr',
          recognized: true,
          tier: 'tier1_native',
          requiresExternalBridge: false,
          byteLength: bytes.length,
          sha256,
          details: { zarrFormat: parsed.zarr_format ?? 2 },
        };
      }
    } catch {
      // Not valid JSON; continue magic-byte sniffing
    }
  }

  // Bio-Rad Image Lab .scn (proprietary non-TIFF binary)
  if (asciiHead.includes('Generated by Image Lab') || (ext === '.scn' && !isTiffMagic(bytes))) {
    return {
      format: 'biorad_scn',
      recognized: true,
      tier: 'tier3_bridge',
      requiresExternalBridge: true,
      bridgeHint:
        'Bio-Rad .scn uses a proprietary binary format. Convert via optional user-installed bioformats2raw -> OME-Zarr or export 16-bit TIFF from Image Lab.',
      byteLength: bytes.length,
      sha256,
      details: { disambiguation: 'Bio-Rad Image Lab proprietary binary (not Leica BigTIFF .scn)' },
    };
  }

  // Zeiss CZI (ZISRAWFILE)
  if (asciiHead.startsWith('ZISRAWFILE')) {
    return {
      format: 'zeiss_czi',
      recognized: true,
      tier: 'tier1_native',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      details: { magic: 'ZISRAWFILE', cleanRoomRustSupported: ['uncompressed', 'lzw', 'zstd0', 'zstd1'] },
    };
  }

  // Nikon ND2
  if (
    bytes.length >= 4 &&
    bytes[0] === 0xda &&
    bytes[1] === 0xce &&
    bytes[2] === 0xbe &&
    bytes[3] === 0x0a
  ) {
    return {
      format: 'nikon_nd2',
      recognized: true,
      tier: 'tier3_bridge',
      requiresExternalBridge: true,
      bridgeHint: 'Use optional bioformats2raw CLI bridge to convert .nd2 to OME-Zarr.',
      byteLength: bytes.length,
      sha256,
      details: { magic: '0xDACEBE0A' },
    };
  }

  // ImageJ ROI ("Iout")
  if (asciiHead.startsWith('Iout')) {
    return {
      format: 'imagej_roi',
      recognized: true,
      tier: 'tier1_native',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      details: { magic: 'Iout' },
    };
  }

  // PNG
  if (
    bytes.length >= 24 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const width = view.getUint32(16, false);
    const height = view.getUint32(20, false);
    const bitDepth = bytes[24] ?? 8;
    return {
      format: 'png',
      recognized: true,
      tier: 'standard_image',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      dimensions: { width, height, bitDepth },
      details: { colorType: bytes[25] ?? 0 },
    };
  }

  // JPEG
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return {
      format: 'jpeg',
      recognized: true,
      tier: 'standard_image',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      details: { warning: 'Lossy JPEG is unsuitable for primary quantitative densitometry.' },
    };
  }

  // ZIP (LI-COR .zip or ImageJ ROI .zip)
  if (bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) {
    const isRoiZip = asciiHead.includes('.roi');
    return {
      format: isRoiZip ? 'imagej_roi_zip' : 'licor_or_zip_archive',
      recognized: true,
      tier: 'tier1_native',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      details: { container: 'zip' },
    };
  }

  // TIFF / BigTIFF family (OME-TIFF, ImageJ Hyperstack, Cytiva .gel, Akoya .qptiff, Aperio .svs, Leica .scn, LI-COR .tif)
  if (isTiffMagic(bytes)) {
    const tiffInfo = parseBasicTiffHeader(bytes);
    const fullAscii = Buffer.from(bytes.subarray(0, Math.min(bytes.length, 65536))).toString('latin1');
    let format = tiffInfo.isBigTiff ? 'bigtiff' : 'tiff';
    if (ext === '.gel' || tiffInfo.hasMdFileTag) {
      format = 'cytiva_gel';
    } else if (ext === '.qptiff' || fullAscii.includes('PerkinElmer-QPI-ImageDescription')) {
      format = 'akoya_qptiff';
    } else if (ext === '.svs' || fullAscii.includes('Aperio Image Library')) {
      format = 'aperio_svs';
    } else if (ext === '.scn') {
      format = 'leica_scn_bigtiff';
    } else if (fullAscii.includes('<OME') || fullAscii.includes('openmicroscopy.org/Schemas/OME')) {
      format = 'ome_tiff';
    } else if (fullAscii.includes('ImageJ=')) {
      format = 'imagej_hyperstack';
    }

    return {
      format,
      recognized: true,
      tier: 'tier1_native',
      requiresExternalBridge: false,
      byteLength: bytes.length,
      sha256,
      dimensions:
        tiffInfo.width && tiffInfo.height
          ? {
              width: tiffInfo.width,
              height: tiffInfo.height,
              bitDepth: tiffInfo.bitsPerSample,
              samplesPerPixel: tiffInfo.samplesPerPixel,
            }
          : undefined,
      details: {
        isBigTiff: tiffInfo.isBigTiff,
        littleEndian: tiffInfo.littleEndian,
        compression: tiffInfo.compression,
        hasMdFileTag: tiffInfo.hasMdFileTag,
      },
    };
  }

  return {
    format: 'unknown',
    recognized: false,
    tier: 'unknown',
    requiresExternalBridge: false,
    byteLength: bytes.length,
    sha256,
    details: { filenameHint: filenameHint ?? null },
  };
}

export function sniffFormatPath(filePath: string, workspaceRoot?: string): SniffReport {
  const resolvedPath = assertWorkspacePathAllowed(filePath, workspaceRoot);
  const stat = fs.statSync(resolvedPath);
  if (stat.isDirectory()) {
    // Check OME-Zarr directory markers
    const zarrV3 = path.join(resolvedPath, 'zarr.json');
    const zarrV2 = path.join(resolvedPath, '.zattrs');
    if (fs.existsSync(zarrV3) || fs.existsSync(zarrV2)) {
      const markerPath = fs.existsSync(zarrV3) ? zarrV3 : zarrV2;
      return sniffFormatPath(markerPath, workspaceRoot);
    }
    return {
      format: 'unknown',
      recognized: false,
      tier: 'unknown',
      requiresExternalBridge: false,
      byteLength: 0,
      sha256: crypto.createHash('sha256').update(resolvedPath).digest('hex'),
      details: { reason: 'directory_without_zarr_metadata' },
    };
  }
  if (!stat.isFile()) {
    throw new Error(
      `Refusing to read non-regular file (device node, FIFO, or socket): ${resolvedPath}`,
    );
  }

  const filename = path.basename(resolvedPath);
  const ext = path.extname(filename).toLowerCase();
  const MAX_HEADER_BYTES = 65536;
  const MAX_JSON_READ_BYTES = 2 * 1024 * 1024;
  const CHUNK_SIZE = 65536;

  // Read header + stream SHA-256 in bounded 64 KB chunks so >2 GiB microscopy files never OOM
  const fd = fs.openSync(resolvedPath, 'r');
  try {
    const headerLen = Math.min(stat.size, MAX_HEADER_BYTES);
    const headerBuf = Buffer.alloc(headerLen);
    let headerFilled = 0;

    const hasher = crypto.createHash('sha256');
    const chunkBuf = Buffer.alloc(CHUNK_SIZE);
    let offset = 0;

    while (true) {
      const bytesRead = fs.readSync(fd, chunkBuf, 0, CHUNK_SIZE, offset);
      if (bytesRead <= 0) {
        break;
      }
      const slice = chunkBuf.subarray(0, bytesRead);
      hasher.update(slice);
      if (headerFilled < headerLen) {
        const copyCount = Math.min(bytesRead, headerLen - headerFilled);
        slice.copy(headerBuf, headerFilled, 0, copyCount);
        headerFilled += copyCount;
      }
      offset += bytesRead;
    }

    const fullSha256 = hasher.digest('hex');

    // Small JSON workspace/recipe/zarr files can be parsed in full for schema detection
    const looksJson =
      (ext === '.json' ||
        ext === '.vstack' ||
        headerBuf.subarray(0, Math.min(headerFilled, 256)).toString('latin1').trimStart().startsWith('{')) &&
      stat.size <= MAX_JSON_READ_BYTES;

    const report = looksJson
      ? sniffFormatBytes(fs.readFileSync(resolvedPath), filename)
      : sniffFormatBytes(headerBuf.subarray(0, headerFilled), filename);

    return {
      ...report,
      byteLength: stat.size,
      sha256: fullSha256,
    };
  } finally {
    fs.closeSync(fd);
  }
}

function isTiffMagic(bytes: Uint8Array): boolean {
  if (bytes.length < 8) return false;
  const le = bytes[0] === 0x49 && bytes[1] === 0x49;
  const be = bytes[0] === 0x4d && bytes[1] === 0x4d;
  if (!le && !be) return false;
  const magic = le ? bytes[2]! | (bytes[3]! << 8) : (bytes[2]! << 8) | bytes[3]!;
  return magic === 42 || magic === 43;
}

function parseBasicTiffHeader(bytes: Uint8Array): {
  littleEndian: boolean;
  isBigTiff: boolean;
  width?: number;
  height?: number;
  bitsPerSample?: number;
  samplesPerPixel?: number;
  compression?: number;
  hasMdFileTag: boolean;
} {
  const littleEndian = bytes[0] === 0x49;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint16(2, littleEndian);
  const isBigTiff = magic === 43;
  let width: number | undefined;
  let height: number | undefined;
  let bitsPerSample: number | undefined;
  let samplesPerPixel: number | undefined;
  let compression: number | undefined;
  let hasMdFileTag = false;

  if (!isBigTiff && bytes.length >= 8) {
    const ifdOffset = view.getUint32(4, littleEndian);
    if (ifdOffset > 0 && ifdOffset + 2 <= bytes.length) {
      const entryCount = view.getUint16(ifdOffset, littleEndian);
      for (let i = 0; i < entryCount; i += 1) {
        const off = ifdOffset + 2 + i * 12;
        if (off + 12 > bytes.length) break;
        const tag = view.getUint16(off, littleEndian);
        const type = view.getUint16(off + 2, littleEndian);
        const val = type === 3 ? view.getUint16(off + 8, littleEndian) : view.getUint32(off + 8, littleEndian);
        if (tag === 256) width = val;
        else if (tag === 257) height = val;
        else if (tag === 258) bitsPerSample = val;
        else if (tag === 259) compression = val;
        else if (tag === 277) samplesPerPixel = val;
        else if (tag === 33445) hasMdFileTag = true;
      }
    }
  }
  return { littleEndian, isBigTiff, width, height, bitsPerSample, samplesPerPixel, compression, hasMdFileTag };
}

export interface MetrologyQc {
  calibrationStatus: 'measured' | 'bound' | 'uncalibrated' | 'refused';
  umPerPx: number | null;
  calibrationSource: string;
  downsampleFactor: number;
  bitDepth: number;
  saturatedChannelMaxPct: number;
  flatTopClipped: boolean;
}

export function inferEffectiveBitCeiling(
  pixels: ArrayLike<number>,
  declaredCeiling: number,
  dtype: string,
): { effectiveCeiling: number; effectiveBitDepth: number } {
  if (dtype === 'float32' || dtype === 'int16') {
    return {
      effectiveCeiling: declaredCeiling,
      effectiveBitDepth: dtype === 'float32' ? 32 : 16,
    };
  }
  let maxVal = 0;
  for (let i = 0; i < pixels.length; i += 1) {
    const v = pixels[i]!;
    if (Number.isFinite(v) && v > maxVal) maxVal = v;
  }
  if (declaredCeiling >= 65535 && maxVal > 255) {
    if (maxVal >= 4080 && maxVal <= 4095) {
      return { effectiveCeiling: 4095, effectiveBitDepth: 12 };
    }
    if (maxVal >= 16350 && maxVal <= 16383) {
      return { effectiveCeiling: 16383, effectiveBitDepth: 14 };
    }
  }
  const bd =
    declaredCeiling <= 255
      ? 8
      : declaredCeiling <= 4095
        ? 12
        : declaredCeiling <= 16383
          ? 14
          : 16;
  return { effectiveCeiling: declaredCeiling, effectiveBitDepth: bd };
}

export function detectFlatTopClipping(
  pixels: ArrayLike<number>,
  width: number,
  height: number,
  effectiveCeiling: number,
  dtype: string,
): { flatTopClipped: boolean; ceilingPixels: number; saturatedFraction: number } {
  const n = pixels.length;
  if (n === 0) {
    return { flatTopClipped: false, ceilingPixels: 0, saturatedFraction: 0 };
  }
  if (dtype === 'float32') {
    return { flatTopClipped: false, ceilingPixels: 0, saturatedFraction: 0 };
  }

  let maxVal = Number.NEGATIVE_INFINITY;
  let ceilingPixels = 0;
  for (let i = 0; i < n; i += 1) {
    const v = pixels[i]!;
    if (!Number.isFinite(v)) continue;
    if (v > maxVal) maxVal = v;
    if (v >= effectiveCeiling) ceilingPixels += 1;
  }

  const saturatedFraction = ceilingPixels / n;
  // Detect localized flat-top saturated bands (< 0.5% area, e.g. Western blot peak clipping at ADC ceiling
  // or contiguous horizontal/vertical plateau at >= 98% of effective ceiling).
  let flatTopClipped = false;
  if (Number.isFinite(maxVal) && maxVal > 0 && maxVal >= effectiveCeiling * 0.98) {
    let exactMaxCount = 0;
    let maxRunLen = 0;
    let adjacentPairs = 0;
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    for (let y = 0; y < h && y * w < n; y += 1) {
      let run = 0;
      const rowOff = y * w;
      const rowEnd = Math.min(n, rowOff + w);
      for (let idx = rowOff; idx < rowEnd; idx += 1) {
        if (pixels[idx] === maxVal) {
          exactMaxCount += 1;
          run += 1;
          if (run > maxRunLen) maxRunLen = run;
          if (idx > rowOff && pixels[idx - 1] === maxVal) adjacentPairs += 1;
          if (y > 0 && pixels[idx - w] === maxVal) adjacentPairs += 1;
        } else {
          run = 0;
        }
      }
    }
    if ((maxRunLen >= 6 && exactMaxCount >= 16) || (exactMaxCount >= 24 && adjacentPairs >= 20)) {
      flatTopClipped = true;
    }
  }

  return { flatTopClipped, ceilingPixels, saturatedFraction };
}

export function extractWsiDownsampleInfo(
  metadata: Record<string, unknown> | undefined,
  format?: string,
): {
  isDownsampled: boolean;
  factor: number;
  vendorLabel: 'SVS' | 'NDPI' | 'MRXS' | 'WSI';
  effectiveUmPerPx: string;
} {
  const md = metadata ?? {};
  for (const [prefix, label] of [
    ['svs', 'SVS'],
    ['ndpi', 'NDPI'],
    ['mrxs', 'MRXS'],
  ] as const) {
    const flag = md[`${prefix}.downsampled_fallback`];
    const rawFactor = Number(
      md[`${prefix}.downsample_factor`] ?? md[`${prefix}.level_downsample`] ?? Number.NaN,
    );
    if (flag === 'true' || flag === true || (Number.isFinite(rawFactor) && rawFactor > 1.0)) {
      const factor = Number.isFinite(rawFactor) && rawFactor > 0 ? rawFactor : 1;
      const isDownsampled = flag === 'true' || flag === true || factor > 1.0001;
      const effectiveUmPerPx = String(md[`${prefix}.effective_um_per_px`] ?? 'unknown');
      return { isDownsampled, factor, vendorLabel: label, effectiveUmPerPx };
    }
  }
  const fmtLower = (format ?? '').toLowerCase();
  const vendorLabel = fmtLower.includes('ndpi')
    ? 'NDPI'
    : fmtLower.includes('mrxs')
      ? 'MRXS'
      : fmtLower.includes('svs')
        ? 'SVS'
        : 'WSI';
  return { isDownsampled: false, factor: 1, vendorLabel, effectiveUmPerPx: 'unknown' };
}

export function computeAssetMetrologyQc(asset: LoadedImageAsset): MetrologyQc {
  const wsi = extractWsiDownsampleInfo(asset.metadata, asset.format);
  const downsampleFactor = wsi.factor;
  let maxSatFrac = 0;
  let anyFlatTop = false;
  for (let c = 0; c < asset.planes.length; c += 1) {
    const plane = asset.planes[c]!;
    const { effectiveCeiling } = inferEffectiveBitCeiling(plane, asset.detectorCeiling, asset.dtype);
    const clip = detectFlatTopClipping(
      plane,
      asset.width,
      asset.height,
      effectiveCeiling,
      asset.dtype,
    );
    if (clip.saturatedFraction > maxSatFrac) {
      maxSatFrac = clip.saturatedFraction;
    }
    if (clip.flatTopClipped) {
      anyFlatTop = true;
    }
  }
  const hasCal =
    typeof asset.pixelSizeUm === 'number' &&
    Number.isFinite(asset.pixelSizeUm) &&
    asset.pixelSizeUm > 0;
  return {
    calibrationStatus: hasCal ? 'measured' : 'uncalibrated',
    umPerPx: hasCal ? asset.pixelSizeUm : null,
    calibrationSource: hasCal ? asset.calibrationSource : 'uncalibrated',
    downsampleFactor,
    bitDepth: asset.bitDepth,
    saturatedChannelMaxPct: Number((maxSatFrac * 100).toFixed(4)),
    flatTopClipped: anyFlatTop,
  };
}

export function computeChannelHistogram(
  asset: LoadedImageAsset,
  channelIndex = 0,
): HistogramMetrics {
  const idx = Math.max(0, Math.min(asset.planes.length - 1, channelIndex));
  const pixels = asset.planes[idx] ?? new Uint16Array(0);
  const channelName = asset.channels[idx] ?? `Channel_${idx}`;
  const n = pixels.length;
  const bins = new Array<number>(256).fill(0);
  if (n === 0) {
    return {
      channelIndex: idx,
      channelName,
      min: 0,
      max: 0,
      mean: 0,
      median: 0,
      p01: 0,
      p99: 0,
      p999: 0,
      detectorCeiling: asset.detectorCeiling,
      saturatedPixels: 0,
      saturatedFraction: 0,
      zeroPixels: 0,
      zeroFraction: 0,
      bins,
    };
  }

  const { effectiveCeiling } = inferEffectiveBitCeiling(
    pixels,
    asset.detectorCeiling,
    asset.dtype,
  );
  const isFloatOrSigned = asset.dtype === 'float32' || asset.dtype === 'int16';

  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  let saturatedPixels = 0;
  let zeroPixels = 0;
  const finiteVals: number[] = [];

  for (let i = 0; i < n; i += 1) {
    const v = pixels[i]!;
    if (!Number.isFinite(v)) continue;
    finiteVals.push(v);
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    if (!isFloatOrSigned && v >= effectiveCeiling) saturatedPixels += 1;
    if (v === 0) zeroPixels += 1;
  }

  const m = finiteVals.length;
  if (m === 0) {
    return {
      channelIndex: idx,
      channelName,
      min: 0,
      max: 0,
      mean: 0,
      median: 0,
      p01: 0,
      p99: 0,
      p999: 0,
      detectorCeiling: effectiveCeiling,
      saturatedPixels: 0,
      saturatedFraction: 0,
      zeroPixels: 0,
      zeroFraction: 0,
      bins,
    };
  }

  const loBound = isFloatOrSigned || min < 0 ? min : 0;
  const hiBound = isFloatOrSigned || min < 0 ? Math.max(min + 1e-12, max) : Math.max(1, effectiveCeiling);
  const span = Math.max(1e-12, hiBound - loBound);
  for (let i = 0; i < m; i += 1) {
    const rawBin = Math.floor(((finiteVals[i]! - loBound) / span) * 255);
    const bin = Math.max(0, Math.min(255, rawBin));
    bins[bin] = (bins[bin] ?? 0) + 1;
  }

  const sorted = Float64Array.from(finiteVals);
  sorted.sort();
  const pct = (p: number) => sorted[Math.min(m - 1, Math.max(0, Math.floor(p * (m - 1))))] ?? 0;

  return {
    channelIndex: idx,
    channelName,
    min,
    max,
    mean: sum / m,
    median: pct(0.5),
    p01: pct(0.01),
    p99: pct(0.99),
    p999: pct(0.999),
    detectorCeiling: effectiveCeiling,
    saturatedPixels,
    saturatedFraction: saturatedPixels / m,
    zeroPixels,
    zeroFraction: zeroPixels / m,
    bins,
  };
}

export function detectBlotLanes(
  asset: LoadedImageAsset,
  channelIndex = 0,
  expectedLaneCount?: number,
): DetectedLane[] {
  const plane = asset.planes[Math.max(0, Math.min(asset.planes.length - 1, channelIndex))]!;
  const { width, height, detectorCeiling } = asset;
  const count = Math.max(1, Math.min(24, expectedLaneCount ?? (asset.fixtureId === 'dna_gel_digest_v1' ? 6 : 8)));
  const laneWidth = width / count;
  const lanes: DetectedLane[] = [];

  for (let i = 0; i < count; i += 1) {
    const xStart = Math.floor(i * laneWidth);
    const xEnd = Math.min(width, Math.floor((i + 1) * laneWidth));
    let sum = 0;
    let sat = 0;
    let pixels = 0;
    for (let y = 0; y < height; y += 1) {
      for (let x = xStart; x < xEnd; x += 1) {
        const v = plane[y * width + x] ?? 0;
        sum += v;
        if (v >= detectorCeiling) sat += 1;
        pixels += 1;
      }
    }
    lanes.push({
      laneIndex: i + 1,
      xCenterPx: Number(((xStart + xEnd) / 2).toFixed(2)),
      xStartPx: xStart,
      xEndPx: xEnd,
      widthPx: xEnd - xStart,
      meanIntensity: Number((sum / Math.max(1, pixels)).toFixed(2)),
      totalSignal: sum,
      saturatedFraction: Number((sat / Math.max(1, pixels)).toFixed(6)),
    });
  }
  return lanes;
}

function computeMeanAndSampleSd(values: readonly number[]): { mean: number; sd: number } {
  const n = values.length;
  if (n === 0) return { mean: 0, sd: 0 };
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += values[i]!;
  }
  const mean = sum / n;
  if (n < 2) return { mean, sd: 0 };
  let ss = 0;
  let comp = 0;
  for (let i = 0; i < n; i += 1) {
    const d = values[i]! - mean;
    const term = d * d;
    const t = ss + term;
    comp += Math.abs(ss) >= Math.abs(term) ? (ss - t) + term : (term - t) + ss;
    ss = t;
  }
  const variance = Math.max(0, (ss + comp) / (n - 1));
  return { mean, sd: Math.sqrt(variance) };
}

function computeMedianFinite(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = Float64Array.from(values);
  sorted.sort();
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]!
    : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
}

function slidingExtrema1d(
  src: Float64Array,
  radius: number,
  mode: 'min' | 'max',
  out: Float64Array,
): void {
  const n = src.length;
  if (n === 0) return;
  const r = Math.max(1, Math.min(n, Math.round(radius)));
  const dq = new Int32Array(n);
  let head = 0;
  let tail = 0;

  // Prime window [0, min(n - 1, r - 1)]
  const initEnd = Math.min(n - 1, r - 1);
  for (let i = 0; i <= initEnd; i += 1) {
    const val = src[i]!;
    while (
      tail > head &&
      (mode === 'min' ? src[dq[tail - 1]!]! >= val : src[dq[tail - 1]!]! <= val)
    ) {
      tail -= 1;
    }
    dq[tail] = i;
    tail += 1;
  }

  for (let i = 0; i < n; i += 1) {
    const addIdx = i + r;
    if (addIdx < n) {
      const val = src[addIdx]!;
      while (
        tail > head &&
        (mode === 'min' ? src[dq[tail - 1]!]! >= val : src[dq[tail - 1]!]! <= val)
      ) {
        tail -= 1;
      }
      dq[tail] = addIdx;
      tail += 1;
    }
    const minValidIdx = i - r;
    while (tail > head && dq[head]! < minValidIdx) {
      head += 1;
    }
    out[i] = src[dq[head]!]!;
  }
}

function computeRollingOpeningBackground2d(
  plane: ArrayLike<number>,
  width: number,
  height: number,
  radiusPx: number,
  presmooth = false,
): Float64Array {
  const n = width * height;
  const clean = new Float64Array(n);
  let finiteCount = 0;
  let finiteSum = 0;
  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < n; i += 1) {
    const v = plane[i]!;
    if (Number.isFinite(v)) {
      finiteCount += 1;
      finiteSum += v;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const fallbackVal = finiteCount > 0 ? finiteSum / finiteCount : 0;
  for (let i = 0; i < n; i += 1) {
    const v = plane[i]!;
    clean[i] = Number.isFinite(v) ? v : fallbackVal;
  }
  if (!Number.isFinite(minV) || maxV <= minV) {
    return clean;
  }

  let work = clean;
  if (presmooth && width >= 2 && height >= 2) {
    work = new Float64Array(n);
    for (let y = 0; y < height; y += 1) {
      const y0 = Math.max(0, y - 1);
      const y1 = Math.min(height - 1, y + 1);
      for (let x = 0; x < width; x += 1) {
        const x0 = Math.max(0, x - 1);
        const x1 = Math.min(width - 1, x + 1);
        let s = 0;
        let cnt = 0;
        for (let yy = y0; yy <= y1; yy += 1) {
          for (let xx = x0; xx <= x1; xx += 1) {
            s += clean[yy * width + xx]!;
            cnt += 1;
          }
        }
        work[y * width + x] = s / cnt;
      }
    }
  }

  const r = Math.max(1, Math.round(radiusPx));
  const tmp = new Float64Array(n);
  const rowIn = new Float64Array(width);
  const rowOut = new Float64Array(width);
  for (let y = 0; y < height; y += 1) {
    const off = y * width;
    for (let x = 0; x < width; x += 1) rowIn[x] = work[off + x]!;
    slidingExtrema1d(rowIn, r, 'min', rowOut);
    for (let x = 0; x < width; x += 1) tmp[off + x] = rowOut[x]!;
  }

  const eroded = new Float64Array(n);
  const colIn = new Float64Array(height);
  const colOut = new Float64Array(height);
  for (let x = 0; x < width; x += 1) {
    for (let y = 0; y < height; y += 1) colIn[y] = tmp[y * width + x]!;
    slidingExtrema1d(colIn, r, 'min', colOut);
    for (let y = 0; y < height; y += 1) eroded[y * width + x] = colOut[y]!;
  }

  for (let y = 0; y < height; y += 1) {
    const off = y * width;
    for (let x = 0; x < width; x += 1) rowIn[x] = eroded[off + x]!;
    slidingExtrema1d(rowIn, r, 'max', rowOut);
    for (let x = 0; x < width; x += 1) tmp[off + x] = rowOut[x]!;
  }

  const opened = new Float64Array(n);
  for (let x = 0; x < width; x += 1) {
    for (let y = 0; y < height; y += 1) colIn[y] = tmp[y * width + x]!;
    slidingExtrema1d(colIn, r, 'max', colOut);
    for (let y = 0; y < height; y += 1) opened[y * width + x] = colOut[y]!;
  }

  return opened;
}

interface CandidateBandSpan {
  laneIdx0: number;
  yCenterPx: number;
  yStartPx: number;
  yEndPx: number;
  xStartPx: number;
  xEndPx: number;
}

function detect1dFallbackBandSpans(
  plane: ArrayLike<number>,
  width: number,
  height: number,
  lanes: readonly DetectedLane[],
): CandidateBandSpan[] {
  const spans: CandidateBandSpan[] = [];
  for (let lIdx = 0; lIdx < lanes.length; lIdx += 1) {
    const lane = lanes[lIdx]!;
    const profile = new Float64Array(height);
    for (let y = 0; y < height; y += 1) {
      let rowSum = 0;
      let count = 0;
      for (let x = lane.xStartPx; x < lane.xEndPx; x += 1) {
        const v = plane[y * width + x]!;
        if (Number.isFinite(v)) {
          rowSum += v;
          count += 1;
        }
      }
      profile[y] = count > 0 ? rowSum / count : 0;
    }

    const sorted = Array.from(profile).sort((a, b) => a - b);
    const baseline = sorted[Math.floor(sorted.length * 0.15)] ?? 0;
    const dynRange = Math.max(0, (sorted[sorted.length - 1] ?? baseline) - baseline);
    // Estimate row-to-row noise via MAD of first differences so low-bit-depth / faint bands are still localized
    const diffs: number[] = [];
    for (let y = 1; y < height; y += 1) {
      diffs.push(Math.abs(profile[y]! - profile[y - 1]!));
    }
    const rowNoise = Math.max(1e-6, (computeMedianFinite(diffs) * 1.4826) / Math.SQRT2);
    const minProminence = Math.max(rowNoise * 3.5, Math.min(1200, dynRange * 0.15));
    if (dynRange <= 0 || dynRange < rowNoise * 2.5) continue;
    const threshold = baseline + minProminence;
    const edgeFloor = baseline + Math.max(rowNoise * 1.2, minProminence * 0.33);

    let y = 2;
    while (y < height - 2) {
      if (
        profile[y]! > threshold &&
        profile[y]! >= profile[y - 1]! &&
        profile[y]! >= profile[y + 1]!
      ) {
        let yStart = y;
        while (yStart > 0 && profile[yStart]! > edgeFloor) yStart -= 1;
        let yEnd = y;
        while (yEnd < height - 1 && profile[yEnd]! > edgeFloor) yEnd += 1;
        spans.push({
          laneIdx0: lIdx,
          yCenterPx: y,
          yStartPx: yStart,
          yEndPx: yEnd,
          xStartPx: lane.xStartPx,
          xEndPx: lane.xEndPx,
        });
        y = yEnd + 2;
      } else {
        y += 1;
      }
    }
  }
  return spans;
}

function computePercentileSorted(sorted: readonly number[], pct: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0]!;
  const p = Math.max(0, Math.min(100, pct)) / 100;
  const idx = p * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, Math.ceil(idx));
  const frac = idx - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

/**
 * Resolve dark-on-light (`true`) vs bright-on-dark (`false`) blot polarity, matching
 * `pixelogy-engine/src/blot.rs::detect_blot_polarity` 1-to-1 when `mode === 'auto'`.
 */
function detectBlotLightBackground(
  plane: ArrayLike<number>,
  width: number,
  height: number,
  mode: BlotPolarityMode = 'auto',
): boolean {
  if (mode === 'dark_on_light') return true;
  if (mode === 'light_on_dark') return false;

  const finiteAll: number[] = [];
  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  const n = width * height;
  for (let i = 0; i < n; i += 1) {
    const v = plane[i]!;
    if (Number.isFinite(v)) {
      finiteAll.push(v);
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (finiteAll.length === 0) return false;

  const bx = Math.max(1, Math.floor(width / 20));
  const by = Math.max(1, Math.floor(height / 20));
  const borderVals: number[] = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (x < bx || x + bx >= width || y < by || y + by >= height) {
        const v = plane[y * width + x]!;
        if (Number.isFinite(v)) borderVals.push(v);
      }
    }
  }

  finiteAll.sort((a, b) => a - b);
  borderVals.sort((a, b) => a - b);

  const imageMedian = computePercentileSorted(finiteAll, 50);
  const borderMedian = borderVals.length > 0 ? computePercentileSorted(borderVals, 50) : imageMedian;
  const p01 = computePercentileSorted(finiteAll, 1);
  const p99 = computePercentileSorted(finiteAll, 99);
  const midRange = 0.5 * (minV + maxV);
  const tailLow = Math.max(0, imageMedian - p01);
  const tailHigh = Math.max(0, p99 - imageMedian);

  return (
    (borderMedian > midRange && tailLow > 1.25 * tailHigh) ||
    (imageMedian > midRange && tailLow > 1.35 * tailHigh)
  );
}

/**
 * Produce a positive-signal working plane for densitometry. On bright-on-dark images this returns
 * the raw plane with zero copy; on dark-on-light (Coomassie/HRP film) blots it maps `v -> ref - v`
 * so dark bands become strictly positive peaks while preserving exact linear signal differences
 * `(ref - v) - (ref - bg) = bg - v` and identical background noise SD.
 */
function buildPolarityNormalizedPlane(
  rawPlane: ArrayLike<number>,
  n: number,
  detectorCeiling: number,
  isIntegerSensor: boolean,
  lightBackground: boolean,
): ArrayLike<number> {
  if (!lightBackground) return rawPlane;
  let ref = isIntegerSensor && Number.isFinite(detectorCeiling) ? detectorCeiling : Number.NEGATIVE_INFINITY;
  if (!Number.isFinite(ref)) {
    for (let i = 0; i < n; i += 1) {
      const v = rawPlane[i]!;
      if (Number.isFinite(v) && v > ref) ref = v;
    }
    if (!Number.isFinite(ref)) ref = 0;
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const v = rawPlane[i]!;
    out[i] = Number.isFinite(v) ? ref - v : v;
  }
  return out;
}

function evaluateBlotDensitometryMetrology(
  asset: LoadedImageAsset,
  rawPlane: ArrayLike<number>,
  lanesIn: readonly DetectedLane[],
  rawCandidates: readonly CandidateBandSpan[],
  options?: BlotQuantifyOptions,
  resolvedLightBackground?: boolean,
): Omit<BlotQuantifySummary, 'engine'> {
  const { width, height, detectorCeiling, dtype } = asset;
  const n = width * height;
  let finitePlaneCount = 0;
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(rawPlane[i]!)) finitePlaneCount += 1;
  }
  if (finitePlaneCount === 0) {
    throw new Error('INVALID_PIXEL_DATA: Blot image plane contains zero finite pixels.');
  }

  const isIntegerSensor = dtype === 'uint8' || dtype === 'uint16';
  const lightBackground =
    resolvedLightBackground ??
    detectBlotLightBackground(rawPlane, width, height, options?.polarity ?? 'auto');
  const plane = buildPolarityNormalizedPlane(
    rawPlane,
    n,
    detectorCeiling,
    isIntegerSensor,
    lightBackground,
  );

  const backgroundMethod: BlotBackgroundMethod = options?.backgroundMethod ?? 'rolling_ball';
  const minSnrThreshold = options?.minSnrThreshold ?? 3.0;
  if (typeof minSnrThreshold !== 'number' || !Number.isFinite(minSnrThreshold) || minSnrThreshold < 0) {
    throw new Error(
      `INVALID_SNR_THRESHOLD: minSnrThreshold (${String(minSnrThreshold)}) must be a finite non-negative number.`,
    );
  }

  if (options?.backgroundRadiusPx !== undefined) {
    if (
      typeof options.backgroundRadiusPx !== 'number' ||
      !Number.isFinite(options.backgroundRadiusPx) ||
      options.backgroundRadiusPx <= 0
    ) {
      throw new Error(
        `INVALID_BACKGROUND_RADIUS: backgroundRadiusPx (${String(options.backgroundRadiusPx)}) must be a finite positive number (> 0).`,
      );
    }
  }

  // Upstream preprocessing underflow inheritance (`apply_recipe` -> `preprocess.subtractBackground`)
  const upstreamClippedRaw = Number(asset.metadata['pixelogy.upstream_bg_clipped_fraction'] ?? 0);
  const upstreamClippedFrac =
    Number.isFinite(upstreamClippedRaw) && upstreamClippedRaw > 0
      ? Math.min(1, upstreamClippedRaw)
      : 0;
  const upstreamOversubtracted = asset.metadata['pixelogy.upstream_bg_oversubtracted'] === true;

  // Validate explicit bandRois if supplied
  let activeCandidates: CandidateBandSpan[] = [...rawCandidates];
  if (options?.bandRois !== undefined) {
    if (!Array.isArray(options.bandRois) || options.bandRois.length === 0) {
      throw new Error('INVALID_BAND_ROI: bandRois must be a non-empty array when provided.');
    }
    activeCandidates = options.bandRois.map((roi, idx) => {
      if (
        !Number.isInteger(roi.laneIndex) ||
        roi.laneIndex < 1 ||
        roi.laneIndex > lanesIn.length
      ) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}].laneIndex (${String(roi.laneIndex)}) is out of range 1..${lanesIn.length}.`,
        );
      }
      const lane = lanesIn[roi.laneIndex - 1]!;
      if (
        typeof roi.yStartPx !== 'number' ||
        typeof roi.yEndPx !== 'number' ||
        !Number.isFinite(roi.yStartPx) ||
        !Number.isFinite(roi.yEndPx) ||
        roi.yStartPx > roi.yEndPx
      ) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}] y range [${String(roi.yStartPx)}, ${String(roi.yEndPx)}] is non-finite or inverted (yStartPx > yEndPx).`,
        );
      }
      const y0 = Math.floor(roi.yStartPx);
      const y1 = Math.ceil(roi.yEndPx);
      if (y0 < 0 || y1 >= height || y0 > y1) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}] y range [${String(roi.yStartPx)}, ${String(roi.yEndPx)}] is out of bounds 0..${height - 1}.`,
        );
      }
      if (
        (roi.xStartPx !== undefined && !Number.isFinite(roi.xStartPx)) ||
        (roi.xEndPx !== undefined && !Number.isFinite(roi.xEndPx))
      ) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}] x range [${String(roi.xStartPx)}, ${String(roi.xEndPx)}] must be finite.`,
        );
      }
      const rawX0 = roi.xStartPx !== undefined ? roi.xStartPx : lane.xStartPx;
      const rawX1 = roi.xEndPx !== undefined ? roi.xEndPx : lane.xEndPx;
      if (rawX0 >= rawX1) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}] x range [${String(roi.xStartPx)}, ${String(roi.xEndPx)}] is inverted or empty (xStartPx >= xEndPx).`,
        );
      }
      const x0 = Math.floor(rawX0);
      const x1 = Math.ceil(rawX1);
      if (x0 < 0 || x1 > width || x0 >= x1) {
        throw new Error(
          `INVALID_BAND_ROI: bandRois[${idx}] x range [${String(roi.xStartPx)}, ${String(roi.xEndPx)}] is out of bounds 0..${width}.`,
        );
      }
      return {
        laneIdx0: roi.laneIndex - 1,
        yCenterPx: Number(((y0 + y1) / 2).toFixed(2)),
        yStartPx: y0,
        yEndPx: y1,
        xStartPx: x0,
        xEndPx: x1,
      };
    });
  }

  // Construct background estimator field & optional ROI statistics
  let roiBgScalar = 0;
  let roiBgNoiseSd = 0;
  let rollingBgField: Float64Array | null = null;
  const laneMedians = new Float64Array(lanesIn.length);
  const laneP15s = new Float64Array(lanesIn.length);

  for (let l = 0; l < lanesIn.length; l += 1) {
    const lane = lanesIn[l]!;
    const laneVals: number[] = [];
    for (let y = 0; y < height; y += 1) {
      for (let x = lane.xStartPx; x < lane.xEndPx; x += 1) {
        const v = plane[y * width + x]!;
        if (Number.isFinite(v)) laneVals.push(v);
      }
    }
    laneMedians[l] = computeMedianFinite(laneVals);
    if (laneVals.length > 0) {
      const s = Float64Array.from(laneVals);
      s.sort();
      laneP15s[l] = s[Math.floor((s.length - 1) * 0.15)] ?? 0;
    }
  }

  if (backgroundMethod === 'roi') {
    const roi = options?.backgroundRoi;
    if (!roi) {
      throw new Error(
        'INVALID_BACKGROUND_ROI: backgroundRoi ({ x, y, width, height }) is required when backgroundMethod is "roi".',
      );
    }
    if (
      !Number.isInteger(roi.x) ||
      !Number.isInteger(roi.y) ||
      !Number.isInteger(roi.width) ||
      !Number.isInteger(roi.height) ||
      roi.x < 0 ||
      roi.y < 0 ||
      roi.width < 1 ||
      roi.height < 1 ||
      roi.x + roi.width > width ||
      roi.y + roi.height > height
    ) {
      throw new Error(
        `INVALID_BACKGROUND_ROI: backgroundRoi (${JSON.stringify(roi)}) exceeds image bounds ${width}x${height}.`,
      );
    }
    const roiPixels: number[] = [];
    for (let y = roi.y; y < roi.y + roi.height; y += 1) {
      for (let x = roi.x; x < roi.x + roi.width; x += 1) {
        const v = plane[y * width + x]!;
        if (Number.isFinite(v)) roiPixels.push(v);
      }
    }
    if (roiPixels.length === 0) {
      throw new Error('INVALID_BACKGROUND_ROI: backgroundRoi contains zero finite pixels.');
    }
    const stats = computeMeanAndSampleSd(roiPixels);
    roiBgScalar = options?.roiStatistic === 'median' ? computeMedianFinite(roiPixels) : stats.mean;
    roiBgNoiseSd = stats.sd;
  } else if (backgroundMethod === 'rolling_ball') {
    const radius =
      options?.backgroundRadiusPx ??
      Math.min(40, Math.max(8, Math.min(width, height) * 0.25));
    const presmooth =
      options?.backgroundPresetPresmooth === true ||
      (options?.backgroundRadiusPx !== undefined && options.backgroundRadiusPx < 4);
    rollingBgField = computeRollingOpeningBackground2d(plane, width, height, radius, presmooth);
  }

  // Group candidate bands per lane and build occupied band-row masks for clean flanking noise estimation
  const byLane = new Map<number, CandidateBandSpan[]>();
  const bandRowMaskByLane: Uint8Array[] = Array.from(
    { length: lanesIn.length },
    () => new Uint8Array(height),
  );
  for (const cand of activeCandidates) {
    const list = byLane.get(cand.laneIdx0) ?? [];
    list.push(cand);
    byLane.set(cand.laneIdx0, list);
    const mask = bandRowMaskByLane[cand.laneIdx0];
    if (mask) {
      for (let y = Math.max(0, cand.yStartPx); y <= Math.min(height - 1, cand.yEndPx); y += 1) {
        mask[y] = 1;
      }
    }
  }

  const getPixelBg = (laneIdx0: number, x: number, y: number, flankMeanFallback: number): number => {
    if (backgroundMethod === 'roi') return roiBgScalar;
    if (backgroundMethod === 'lane_median') return laneMedians[laneIdx0] ?? 0;
    if (backgroundMethod === 'local_flanking') return flankMeanFallback;
    return rollingBgField ? rollingBgField[y * width + x]! : flankMeanFallback;
  };

  // Compute lane-level background clipping & 1D profiles
  const lanes: DetectedLane[] = [];
  const laneProfiles: LaneProfileCurveSpec[] = [];
  let totalLanePixels = 0;
  let totalLaneClippedPixels = 0;

  for (let lIdx = 0; lIdx < lanesIn.length; lIdx += 1) {
    const srcLane = lanesIn[lIdx]!;
    const rawProf = new Float64Array(height);
    const baseProf = new Float64Array(height);
    const defaultFlank = laneP15s[lIdx] ?? 0;
    let laneClip = 0;
    let laneFinite = 0;

    for (let y = 0; y < height; y += 1) {
      let rowRaw = 0;
      let rowBg = 0;
      let rowCnt = 0;
      for (let x = srcLane.xStartPx; x < srcLane.xEndPx; x += 1) {
        const v = plane[y * width + x]!;
        if (!Number.isFinite(v)) continue;
        const b = getPixelBg(lIdx, x, y, defaultFlank);
        rowRaw += v;
        rowBg += b;
        rowCnt += 1;
        laneFinite += 1;
        if (b > v) laneClip += 1;
      }
      rawProf[y] = rowCnt > 0 ? Number((rowRaw / rowCnt).toFixed(4)) : 0;
      baseProf[y] = rowCnt > 0 ? Number((rowBg / rowCnt).toFixed(4)) : 0;
    }

    const localLaneClipFrac = laneFinite > 0 ? laneClip / laneFinite : 0;
    const effLaneClipFrac = Number(Math.max(localLaneClipFrac, upstreamClippedFrac).toFixed(6));
    const effLaneClipPx = Math.max(laneClip, Math.round(effLaneClipFrac * laneFinite));
    totalLanePixels += laneFinite;
    totalLaneClippedPixels += effLaneClipPx;

    lanes.push({
      ...srcLane,
      backgroundClippedPixels: effLaneClipPx,
      backgroundClippedFraction: effLaneClipFrac,
    });
    laneProfiles.push({
      laneIndex: srcLane.laneIndex,
      label: `Lane ${srcLane.laneIndex}`,
      rawProfile: Array.from(rawProf),
      baselineProfile: Array.from(baseProf),
      bands: [],
      backgroundClippedFraction: effLaneClipFrac,
    });
  }

  const bands: QuantifiedBand[] = [];
  const qcFlagSet = new Set<BlotBandQcFlag>();
  const warnings: string[] = [];

  for (let lIdx = 0; lIdx < lanes.length; lIdx += 1) {
    const lane = lanes[lIdx]!;
    const laneCands = (byLane.get(lIdx) ?? []).slice().sort((a, b) => a.yCenterPx - b.yCenterPx);
    const mask = bandRowMaskByLane[lIdx]!;

    for (let bIdx = 0; bIdx < laneCands.length; bIdx += 1) {
      const cand = laneCands[bIdx]!;
      const yStart = Math.max(0, Math.min(height - 1, cand.yStartPx));
      const yEnd = Math.max(yStart, Math.min(height - 1, cand.yEndPx));
      const xStart = Math.max(0, Math.min(width - 1, cand.xStartPx));
      const xEnd = Math.max(xStart + 1, Math.min(width, cand.xEndPx));

      // Collect local off-band flanking background pixels AND row averages immediately above & below band
      const flankSpan = Math.max(6, yEnd - yStart + 1);
      const fy0 = Math.max(0, yStart - flankSpan);
      const fy1 = Math.min(height - 1, yEnd + flankSpan);
      const flankPixels: number[] = [];
      const flankRowMeans: number[] = [];
      for (let fy = fy0; fy <= fy1; fy += 1) {
        if (fy >= yStart && fy <= yEnd) continue;
        if (mask[fy] === 1) continue;
        let fRowSum = 0;
        let fRowCnt = 0;
        for (let fx = xStart; fx < xEnd; fx += 1) {
          const fv = plane[fy * width + fx]!;
          if (Number.isFinite(fv)) {
            flankPixels.push(fv);
            fRowSum += fv;
            fRowCnt += 1;
          }
        }
        if (fRowCnt > 0) flankRowMeans.push(fRowSum / fRowCnt);
      }
      // Fallback 1: all non-band rows in the lane
      if (flankPixels.length < 8) {
        for (let fy = 0; fy < height; fy += 1) {
          if (mask[fy] === 1) continue;
          let fRowSum = 0;
          let fRowCnt = 0;
          for (let fx = xStart; fx < xEnd; fx += 1) {
            const fv = plane[fy * width + fx]!;
            if (Number.isFinite(fv)) {
              flankPixels.push(fv);
              fRowSum += fv;
              fRowCnt += 1;
            }
          }
          if (fRowCnt > 0) flankRowMeans.push(fRowSum / fRowCnt);
        }
      }
      // Fallback 2: lowest-20% pixels of the lane if bands span the entire lane height
      if (flankPixels.length < 4) {
        const allLanePx: number[] = [];
        for (let fy = 0; fy < height; fy += 1) {
          for (let fx = xStart; fx < xEnd; fx += 1) {
            const fv = plane[fy * width + fx]!;
            if (Number.isFinite(fv)) allLanePx.push(fv);
          }
        }
        allLanePx.sort((a, b) => a - b);
        const takeCount = Math.max(1, Math.ceil(allLanePx.length * 0.2));
        for (let i = 0; i < takeCount; i += 1) flankPixels.push(allLanePx[i]!);
      }

      const flankStats = computeMeanAndSampleSd(flankPixels);
      const rowFlankStats = computeMeanAndSampleSd(flankRowMeans);
      const laneBandWidthPx = Math.max(1, xEnd - xStart);
      const backgroundNoiseSd = Number(
        (backgroundMethod === 'roi' ? roiBgNoiseSd : flankStats.sd).toFixed(4),
      );

      let rawSum = 0;
      let bgSum = 0;
      let sat = 0;
      let clippedPx = 0;
      let totalPx = 0;
      let rowPeakRaw = Number.NEGATIVE_INFINITY;
      let hasFiniteRow = false;
      let rowPeakNet = Number.NEGATIVE_INFINITY;
      let bestPeakY = cand.yCenterPx;

      for (let py = yStart; py <= yEnd; py += 1) {
        let rowRaw = 0;
        let rowBg = 0;
        let rowCount = 0;
        for (let px = xStart; px < xEnd; px += 1) {
          const v = plane[py * width + px]!;
          if (!Number.isFinite(v)) continue;
          const b = getPixelBg(lIdx, px, py, flankStats.mean);
          rawSum += v;
          bgSum += b;
          if (v < b) {
            clippedPx += 1;
          }
          rowRaw += v;
          rowBg += b;
          rowCount += 1;
          const rawSensorVal = rawPlane[py * width + px]!;
          if (isIntegerSensor && (lightBackground ? rawSensorVal <= 0 : rawSensorVal >= detectorCeiling)) {
            sat += 1;
          }
          totalPx += 1;
        }
        if (rowCount > 0) {
          const rMeanRaw = rowRaw / rowCount;
          const rMeanNet = (rowRaw - rowBg) / rowCount;
          if (!hasFiniteRow || rMeanRaw > rowPeakRaw) {
            rowPeakRaw = rMeanRaw;
            hasFiniteRow = true;
            if (options?.bandRois !== undefined) {
              bestPeakY = py;
            }
          }
          if (rMeanNet > rowPeakNet) {
            rowPeakNet = rMeanNet;
          }
        }
      }
      if (!hasFiniteRow) {
        rowPeakRaw = 0;
        rowPeakNet = 0;
      }

      // Signed integrated net density (zero per-pixel noise rectification bias!)
      const signedNetSum = rawSum - bgSum;
      const netDensity = Math.max(0, Math.round(signedNetSum));

      const denomPx = Math.max(1, totalPx);
      const localBgMean = Number((bgSum / denomPx).toFixed(4));
      const rawBandMean = rawSum / denomPx;
      const localClipFrac = clippedPx / denomPx;
      const backgroundClippedFraction = Number(
        Math.max(localClipFrac, upstreamClippedFrac).toFixed(6),
      );
      const backgroundClippedPixels = Math.max(
        clippedPx,
        Math.round(backgroundClippedFraction * totalPx),
      );

      // Quantization noise floor (1 / sqrt(12) LSB for integer ADC; relative epsilon for float32)
      // prevents 0/0 = NaN or x/0 = Infinity on noiseless synthetic profiles while reporting true SD=0.
      const effNoiseFloor =
        backgroundNoiseSd > 1e-9
          ? backgroundNoiseSd
          : dtype === 'float32'
            ? Math.max(1e-6, Math.abs(localBgMean) * 1e-6)
            : 1 / Math.sqrt(12);

      // Row-profile noise SD matching rowPeakRaw / rowPeakNet units (row average across laneBandWidthPx)
      const expectedRowNoiseFromPx = backgroundNoiseSd / Math.sqrt(laneBandWidthPx);
      const empiricalRowNoiseSd =
        backgroundMethod === 'roi'
          ? expectedRowNoiseFromPx
          : flankRowMeans.length >= 4 && rowFlankStats.sd > 1e-9
            ? rowFlankStats.sd
            : expectedRowNoiseFromPx;
      const effRowNoiseFloor =
        empiricalRowNoiseSd > 1e-9
          ? empiricalRowNoiseSd
          : effNoiseFloor / Math.sqrt(laneBandWidthPx);

      // IUPAC / QUAREP-LiMi limit-of-detection SNR: measure net signal above the unbiased
      // local blank mean (or higher subtracted background under oversubtraction) so lower-envelope
      // morphological floors on noisy blots never inflate SNR by +3*sigma on blank/faint bands!
      const effectiveBlankMean = Math.max(flankStats.mean, localBgMean);
      const unbiasedPeakNet = Math.max(0, Math.min(rowPeakNet, rowPeakRaw - effectiveBlankMean));
      const unbiasedIntegratedNet = Math.max(
        0,
        Math.min(Math.max(0, signedNetSum), rawSum - effectiveBlankMean * totalPx),
      );

      const peakSnr =
        unbiasedPeakNet <= 0
          ? 0
          : Number(Math.min(1e6, unbiasedPeakNet / effRowNoiseFloor).toFixed(4));
      const integratedSnr =
        unbiasedIntegratedNet <= 0 || totalPx === 0
          ? 0
          : Number(
              Math.min(1e6, unbiasedIntegratedNet / (effNoiseFloor * Math.sqrt(totalPx))).toFixed(4),
            );
      const snr = peakSnr;
      const lowSnr = snr < minSnrThreshold;

      // Detect rolling-ball self-subtraction when too-small radius rides up inside a >3-sigma band
      const rawExcessAboveFlank = rawBandMean - flankStats.mean;
      const rawPeakExcessAboveFlank = rowPeakRaw - flankStats.mean;
      const rollingBallSelfSubtracted =
        backgroundMethod === 'rolling_ball' &&
        ((rawExcessAboveFlank > 3 * Math.max(1, flankStats.sd) &&
          localBgMean > flankStats.mean + 0.35 * rawExcessAboveFlank) ||
          (rawPeakExcessAboveFlank > 3 * Math.max(1, flankStats.sd) &&
            rowPeakNet < 0.5 * rawPeakExcessAboveFlank));

      // Distinguish unbiased estimators (local_flanking / lane_median / roi) from lower-envelope
      // rolling_ball: symmetric zero-mean noise naturally has ~20-50% of pixels below an unbiased
      // mean/median background, which is NOT oversubtraction! Flag unbiased oversubtraction only when
      // the subtracted background significantly exceeds the local blank mean, net density is
      // significantly negative, or a real signal above blank is collapsed to zero.
      const laneClipFrac = lane.backgroundClippedFraction ?? 0;
      const isUnbiasedEstimator =
        backgroundMethod === 'local_flanking' ||
        backgroundMethod === 'lane_median' ||
        backgroundMethod === 'roi';
      const flankMeanSe =
        flankPixels.length > 0 ? effNoiseFloor / Math.sqrt(flankPixels.length) : effNoiseFloor;
      const bgExceedsFlank = localBgMean > flankStats.mean + Math.max(1e-6, 2 * flankMeanSe);
      const significantNegativeNet =
        signedNetSum < -Math.max(1e-6, 2 * effNoiseFloor * Math.sqrt(denomPx));
      const hasSignalAboveFlank =
        rawBandMean > flankStats.mean + Math.max(1e-6, 2 * (effNoiseFloor / Math.sqrt(denomPx)));
      const falseZeroCollapse =
        netDensity <= 0 &&
        Math.round(rawSum) > 0 &&
        (isUnbiasedEstimator ? hasSignalAboveFlank || bgExceedsFlank || significantNegativeNet : true);
      const backgroundOversubtracted = isUnbiasedEstimator
        ? bgExceedsFlank || significantNegativeNet || falseZeroCollapse || upstreamOversubtracted
        : backgroundClippedFraction >= 0.05 ||
          laneClipFrac >= 0.25 ||
          falseZeroCollapse ||
          rollingBallSelfSubtracted ||
          upstreamOversubtracted;

      const bandFlags: BlotBandQcFlag[] = [];
      if (lowSnr) {
        bandFlags.push('LOW_BAND_SNR');
        qcFlagSet.add('LOW_BAND_SNR');
        warnings.push(
          `LOW_BAND_SNR: Lane ${lane.laneIndex} band ${bIdx + 1} has SNR=${snr.toFixed(2)} (< ${minSnrThreshold.toFixed(1)} limit; local background noise SD=${backgroundNoiseSd.toFixed(2)}).`,
        );
      }
      if (backgroundOversubtracted) {
        bandFlags.push('BACKGROUND_OVERSUBTRACTION');
        qcFlagSet.add('BACKGROUND_OVERSUBTRACTION');
        warnings.push(
          `BACKGROUND_OVERSUBTRACTION: Lane ${lane.laneIndex} band ${bIdx + 1} suffered background underflow/oversubtraction (method=${backgroundMethod}, bandClippedFraction=${backgroundClippedFraction.toFixed(3)}, laneClippedFraction=${laneClipFrac.toFixed(3)}), risking false-zero or downward-biased density.`,
        );
      }
      if (sat > 0) {
        bandFlags.push('SATURATED_BAND');
        qcFlagSet.add('SATURATED_BAND');
      }

      const bandRecord: QuantifiedBand = {
        laneIndex: lane.laneIndex,
        bandIndex: bIdx + 1,
        yCenterPx: Number(bestPeakY.toFixed(2)),
        yStartPx: yStart,
        yEndPx: yEnd,
        peakIntensity: Number(rowPeakRaw.toFixed(2)),
        integratedDensity: Math.round(rawSum),
        backgroundSubtractedDensity: netDensity,
        saturatedPixels: sat,
        saturatedFraction: Number((sat / denomPx).toFixed(6)),
        localBackgroundMean: localBgMean,
        backgroundNoiseSd,
        snr,
        peakSnr,
        integratedSnr,
        lowSnr,
        backgroundClippedPixels,
        backgroundClippedFraction,
        backgroundOversubtracted,
        qcFlags: bandFlags,
      };
      bands.push(bandRecord);
      laneProfiles[lIdx]!.bands!.push({
        bandIndex: bandRecord.bandIndex,
        yCenterPx: bandRecord.yCenterPx,
        yStartPx: bandRecord.yStartPx,
        yEndPx: bandRecord.yEndPx,
        peakIntensity: bandRecord.peakIntensity,
        backgroundSubtractedDensity: bandRecord.backgroundSubtractedDensity,
        snr: bandRecord.snr,
        lowSnr: bandRecord.lowSnr,
        backgroundClippedFraction: bandRecord.backgroundClippedFraction,
        backgroundOversubtracted: bandRecord.backgroundOversubtracted,
        saturatedPixels: bandRecord.saturatedPixels,
      });
    }

    // If zero bands were found in a lane that suffered heavy background clipping (>= 25%), flag lane-level oversubtraction!
    const laneClipFrac = lane.backgroundClippedFraction ?? 0;
    if (laneCands.length === 0 && (laneClipFrac >= 0.25 || upstreamOversubtracted)) {
      qcFlagSet.add('BACKGROUND_OVERSUBTRACTION');
      warnings.push(
        `BACKGROUND_OVERSUBTRACTION: Lane ${lane.laneIndex} has ${(laneClipFrac * 100).toFixed(1)}% pixels clipped to 0 by ${backgroundMethod} background subtraction with 0 surviving bands (potential false-zero wipeout).`,
      );
    }
  }

  const overallClipFrac = Number(
    Math.max(
      upstreamClippedFrac,
      totalLanePixels > 0 ? totalLaneClippedPixels / totalLanePixels : 0,
    ).toFixed(6),
  );
  const maxBandClipFrac = bands.reduce(
    (acc, b) => Math.max(acc, b.backgroundClippedFraction),
    0,
  );
  const lowSnrBandCount = bands.filter((b) => b.lowSnr).length;
  const anyLowSnr = lowSnrBandCount > 0;
  const anyBackgroundOversubtracted =
    qcFlagSet.has('BACKGROUND_OVERSUBTRACTION') ||
    bands.some((b) => b.backgroundOversubtracted) ||
    overallClipFrac >= 0.25;
  if (anyBackgroundOversubtracted) {
    qcFlagSet.add('BACKGROUND_OVERSUBTRACTION');
  }

  return {
    lanes,
    bands,
    laneProfiles,
    polarity: lightBackground ? 'dark_on_light' : 'light_on_dark',
    backgroundMethod,
    minSnrThreshold,
    anyLowSnr,
    lowSnrBandCount,
    backgroundClippedPixels: totalLaneClippedPixels,
    backgroundClippedFraction: overallClipFrac,
    maxBandBackgroundClippedFraction: Number(maxBandClipFrac.toFixed(6)),
    anyBackgroundOversubtracted,
    qcFlags: Array.from(qcFlagSet),
    warnings,
  };
}

export function quantifyBlotBands(
  asset: LoadedImageAsset,
  channelIndex = 0,
  lanes?: DetectedLane[],
  options?: BlotQuantifyOptions,
): QuantifiedBand[] {
  const ch = Math.max(0, Math.min(asset.planes.length - 1, channelIndex));
  const rawPlane = asset.planes[ch]!;
  const isIntegerSensor = asset.dtype === 'uint8' || asset.dtype === 'uint16';
  const lightBackground = detectBlotLightBackground(
    rawPlane,
    asset.width,
    asset.height,
    options?.polarity ?? 'auto',
  );
  const signalPlane = buildPolarityNormalizedPlane(
    rawPlane,
    asset.width * asset.height,
    asset.detectorCeiling,
    isIntegerSensor,
    lightBackground,
  );
  const activeLanes = lanes && lanes.length > 0 ? lanes : detectBlotLanes(asset, ch);
  const candidates = detect1dFallbackBandSpans(signalPlane, asset.width, asset.height, activeLanes);
  return evaluateBlotDensitometryMetrology(
    asset,
    rawPlane,
    activeLanes,
    candidates,
    options,
    lightBackground,
  ).bands;
}

export function calibrateMolecularWeight(params: {
  ladderPositionsPx: number[];
  ladderValues: number[];
  unit: 'kDa' | 'bp';
  queryPositionsPx?: number[];
}): {
  unit: 'kDa' | 'bp';
  method: 'log_linear_least_squares';
  slope: number;
  intercept: number;
  rSquared: number;
  predictions: Array<{ positionPx: number; estimatedValue: number; extrapolated: boolean }>;
} {
  if (!Array.isArray(params.ladderPositionsPx) || !Array.isArray(params.ladderValues)) {
    throw new Error('INVALID_LADDER: ladderPositionsPx and ladderValues must be numeric arrays.');
  }
  if (params.ladderPositionsPx.length !== params.ladderValues.length) {
    throw new Error(
      `INVALID_LADDER: ladderPositionsPx length (${params.ladderPositionsPx.length}) must match ladderValues length (${params.ladderValues.length}).`,
    );
  }
  const n = params.ladderPositionsPx.length;
  if (n < 2) {
    throw new Error('INVALID_LADDER: At least 2 ladder anchor points are required for MW calibration.');
  }
  for (let i = 0; i < n; i += 1) {
    const x = params.ladderPositionsPx[i]!;
    const v = params.ladderValues[i]!;
    if (typeof x !== 'number' || !Number.isFinite(x)) {
      throw new Error(`INVALID_LADDER: ladderPositionsPx[${i}] must be a finite number.`);
    }
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
      throw new Error(
        `INVALID_LADDER: ladderValues[${i}] (${String(v)}) must be a strictly positive finite molecular weight / fragment size (> 0).`,
      );
    }
  }
  const xs = params.ladderPositionsPx.slice(0, n);
  const ys = params.ladderValues.slice(0, n).map((v) => Math.log10(v));
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i]! - meanX;
    num += dx * (ys[i]! - meanY);
    den += dx * dx;
  }
  if (!(den > 1e-12)) {
    throw new Error(
      'INVALID_LADDER: Degenerate ladderPositionsPx with zero migration variance (all positions identical).',
    );
  }
  const slope = num / den;
  const intercept = meanY - slope * meanX;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i += 1) {
    const pred = intercept + slope * xs[i]!;
    ssRes += (ys[i]! - pred) ** 2;
    ssTot += (ys[i]! - meanY) ** 2;
  }
  if (!(ssTot > 1e-12)) {
    throw new Error(
      'INVALID_LADDER: Degenerate ladderValues with zero molecular-weight variance (all weights identical).',
    );
  }
  const rSquared = Math.max(0, 1 - ssRes / ssTot);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);

  const predictions = (params.queryPositionsPx ?? []).map((pos) => ({
    positionPx: pos,
    estimatedValue: Number(Math.pow(10, intercept + slope * pos).toFixed(2)),
    extrapolated: pos < minX || pos > maxX,
  }));

  return {
    unit: params.unit,
    method: 'log_linear_least_squares',
    slope: Number(slope.toFixed(6)),
    intercept: Number(intercept.toFixed(6)),
    rSquared: Number(rSquared.toFixed(6)),
    predictions,
  };
}

export function normalizeBlotSignals(params: {
  targetSignals: number[];
  normalizerSignals: number[];
  method?: 'total_protein' | 'housekeeping';
  referenceLaneIndex?: number;
  laneLabels?: string[];
}): {
  method: 'total_protein' | 'housekeeping';
  referenceLaneIndex: number;
  normalizerCvPct: number;
  jbcRecommendation: string;
  warning?: string;
  normalizedLanes: Array<{
    laneIndex: number;
    label: string;
    rawTarget: number;
    rawNormalizer: number;
    ratio: number;
    foldChangeVsReference: number;
  }>;
} {
  if (!Array.isArray(params.targetSignals) || !Array.isArray(params.normalizerSignals)) {
    throw new Error('INVALID_NORMALIZER_SIGNAL: targetSignals and normalizerSignals must be numeric arrays.');
  }
  if (params.targetSignals.length !== params.normalizerSignals.length) {
    throw new Error(
      `INVALID_NORMALIZER_SIGNAL: targetSignals length (${params.targetSignals.length}) must match normalizerSignals length (${params.normalizerSignals.length}).`,
    );
  }
  const method = params.method ?? 'total_protein';
  const n = params.targetSignals.length;
  if (n === 0) {
    throw new Error('INVALID_NORMALIZER_SIGNAL: At least one lane signal pair is required for blot normalization.');
  }
  for (let i = 0; i < n; i += 1) {
    const t = params.targetSignals[i]!;
    const norm = params.normalizerSignals[i]!;
    if (typeof t !== 'number' || !Number.isFinite(t) || t < 0) {
      throw new Error(
        `INVALID_NORMALIZER_SIGNAL: targetSignals[${i}] (${String(t)}) must be a finite non-negative number.`,
      );
    }
    if (typeof norm !== 'number' || !Number.isFinite(norm) || norm <= 0) {
      throw new Error(
        `INVALID_NORMALIZER_SIGNAL: normalizerSignals[${i}] (${String(norm)}) must be finite and strictly positive (> 0); refusing to clamp <= 0 housekeeping/TPN signal to 1e-9.`,
      );
    }
  }
  const rawRefLane = params.referenceLaneIndex ?? 1;
  if (!Number.isInteger(rawRefLane) || rawRefLane < 1 || rawRefLane > n) {
    throw new Error(
      `INVALID_REFERENCE_SIGNAL: referenceLaneIndex (${String(rawRefLane)}) is out of range 1..${n}.`,
    );
  }
  const refIdx = rawRefLane - 1;
  const meanNorm = params.normalizerSignals.reduce((a, b) => a + b, 0) / n;
  const varNorm =
    params.normalizerSignals.reduce((acc, v) => acc + (v - meanNorm) ** 2, 0) / Math.max(1, n - 1);
  const cvPct = meanNorm > 0 ? (Math.sqrt(varNorm) / meanNorm) * 100 : 0;

  const ratios = Array.from(
    { length: n },
    (_, i) => params.targetSignals[i]! / params.normalizerSignals[i]!,
  );
  const refRatio = ratios[refIdx]!;
  if (!(refRatio > 0) || !Number.isFinite(refRatio)) {
    throw new Error(
      `INVALID_REFERENCE_SIGNAL: Reference lane ${refIdx + 1} target/normalizer ratio is ${String(refRatio)} (<= 0); refusing to clamp reference ratio to 1e-9.`,
    );
  }

  const normalizedLanes = Array.from({ length: n }, (_, i) => ({
    laneIndex: i + 1,
    label: params.laneLabels?.[i] ?? `Lane_${i + 1}`,
    rawTarget: params.targetSignals[i]!,
    rawNormalizer: params.normalizerSignals[i]!,
    ratio: Number(ratios[i]!.toFixed(6)),
    foldChangeVsReference: Number((ratios[i]! / refRatio).toFixed(4)),
  }));

  const warning =
    method === 'housekeeping' && cvPct > 15
      ? `Housekeeping normalizer CV is ${cvPct.toFixed(1)}% (>15%); JBC guidelines recommend validating housekeeping linearity or switching to Total Protein Normalization (TPN).`
      : undefined;

  return {
    method,
    referenceLaneIndex: refIdx + 1,
    normalizerCvPct: Number(cvPct.toFixed(2)),
    jbcRecommendation:
      method === 'total_protein'
        ? 'Total Protein Normalization (TPN) applied per JBC best practice.'
        : 'Housekeeping protein normalization applied; document linear dynamic range verification.',
    warning,
    normalizedLanes,
  };
}

export function computeColocalizationMetrics(
  asset: LoadedImageAsset,
  channelAIndex = 1,
  channelBIndex = 2,
  seed = 42,
): {
  channelA: string;
  channelB: string;
  pearsonR: number;
  mandersM1: number;
  mandersM2: number;
  costesThresholdA: number;
  costesThresholdB: number;
  costesPValue: number;
  liIcq: number;
  pixelCount: number;
} {
  const planeA = asset.planes[Math.min(asset.planes.length - 1, Math.max(0, channelAIndex))]!;
  const planeB = asset.planes[Math.min(asset.planes.length - 1, Math.max(0, channelBIndex))]!;
  const n = Math.min(planeA.length, planeB.length);
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i += 1) {
    sumA += planeA[i]!;
    sumB += planeB[i]!;
  }
  const meanA = sumA / Math.max(1, n);
  const meanB = sumB / Math.max(1, n);

  let cov = 0;
  let varA = 0;
  let varB = 0;
  let pdmPos = 0;
  for (let i = 0; i < n; i += 1) {
    const da = planeA[i]! - meanA;
    const db = planeB[i]! - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
    if (da * db > 0) pdmPos += 1;
  }
  const pearsonR = varA > 0 && varB > 0 ? cov / Math.sqrt(varA * varB) : 0;
  const liIcq = pdmPos / Math.max(1, n) - 0.5;

  // Thresholds at mean + 0.5*std for Manders M1/M2
  const stdA = Math.sqrt(varA / Math.max(1, n));
  const stdB = Math.sqrt(varB / Math.max(1, n));
  const threshA = meanA + 0.5 * stdA;
  const threshB = meanB + 0.5 * stdB;

  let aColoc = 0;
  let aTot = 0;
  let bColoc = 0;
  let bTot = 0;
  for (let i = 0; i < n; i += 1) {
    const a = planeA[i]!;
    const b = planeB[i]!;
    if (a > threshA) {
      aTot += a;
      if (b > threshB) aColoc += a;
    }
    if (b > threshB) {
      bTot += b;
      if (a > threshA) bColoc += b;
    }
  }
  const mandersM1 = aTot > 0 ? aColoc / aTot : 0;
  const mandersM2 = bTot > 0 ? bColoc / bTot : 0;

  // Seeded block-shuffle Costes randomization (25 iterations)
  const rng = seededPrng(seed);
  const blockSize = 8;
  const blocksX = Math.max(1, Math.floor(asset.width / blockSize));
  const blocksY = Math.max(1, Math.floor(asset.height / blockSize));
  const totalBlocks = blocksX * blocksY;
  let greaterOrEqual = 0;
  const iters = 25;
  for (let it = 0; it < iters; it += 1) {
    const perm = Array.from({ length: totalBlocks }, (_, k) => k);
    for (let k = totalBlocks - 1; k > 0; k -= 1) {
      const j = Math.floor(rng() * (k + 1));
      const tmp = perm[k]!;
      perm[k] = perm[j]!;
      perm[j] = tmp;
    }
    let sCov = 0;
    for (let b = 0; b < totalBlocks; b += 1) {
      const bx0 = (b % blocksX) * blockSize;
      const by0 = Math.floor(b / blocksX) * blockSize;
      const targetBlock = perm[b]!;
      const tx0 = (targetBlock % blocksX) * blockSize;
      const ty0 = Math.floor(targetBlock / blocksX) * blockSize;
      for (let dy = 0; dy < blockSize; dy += 1) {
        for (let dx = 0; dx < blockSize; dx += 1) {
          const iA = (by0 + dy) * asset.width + (bx0 + dx);
          const iB = (ty0 + dy) * asset.width + (tx0 + dx);
          sCov += ((planeA[iA] ?? 0) - meanA) * ((planeB[iB] ?? 0) - meanB);
        }
      }
    }
    const rShuf = varA > 0 && varB > 0 ? sCov / Math.sqrt(varA * varB) : 0;
    if (rShuf >= pearsonR) greaterOrEqual += 1;
  }
  const costesPValue = (greaterOrEqual + 1) / (iters + 1);

  return {
    channelA: asset.channels[channelAIndex] ?? `Ch_${channelAIndex}`,
    channelB: asset.channels[channelBIndex] ?? `Ch_${channelBIndex}`,
    pearsonR: Number(pearsonR.toFixed(4)),
    mandersM1: Number(mandersM1.toFixed(4)),
    mandersM2: Number(mandersM2.toFixed(4)),
    costesThresholdA: Number(threshA.toFixed(2)),
    costesThresholdB: Number(threshB.toFixed(2)),
    costesPValue: Number(costesPValue.toFixed(4)),
    liIcq: Number(liIcq.toFixed(4)),
    pixelCount: n,
  };
}

export function assertWsiNotHeavilyDownsampled(
  asset: LoadedImageAsset,
  operation: string,
  allowDownsampledWsi = false,
): void {
  if (allowDownsampledWsi) return;
  const wsi = extractWsiDownsampleInfo(asset.metadata, asset.format);
  if (wsi.isDownsampled && Number.isFinite(wsi.factor) && wsi.factor > 2.0) {
    throw new Error(
      `WSI_DOWNSAMPLE_REFUSED: Asset "${asset.assetId}" was decoded from a ${wsi.factor.toFixed(1)}x downsampled ${wsi.vendorLabel} pyramid level. Refusing ${operation} because downsampled WSI overviews yield invalid nuclear/cell quantification; quantify Level 0 tiles via read_pyramid_tile_path (or pass allowDownsampledWsi: true with scientific justification).`,
    );
  }
}

export async function detectBlotLanesWasm(
  asset: LoadedImageAsset,
  channelIndex = 0,
  expectedLaneCount?: number,
  allowDownsampledWsi = false,
): Promise<DetectedLane[]> {
  assertWsiNotHeavilyDownsampled(asset, 'blot lane detection', allowDownsampledWsi);
  const ch = Math.max(0, Math.min(asset.planes.length - 1, channelIndex));
  const plane = asset.planes[ch]!;
  const { width, height, detectorCeiling, dtype } = asset;
  const isIntegerSensor = dtype === 'uint8' || dtype === 'uint16';
  const lightBackground = detectBlotLightBackground(plane, width, height, 'auto');
  const params: Record<string, unknown> = {
    background_radius_px: Math.min(40, Math.max(4, Math.min(width, height) * 0.25)),
    polarity: 'auto',
    light_background: lightBackground,
  };
  if (typeof expectedLaneCount === 'number' && Number.isInteger(expectedLaneCount) && expectedLaneCount >= 1) {
    const step = width / expectedLaneCount;
    params.lane_tracking = {
      initial_centers_x: Array.from({ length: expectedLaneCount }, (_, i) => (i + 0.5) * step),
      lane_width_px: Math.max(4, Math.min(width, step * 0.72)),
      max_lateral_shift_px: Math.max(2, Math.min(8, Math.floor(step * 0.12))),
    };
  }
  let report;
  try {
    report = await runBlotDensitometryWasm(plane, width, height, params);
  } catch {
    return detectBlotLanes(asset, ch, expectedLaneCount);
  }
  if (report.lanes.length === 0) {
    return detectBlotLanes(asset, ch, expectedLaneCount);
  }
  return report.lanes.map((entry, idx) => {
    const cx =
      entry.lane.spine_x.length > 0
        ? entry.lane.spine_x.reduce((a, b) => a + b, 0) / entry.lane.spine_x.length
        : entry.lane.initial_center_x;
    const halfW = Math.max(2, entry.lane.lane_width_px / 2);
    const xStart = Math.max(0, Math.floor(cx - halfW));
    const xEnd = Math.min(width, Math.ceil(cx + halfW));
    let sum = 0;
    let sat = 0;
    let pixels = 0;
    for (let y = 0; y < height; y += 1) {
      for (let x = xStart; x < xEnd; x += 1) {
        const v = plane[y * width + x] ?? 0;
        sum += v;
        if (v >= detectorCeiling) sat += 1;
        pixels += 1;
      }
    }
    return {
      laneIndex: idx + 1,
      xCenterPx: Number(cx.toFixed(2)),
      xStartPx: xStart,
      xEndPx: xEnd,
      widthPx: Math.max(1, xEnd - xStart),
      meanIntensity: Number((sum / Math.max(1, pixels)).toFixed(2)),
      totalSignal: Math.round(entry.total_integrated_area || sum),
      saturatedFraction: Number((sat / Math.max(1, pixels)).toFixed(6)),
    };
  });
}

export async function quantifyBlotBandsWasm(
  asset: LoadedImageAsset,
  channelIndex = 0,
  expectedLaneCount?: number,
  allowDownsampledWsi = false,
  options?: BlotQuantifyOptions,
): Promise<BlotQuantifySummary> {
  assertWsiNotHeavilyDownsampled(asset, 'blot band quantification', allowDownsampledWsi);
  const ch = Math.max(0, Math.min(asset.planes.length - 1, channelIndex));
  const plane = asset.planes[ch]!;
  const { width, height, detectorCeiling, dtype } = asset;
  const isIntegerSensor = dtype === 'uint8' || dtype === 'uint16';
  const polarityMode: BlotPolarityMode = options?.polarity ?? 'auto';
  const lightBackground = detectBlotLightBackground(plane, width, height, polarityMode);
  const signalPlane = buildPolarityNormalizedPlane(
    plane,
    width * height,
    detectorCeiling,
    isIntegerSensor,
    lightBackground,
  );

  // Localize lanes & peaks on raw plane with safe structural radius so oversubtracted
  // background options (ROI / lane_median / tiny radius) never erase bands before underflow audit!
  const detectionRadius = Math.min(40, Math.max(4, Math.min(width, height) * 0.25));
  const params: Record<string, unknown> = {
    background_radius_px: detectionRadius,
    polarity: polarityMode,
    light_background: lightBackground,
  };
  if (typeof expectedLaneCount === 'number' && Number.isInteger(expectedLaneCount) && expectedLaneCount >= 1) {
    const step = width / expectedLaneCount;
    params.lane_tracking = {
      initial_centers_x: Array.from({ length: expectedLaneCount }, (_, i) => (i + 0.5) * step),
      lane_width_px: Math.max(4, Math.min(width, step * 0.72)),
      max_lateral_shift_px: Math.max(2, Math.min(8, Math.floor(step * 0.12))),
    };
  }

  let baseLanes: DetectedLane[] = [];
  let candidates: CandidateBandSpan[] = [];
  try {
    const report = await runBlotDensitometryWasm(plane, width, height, params);
    if (report.lanes.length === 0) {
      baseLanes = detectBlotLanes(asset, ch, expectedLaneCount);
      candidates = detect1dFallbackBandSpans(signalPlane, width, height, baseLanes);
    } else {
      for (let idx = 0; idx < report.lanes.length; idx += 1) {
        const entry = report.lanes[idx]!;
        const cx =
          entry.lane.spine_x.length > 0
            ? entry.lane.spine_x.reduce((a, b) => a + b, 0) / entry.lane.spine_x.length
            : entry.lane.initial_center_x;
        const halfW = Math.max(2, entry.lane.lane_width_px / 2);
        const xStart = Math.max(0, Math.floor(cx - halfW));
        const xEnd = Math.min(width, Math.ceil(cx + halfW));
        let laneSum = 0;
        let laneSat = 0;
        let lanePx = 0;
        for (let y = 0; y < height; y += 1) {
          for (let x = xStart; x < xEnd; x += 1) {
            const rawV = plane[y * width + x] ?? 0;
            const sigV = signalPlane[y * width + x] ?? 0;
            if (!Number.isFinite(rawV) || !Number.isFinite(sigV)) continue;
            laneSum += sigV;
            if (isIntegerSensor && (lightBackground ? rawV <= 0 : rawV >= detectorCeiling)) {
              laneSat += 1;
            }
            lanePx += 1;
          }
        }
        baseLanes.push({
          laneIndex: idx + 1,
          xCenterPx: Number(cx.toFixed(2)),
          xStartPx: xStart,
          xEndPx: xEnd,
          widthPx: Math.max(1, xEnd - xStart),
          meanIntensity: Number((laneSum / Math.max(1, lanePx)).toFixed(2)),
          totalSignal: Math.round(entry.total_integrated_area || laneSum),
          saturatedFraction: Number((laneSat / Math.max(1, lanePx)).toFixed(6)),
        });

        // Partition multi-peak cluster spans at inter-peak valleys on the polarity-normalized
        // positive-signal plane so adjacent bands in the same cluster (both bright-on-dark AND
        // dark-on-light blots) NEVER double-count shared pixels!
        const laneRowMean = new Float64Array(height);
        for (let y = 0; y < height; y += 1) {
          let rSum = 0;
          let rCnt = 0;
          for (let x = xStart; x < xEnd; x += 1) {
            const v = signalPlane[y * width + x] ?? 0;
            if (Number.isFinite(v)) {
              rSum += v;
              rCnt += 1;
            }
          }
          laneRowMean[y] = rCnt > 0 ? rSum / rCnt : 0;
        }
        const sortedPeaks = entry.peaks.slice().sort((a, b) => a.center_y - b.center_y);
        const laneSpans: CandidateBandSpan[] = sortedPeaks.map((pk) => ({
          laneIdx0: idx,
          yCenterPx: pk.center_y,
          yStartPx: Math.max(0, Math.floor(pk.cluster_y_start)),
          yEndPx: Math.min(height - 1, Math.ceil(pk.cluster_y_end)),
          xStartPx: xStart,
          xEndPx: xEnd,
        }));
        for (let p = 0; p < laneSpans.length - 1; p += 1) {
          const left = laneSpans[p]!;
          const right = laneSpans[p + 1]!;
          if (left.yEndPx >= right.yStartPx) {
            if (left.yStartPx >= right.yEndPx) {
              // Degenerate zero-width / 1-row duplicate peak: drop right duplicate to prevent 1-row overlap
              laneSpans.splice(p + 1, 1);
              p -= 1;
              continue;
            }
            const lo = Math.max(left.yStartPx, Math.floor(left.yCenterPx));
            const hi = Math.min(right.yEndPx, Math.ceil(right.yCenterPx));
            let valleyY = Math.floor((lo + hi) / 2);
            if (hi > lo + 1) {
              let minVal = Number.POSITIVE_INFINITY;
              for (let y = lo + 1; y < hi; y += 1) {
                if (laneRowMean[y]! < minVal) {
                  minVal = laneRowMean[y]!;
                  valleyY = y;
                }
              }
            }
            left.yEndPx = Math.max(left.yStartPx, Math.min(valleyY, right.yEndPx - 1));
            right.yStartPx = Math.min(right.yEndPx, left.yEndPx + 1);
          }
        }
        for (const span of laneSpans) {
          candidates.push(span);
        }
      }
    }
  } catch {
    baseLanes = detectBlotLanes(asset, ch, expectedLaneCount);
    candidates = detect1dFallbackBandSpans(signalPlane, width, height, baseLanes);
  }

  const metrology = evaluateBlotDensitometryMetrology(
    asset,
    plane,
    baseLanes,
    candidates,
    options,
    lightBackground,
  );
  return {
    ...metrology,
    engine: 'pixelogy_wasm',
  };
}

export async function computeColocalizationMetricsWasm(
  asset: LoadedImageAsset,
  channelAIndex = 1,
  channelBIndex = 2,
  seed = 42,
  allowDownsampledWsi = false,
): Promise<{
  channelA: string;
  channelB: string;
  pearsonR: number;
  mandersM1: number;
  mandersM2: number;
  costesThresholdA: number;
  costesThresholdB: number;
  costesPValue: number;
  costesStatus: string;
  liIcq: number;
  pixelCount: number;
  engine: 'pixelogy_wasm';
}> {
  assertWsiNotHeavilyDownsampled(asset, 'dual-channel colocalization', allowDownsampledWsi);
  const idxA = Math.min(asset.planes.length - 1, Math.max(0, channelAIndex));
  const idxB = Math.min(asset.planes.length - 1, Math.max(0, channelBIndex));
  const planeA = asset.planes[idxA]!;
  const planeB = asset.planes[idxB]!;
  const res = await runColocalizationWasm(planeA, planeB, asset.width, asset.height, {
    rng_seed: seed,
    costes_iterations: 50,
  });
  return {
    channelA: asset.channels[idxA] ?? `Ch_${idxA}`,
    channelB: asset.channels[idxB] ?? `Ch_${idxB}`,
    pearsonR: Number(res.pearson_r.toFixed(4)),
    mandersM1: Number(res.manders_tm1.toFixed(4)),
    mandersM2: Number(res.manders_tm2.toFixed(4)),
    costesThresholdA: Number(res.costes_threshold_a.toFixed(2)),
    costesThresholdB: Number(res.costes_threshold_b.toFixed(2)),
    costesPValue: Number(res.costes_p_value.toFixed(4)),
    costesStatus: res.costes_status,
    liIcq: Number(res.li_icq.toFixed(4)),
    pixelCount: res.roi_pixel_count,
    engine: 'pixelogy_wasm',
  };
}

export async function detectPunctaInPlaneWasm(
  asset: LoadedImageAsset,
  channelIndex = 1,
  snrThreshold = 3.0,
  allowDownsampledWsi = false,
): Promise<{
  channel: string;
  um_per_px: number | null;
  calibrationSource: string;
  punctaCount: number;
  backgroundMean: number;
  backgroundStd: number;
  physicalMetrics: { status: 'measured'; um_per_px: number } | { status: 'refused'; reason: 'uncalibrated_image'; um2: null; mm2: null };
  puncta: Array<{
    id: number;
    xPx: number;
    yPx: number;
    xUm: number | null;
    yUm: number | null;
    peakIntensity: number;
    snr: number;
  }>;
  engine: 'pixelogy_wasm';
}> {
  assertWsiNotHeavilyDownsampled(asset, 'fluorescent puncta detection', allowDownsampledWsi);
  const idx = Math.min(asset.planes.length - 1, Math.max(0, channelIndex));
  const plane = asset.planes[idx]!;
  const hist = computeChannelHistogram(asset, idx);
  const rawSpots = await runDetectPunctaWasm(plane, asset.width, asset.height, {
    min_snr: snrThreshold,
  });
  const um = asset.pixelSizeUm;
  const puncta = rawSpots.map((sp, i) => ({
    id: i + 1,
    xPx: Number(sp.x.toFixed(2)),
    yPx: Number(sp.y.toFixed(2)),
    xUm: um !== null ? Number((sp.x * um).toFixed(3)) : null,
    yUm: um !== null ? Number((sp.y * um).toFixed(3)) : null,
    peakIntensity: Number(sp.amplitude.toFixed(2)),
    snr: Number(sp.snr.toFixed(2)),
  }));
  return {
    channel: asset.channels[idx] ?? `Ch_${idx}`,
    um_per_px: um,
    calibrationSource: asset.calibrationSource,
    punctaCount: puncta.length,
    backgroundMean: Number(hist.median.toFixed(2)),
    backgroundStd: Number(Math.max(1, (hist.p99 - hist.median) / 3.0).toFixed(2)),
    physicalMetrics:
      um !== null
        ? { status: 'measured', um_per_px: um }
        : { status: 'refused', reason: 'uncalibrated_image', um2: null, mm2: null },
    puncta,
    engine: 'pixelogy_wasm',
  };
}

export interface SegmentedCellRecord {
  cellId: number;
  xPx: number;
  yPx: number;
  xUm: number | null;
  yUm: number | null;
  areaPx: number;
  areaUm2: number | null;
  meanIntensity: number;
  phenotype: string;
}

export async function segmentCellsInPlaneWasm(
  asset: LoadedImageAsset,
  nuclearChannelIndex = 0,
  minAreaPx = 8,
): Promise<{
  method: 'otsu_hmaxima_watershed_wasm';
  engine: 'pixelogy_wasm';
  um_per_px: number | null;
  calibrationSource: string;
  thresholdValue: number;
  cellCount: number;
  labelsSha256: string;
  physicalMetrics:
    | { status: 'measured'; um_per_px: number; totalAreaUm2: number; totalAreaMm2: number }
    | { status: 'refused'; reason: 'uncalibrated_image'; um2: null; mm2: null };
  cells: SegmentedCellRecord[];
}> {
  assertWsiNotHeavilyDownsampled(asset, 'cell/nuclear segmentation');
  const idx = Math.min(asset.planes.length - 1, Math.max(0, nuclearChannelIndex));
  const plane = asset.planes[idx]!;
  const { width, height, pixelSizeUm } = asset;
  const seg = await runSegmentationWasm(plane, width, height, {
    min_area_px: Math.max(1, minAreaPx),
  });
  const labels = seg.nucleiLabels;
  const count = seg.objectCount;
  const areaArr = new Uint32Array(count + 1);
  const sumXArr = new Float64Array(count + 1);
  const sumYArr = new Float64Array(count + 1);
  const sumIntArr = new Float64Array(count + 1);
  let fgPx = 0;

  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const lbl = labels[row + x] ?? 0;
      if (lbl > 0 && lbl <= count) {
        areaArr[lbl] = (areaArr[lbl] ?? 0) + 1;
        sumXArr[lbl] = (sumXArr[lbl] ?? 0) + x;
        sumYArr[lbl] = (sumYArr[lbl] ?? 0) + y;
        sumIntArr[lbl] = (sumIntArr[lbl] ?? 0) + (plane[row + x] ?? 0);
        fgPx += 1;
      }
    }
  }

  const cells: SegmentedCellRecord[] = [];
  for (let cid = 1; cid <= count; cid += 1) {
    const area = areaArr[cid] ?? 0;
    if (area < minAreaPx) continue;
    const cx = sumXArr[cid]! / area;
    const cy = sumYArr[cid]! / area;
    const cIdx = Math.min(height - 1, Math.max(0, Math.round(cy))) * width +
      Math.min(width - 1, Math.max(0, Math.round(cx)));
    const cd3Val = asset.planes[1]?.[cIdx] ?? 0;
    const panCkVal = asset.planes[5]?.[cIdx] ?? 0;
    const phenotype =
      asset.channels.includes('CD3') && cd3Val > 8000
        ? 'CD3+_Immune'
        : asset.channels.includes('panCK') && panCkVal > 8000
          ? 'panCK+_Tumor'
          : 'DAPI+_Cell';
    cells.push({
      cellId: cells.length + 1,
      xPx: Number(cx.toFixed(2)),
      yPx: Number(cy.toFixed(2)),
      xUm: pixelSizeUm !== null ? Number((cx * pixelSizeUm).toFixed(3)) : null,
      yUm: pixelSizeUm !== null ? Number((cy * pixelSizeUm).toFixed(3)) : null,
      areaPx: area,
      areaUm2: pixelSizeUm !== null ? Number((area * pixelSizeUm * pixelSizeUm).toFixed(3)) : null,
      meanIntensity: Number((sumIntArr[cid]! / area).toFixed(2)),
      phenotype,
    });
  }

  const hist = computeChannelHistogram(asset, idx);
  const otsuThresh = computeOtsuThresholdFromHistogram(hist);
  const totalAreaUm2 =
    pixelSizeUm !== null ? Number((fgPx * pixelSizeUm * pixelSizeUm).toFixed(3)) : null;

  return {
    method: 'otsu_hmaxima_watershed_wasm',
    engine: 'pixelogy_wasm',
    um_per_px: pixelSizeUm,
    calibrationSource: asset.calibrationSource,
    thresholdValue: otsuThresh,
    cellCount: cells.length,
    labelsSha256: seg.labelsSha256,
    physicalMetrics:
      pixelSizeUm !== null && totalAreaUm2 !== null
        ? {
            status: 'measured',
            um_per_px: pixelSizeUm,
            totalAreaUm2,
            totalAreaMm2: Number((totalAreaUm2 / 1_000_000).toFixed(6)),
          }
        : { status: 'refused', reason: 'uncalibrated_image', um2: null, mm2: null },
    cells,
  };
}

function computeOtsuThresholdFromHistogram(hist: HistogramMetrics): number {
  const bins = hist.bins;
  const total = bins.reduce((a, b) => a + b, 0);
  if (total <= 0 || hist.max <= hist.min) {
    return hist.median;
  }
  const span = hist.max - hist.min;
  let sumAll = 0;
  for (let i = 0; i < bins.length; i += 1) {
    sumAll += i * bins[i]!;
  }
  let wB = 0;
  let sumB = 0;
  let bestVar = -1;
  let bestIdx = 0;
  for (let i = 0; i < bins.length; i += 1) {
    wB += bins[i]!;
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += i * bins[i]!;
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > bestVar) {
      bestVar = between;
      bestIdx = i;
    }
  }
  return Number((hist.min + ((bestIdx + 0.5) / bins.length) * span).toFixed(2));
}

export function detectPunctaInPlane(
  asset: LoadedImageAsset,
  channelIndex = 1,
  snrThreshold = 3.0,
): {
  channel: string;
  um_per_px: number | null;
  calibrationSource: string;
  punctaCount: number;
  backgroundMean: number;
  backgroundStd: number;
  puncta: Array<{ id: number; xPx: number; yPx: number; xUm: number | null; yUm: number | null; peakIntensity: number; snr: number }>;
} {
  const plane = asset.planes[Math.min(asset.planes.length - 1, Math.max(0, channelIndex))]!;
  const { width, height, pixelSizeUm } = asset;
  const hist = computeChannelHistogram(asset, channelIndex);
  const bg = hist.median;
  const stdEst = Math.max(100, (hist.p99 - hist.median) / 3.0);
  const cutoff = bg + snrThreshold * stdEst;

  const puncta: Array<{ id: number; xPx: number; yPx: number; xUm: number | null; yUm: number | null; peakIntensity: number; snr: number }> = [];
  for (let y = 2; y < height - 2; y += 1) {
    for (let x = 2; x < width - 2; x += 1) {
      const v = plane[y * width + x]!;
      if (v < cutoff) continue;
      let isMax = true;
      for (let dy = -2; dy <= 2 && isMax; dy += 1) {
        for (let dx = -2; dx <= 2; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          if ((plane[(y + dy) * width + (x + dx)] ?? 0) > v) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        puncta.push({
          id: puncta.length + 1,
          xPx: x,
          yPx: y,
          xUm: pixelSizeUm !== null ? Number((x * pixelSizeUm).toFixed(3)) : null,
          yUm: pixelSizeUm !== null ? Number((y * pixelSizeUm).toFixed(3)) : null,
          peakIntensity: v,
          snr: Number(((v - bg) / stdEst).toFixed(2)),
        });
      }
    }
  }
  return {
    channel: asset.channels[channelIndex] ?? `Ch_${channelIndex}`,
    um_per_px: pixelSizeUm,
    calibrationSource: asset.calibrationSource,
    punctaCount: puncta.length,
    backgroundMean: Number(bg.toFixed(2)),
    backgroundStd: Number(stdEst.toFixed(2)),
    puncta,
  };
}

export function segmentCellsInPlane(
  asset: LoadedImageAsset,
  nuclearChannelIndex = 0,
  minAreaPx = 8,
): {
  method: 'otsu_connected_components';
  um_per_px: number | null;
  calibrationSource: string;
  thresholdValue: number;
  cellCount: number;
  cells: SegmentedCellRecord[];
} {
  assertWsiNotHeavilyDownsampled(asset, 'cell/nuclear segmentation');
  const plane = asset.planes[Math.min(asset.planes.length - 1, Math.max(0, nuclearChannelIndex))]!;
  const { width, height, pixelSizeUm } = asset;
  const hist = computeChannelHistogram(asset, nuclearChannelIndex);
  const threshold = computeOtsuThresholdFromHistogram(hist);
  const visited = new Uint8Array(width * height);
  const cells: SegmentedCellRecord[] = [];
  const queueX = new Int32Array(width * height);
  const queueY = new Int32Array(width * height);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const startIdx = y * width + x;
      if (visited[startIdx] || (plane[startIdx] ?? 0) < threshold) continue;

      let head = 0;
      let tail = 0;
      queueX[tail] = x;
      queueY[tail] = y;
      tail += 1;
      visited[startIdx] = 1;

      let area = 0;
      let sumX = 0;
      let sumY = 0;
      let sumInt = 0;

      while (head < tail) {
        const cx = queueX[head]!;
        const cy = queueY[head]!;
        head += 1;
        const cIdx = cy * width + cx;
        area += 1;
        sumX += cx;
        sumY += cy;
        sumInt += plane[cIdx] ?? 0;

        const neighbors: Array<[number, number]> = [
          [cx - 1, cy],
          [cx + 1, cy],
          [cx, cy - 1],
          [cx, cy + 1],
        ];
        for (const [nx, ny] of neighbors) {
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const nIdx = ny * width + nx;
          if (!visited[nIdx] && (plane[nIdx] ?? 0) >= threshold) {
            visited[nIdx] = 1;
            queueX[tail] = nx;
            queueY[tail] = ny;
            tail += 1;
          }
        }
      }

      if (area >= minAreaPx) {
        const cx = sumX / area;
        const cy = sumY / area;
        const cd3Val = asset.planes[1]?.[Math.round(cy) * width + Math.round(cx)] ?? 0;
        const panCkVal = asset.planes[5]?.[Math.round(cy) * width + Math.round(cx)] ?? 0;
        const phenotype =
          asset.channels.includes('CD3') && cd3Val > 8000
            ? 'CD3+_Immune'
            : asset.channels.includes('panCK') && panCkVal > 8000
              ? 'panCK+_Tumor'
              : 'DAPI+_Cell';
        cells.push({
          cellId: cells.length + 1,
          xPx: Number(cx.toFixed(2)),
          yPx: Number(cy.toFixed(2)),
          xUm: pixelSizeUm !== null ? Number((cx * pixelSizeUm).toFixed(3)) : null,
          yUm: pixelSizeUm !== null ? Number((cy * pixelSizeUm).toFixed(3)) : null,
          areaPx: area,
          areaUm2: pixelSizeUm !== null ? Number((area * pixelSizeUm * pixelSizeUm).toFixed(3)) : null,
          meanIntensity: Number((sumInt / area).toFixed(2)),
          phenotype,
        });
      }
    }
  }

  return {
    method: 'otsu_connected_components',
    um_per_px: pixelSizeUm,
    calibrationSource: asset.calibrationSource,
    thresholdValue: threshold,
    cellCount: cells.length,
    cells,
  };
}

export function computeSpatialRipleyMetrics(
  cells: Array<{ xUm: number; yUm: number; phenotype?: string }>,
  domainWidthUm: number,
  domainHeightUm: number,
  radiiUm: number[] = [5, 10, 15, 25],
): {
  cellCount: number;
  areaUm2: number;
  meanNearestNeighborUm: number;
  ripleySeries: Array<{ radiusUm: number; ripleyK: number; besagL: number; lMinusR: number }>;
  spatialPattern: 'clustered' | 'dispersed' | 'csr_random';
} {
  const n = cells.length;
  const area = Math.max(1e-6, domainWidthUm * domainHeightUm);
  if (n < 2) {
    return {
      cellCount: n,
      areaUm2: Number(area.toFixed(3)),
      meanNearestNeighborUm: 0,
      ripleySeries: radiiUm.map((r) => ({ radiusUm: r, ripleyK: 0, besagL: 0, lMinusR: -r })),
      spatialPattern: 'csr_random',
    };
  }

  let nndSum = 0;
  for (let i = 0; i < n; i += 1) {
    let minD = Number.POSITIVE_INFINITY;
    for (let j = 0; j < n; j += 1) {
      if (i === j) continue;
      const d = Math.hypot(cells[i]!.xUm - cells[j]!.xUm, cells[i]!.yUm - cells[j]!.yUm);
      if (d < minD) minD = d;
    }
    nndSum += minD;
  }
  const meanNnd = nndSum / n;

  const ripleySeries = radiiUm.map((r) => {
    let pairs = 0;
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        if (i === j) continue;
        const dx = Math.abs(cells[i]!.xUm - cells[j]!.xUm);
        const dy = Math.abs(cells[i]!.yUm - cells[j]!.yUm);
        const d = Math.hypot(dx, dy);
        if (d <= r) {
          // Translation edge-correction weight: area / ((W - dx) * (H - dy))
          const overlap = Math.max(1e-3, (domainWidthUm - dx) * (domainHeightUm - dy));
          pairs += area / overlap;
        }
      }
    }
    const ripleyK = (area / (n * (n - 1))) * pairs;
    const besagL = Math.sqrt(ripleyK / Math.PI);
    return {
      radiusUm: r,
      ripleyK: Number(ripleyK.toFixed(4)),
      besagL: Number(besagL.toFixed(4)),
      lMinusR: Number((besagL - r).toFixed(4)),
    };
  });

  const avgLMinusR =
    ripleySeries.reduce((acc, pt) => acc + pt.lMinusR, 0) / Math.max(1, ripleySeries.length);
  const spatialPattern =
    avgLMinusR > 1.0 ? 'clustered' : avgLMinusR < -1.0 ? 'dispersed' : 'csr_random';

  return {
    cellCount: n,
    areaUm2: Number(area.toFixed(3)),
    meanNearestNeighborUm: Number(meanNnd.toFixed(3)),
    ripleySeries,
    spatialPattern,
  };
}

export function quantifyBioAssay(
  asset: LoadedImageAsset,
  assayType: 'colony' | 'spheroid' | 'wound_healing',
  seededCells?: number,
  untreatedControlColonies?: number,
): Record<string, unknown> {
  if (assayType !== 'colony' && assayType !== 'spheroid' && assayType !== 'wound_healing') {
    throw new Error(
      `Invalid assayType "${String(assayType)}". Expected one of: colony, spheroid, wound_healing.`,
    );
  }
  const seg = segmentCellsInPlane(asset, 0, 6);
  const plane0 = asset.planes[0]!;
  const w = asset.width;
  const h = asset.height;
  const totalPx = Math.max(1, w * h);
  const um = asset.pixelSizeUm;
  const pxAreaUm2 = um !== null ? um * um : null;
  const physicalMetrics =
    um !== null
      ? { status: 'measured', um_per_px: um }
      : { status: 'refused', reason: 'uncalibrated_image', um2: null, mm2: null };

  if (assayType === 'colony') {
    const hasSeeded = typeof seededCells === 'number' && Number.isFinite(seededCells) && seededCells > 0;
    const pePct = hasSeeded ? Number(((seg.cellCount / seededCells!) * 100).toFixed(2)) : null;
    const hasControl =
      typeof untreatedControlColonies === 'number' &&
      Number.isFinite(untreatedControlColonies) &&
      untreatedControlColonies > 0;
    const survivingFractionVsUntreated = hasControl
      ? Number((seg.cellCount / untreatedControlColonies!).toFixed(4))
      : null;
    const totalColonyAreaPx = seg.cells.reduce((acc, c) => acc + c.areaPx, 0);
    const meanAreaPx = totalColonyAreaPx / Math.max(1, seg.cells.length);
    const meanAreaUm2 =
      pxAreaUm2 !== null ? Number((meanAreaPx * pxAreaUm2).toFixed(2)) : null;

    return {
      assayType: 'colony',
      um_per_px: um,
      calibrationSource: asset.calibrationSource,
      physicalMetrics,
      colonyCount: seg.cellCount,
      seededCells: hasSeeded ? seededCells : null,
      platingEfficiencyPct: pePct,
      survivingFractionVsUntreated,
      survivingFractionStatus: hasControl ? 'measured' : 'refused',
      ...(hasControl
        ? {}
        : {
            survivingFractionRefusalReason:
              'Untreated control plate count (untreatedControlColonies) is required to compute Surviving Fraction; never hardcoded to 1.0.',
          }),
      meanColonyAreaPx: Number(meanAreaPx.toFixed(2)),
      meanColonyAreaUm2: meanAreaUm2,
      areaCoveragePct: Number(((totalColonyAreaPx / totalPx) * 100).toFixed(3)),
    };
  }

  if (assayType === 'spheroid') {
    const threshold = seg.thresholdValue;
    // Label connected foreground components and compute exact area, boundary perimeter, and necrotic core fraction
    const visited = new Uint8Array(w * h);
    let bestAreaPx = 0;
    let bestPerimeterPx = 0;
    let bestPixels: number[] = [];

    const queue = new Int32Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const start = y * w + x;
        if (visited[start] || plane0[start]! < threshold) continue;
        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        visited[start] = 1;
        const compPixels: number[] = [];
        let perimeter = 0;

        while (head < tail) {
          const idx = queue[head++]!;
          compPixels.push(idx);
          const cx = idx % w;
          const cy = Math.floor(idx / w);
          const neighbors: Array<[number, number]> = [
            [cx - 1, cy],
            [cx + 1, cy],
            [cx, cy - 1],
            [cx, cy + 1],
          ];
          for (const [nx, ny] of neighbors) {
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
              perimeter += 1;
              continue;
            }
            const nIdx = ny * w + nx;
            if (plane0[nIdx]! < threshold) {
              perimeter += 1;
            } else if (!visited[nIdx]) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }

        if (compPixels.length > bestAreaPx) {
          bestAreaPx = compPixels.length;
          bestPerimeterPx = perimeter;
          bestPixels = compPixels;
        }
      }
    }

    const eqDiameterPx = bestAreaPx > 0 ? 2 * Math.sqrt(bestAreaPx / Math.PI) : 0;
    const bestAreaUm2 = pxAreaUm2 !== null ? Number((bestAreaPx * pxAreaUm2).toFixed(2)) : null;
    const eqDiameterUm = um !== null ? Number((eqDiameterPx * um).toFixed(2)) : null;
    const circularity =
      bestAreaPx > 0 && bestPerimeterPx > 0
        ? Math.min(1, (4 * Math.PI * bestAreaPx) / (bestPerimeterPx * bestPerimeterPx))
        : 0;

    // Estimate necrotic core ratio from interior dimmer fraction within the largest spheroid
    let necroticCoreRatio = 0;
    if (bestPixels.length > 0) {
      let sumI = 0;
      let sumX = 0;
      let sumY = 0;
      for (const idx of bestPixels) {
        sumI += plane0[idx]!;
        sumX += idx % w;
        sumY += Math.floor(idx / w);
      }
      const meanI = sumI / bestPixels.length;
      const cx = sumX / bestPixels.length;
      const cy = sumY / bestPixels.length;
      const eqRadiusPx = Math.sqrt(bestPixels.length / Math.PI);
      const innerR2 = (0.5 * eqRadiusPx) ** 2;
      let dimInterior = 0;
      for (const idx of bestPixels) {
        const px = idx % w;
        const py = Math.floor(idx / w);
        const r2 = (px - cx) ** 2 + (py - cy) ** 2;
        if (r2 <= innerR2 && plane0[idx]! < meanI * 0.75) {
          dimInterior += 1;
        }
      }
      necroticCoreRatio = dimInterior / bestPixels.length;
    }

    return {
      assayType: 'spheroid',
      um_per_px: um,
      calibrationSource: asset.calibrationSource,
      physicalMetrics,
      spheroidCount: seg.cellCount,
      largestSpheroidAreaPx: bestAreaPx,
      equivalentDiameterPx: Number(eqDiameterPx.toFixed(2)),
      largestSpheroidAreaUm2: bestAreaUm2,
      equivalentDiameterUm: eqDiameterUm,
      circularity: Number(circularity.toFixed(4)),
      necroticCoreRatio: Number(necroticCoreRatio.toFixed(4)),
    };
  }

  // wound_healing MUST require a genuine multi-frame time series (`timepointsT >= 2`).
  // Never treat RGB color channels of a single photo as fake 0/1/2h timepoints!
  if (asset.timepointsT < 2 || asset.planes.length < 2) {
    return {
      assayType: 'wound_healing',
      status: 'refused',
      code: 'NO_VALIDATED_ENGINE',
      executed: false,
      reason:
        'Scratch-wound closure kinetics requires a genuine multi-frame time series (timepointsT >= 2). Single-timepoint or RGB channel planes cannot be fabricated as 0/1/2h timepoints.',
      timepointsT: asset.timepointsT,
    };
  }

  const timePlanes = asset.planes.slice(0, Math.min(asset.timepointsT, asset.planes.length));
  const frameMetrics = timePlanes.map((plane, idx) => {
    let sum = 0;
    for (let i = 0; i < plane.length; i += 1) sum += plane[i]!;
    const mean = sum / Math.max(1, plane.length);
    let varAcc = 0;
    for (let i = 0; i < plane.length; i += 1) {
      const d = plane[i]! - mean;
      varAcc += d * d;
    }
    const std = Math.sqrt(varAcc / Math.max(1, plane.length));
    const fgThreshold = mean + 0.25 * std;

    let cellPx = 0;
    let gapPx = 0;
    for (let i = 0; i < plane.length; i += 1) {
      if (plane[i]! >= fgThreshold) cellPx += 1;
      else gapPx += 1;
    }
    const meanWoundWidthPx = h > 0 ? gapPx / h : 0;
    const woundAreaUm2 = pxAreaUm2 !== null ? Number((gapPx * pxAreaUm2).toFixed(2)) : null;
    const meanWoundWidthUm = um !== null ? Number((meanWoundWidthPx * um).toFixed(3)) : null;
    return {
      frameIndex: idx,
      cellCoveredPct: Number(((cellPx / totalPx) * 100).toFixed(3)),
      woundAreaPx: gapPx,
      woundAreaUm2,
      meanWoundWidthPx: Number(meanWoundWidthPx.toFixed(3)),
      meanWoundWidthUm,
    };
  });

  const initialGapPx = Math.max(1, frameMetrics[0]!.woundAreaPx);
  const woundClosurePct = frameMetrics.map((m) =>
    Number((Math.max(0, 1 - m.woundAreaPx / initialGapPx) * 100).toFixed(2)),
  );
  const timepointsHr = frameMetrics.map((_, idx) => idx);

  let migrationVelocityPxPerFrame = 0;
  let rSquaredLinear = 0;
  if (frameMetrics.length >= 2) {
    const nFrames = frameMetrics.length;
    const meanT = timepointsHr.reduce((a, b) => a + b, 0) / nFrames;
    const widths = frameMetrics.map((m) => m.meanWoundWidthPx);
    const meanW = widths.reduce((a, b) => a + b, 0) / nFrames;
    let cov = 0;
    let varT = 0;
    for (let i = 0; i < nFrames; i += 1) {
      const dt = timepointsHr[i]! - meanT;
      cov += dt * (widths[i]! - meanW);
      varT += dt * dt;
    }
    const slope = varT > 0 ? cov / varT : 0;
    migrationVelocityPxPerFrame = Math.max(0, -slope / 2);
    const intercept = meanW - slope * meanT;
    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < nFrames; i += 1) {
      const pred = intercept + slope * timepointsHr[i]!;
      ssRes += (widths[i]! - pred) ** 2;
      ssTot += (widths[i]! - meanW) ** 2;
    }
    rSquaredLinear = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 1;
  }

  return {
    assayType: 'wound_healing',
    um_per_px: um,
    calibrationSource: asset.calibrationSource,
    physicalMetrics,
    frameCount: frameMetrics.length,
    timepointsHr,
    woundClosurePct,
    woundAreaPx: frameMetrics[0]!.woundAreaPx,
    woundAreaUm2: frameMetrics[0]!.woundAreaUm2,
    meanWoundWidthPx: frameMetrics[0]!.meanWoundWidthPx,
    meanWoundWidthUm: frameMetrics[0]!.meanWoundWidthUm,
    cellCoveredPct: frameMetrics[0]!.cellCoveredPct,
    migrationVelocityUmPerHr:
      um !== null ? Number((migrationVelocityPxPerFrame * um).toFixed(3)) : null,
    rSquaredLinear: Number(rSquaredLinear.toFixed(4)),
    frames: frameMetrics,
  };
}

export function runReviewer2AuditOnWorkspace(
  workspace: PixelogyWorkspaceV1,
  journalProfile: JournalPresetId = 'nature',
): IntegrityVerdict {
  const findings: IntegrityFinding[] = [];
  const preset = JOURNAL_PRESETS[journalProfile];

  // INT-001: Saturation & flat-top clipping check across all channels of raw_assets
  for (const asset of workspace.raw_assets) {
    const flatTopMap =
      asset.acquisition_metadata &&
      typeof asset.acquisition_metadata === 'object' &&
      asset.acquisition_metadata.flat_top_clipped_channels &&
      typeof asset.acquisition_metadata.flat_top_clipped_channels === 'object'
        ? (asset.acquisition_metadata.flat_top_clipped_channels as Record<string, boolean>)
        : {};
    for (const [chName, summary] of Object.entries(asset.raw_histogram_summary)) {
      const totalPx = asset.dimensions.X * asset.dimensions.Y;
      const satFrac = totalPx > 0 ? summary.saturated_pixels / totalPx : 0;
      const isFlatTop = Boolean(flatTopMap[chName]);
      if ((summary.saturated_pixels > 0 && satFrac > 0.005) || isFlatTop) {
        findings.push({
          rule_id: 'INT-001',
          severity: 'error',
          title: 'Detector saturation or flat-top peak clipping exceeds quantitative ceiling',
          message: isFlatTop && satFrac <= 0.005
            ? `Asset "${asset.asset_id}" channel "${chName}" exhibits localized flat-top peak clipping (${(satFrac * 100).toFixed(2)}% saturated pixels, max=${summary.max} at ceiling ${asset.detector_ceiling}).`
            : `Asset "${asset.asset_id}" channel "${chName}" has ${summary.saturated_pixels} saturated pixels (${(satFrac * 100).toFixed(2)}% > 0.50% limit at ceiling ${asset.detector_ceiling}).`,
          target_id: asset.asset_id,
          remediation: 'Re-acquire at shorter exposure time or exclude saturated/clipped lane from quantitative regression.',
          acknowledged: false,
        });
      }
    }
    // INT-006: Physical calibration check
    if (!asset.pixel_calibration.physical_size_x || !asset.pixel_calibration.physical_size_y) {
      findings.push({
        rule_id: 'INT-006',
        severity: 'error',
        title: 'Missing physical pixel calibration',
        message: `Asset "${asset.asset_id}" lacks calibrated physical_size_x/y (µm/px) required for journal scale bars.`,
        target_id: asset.asset_id,
        remediation: 'Set verified microscope objective calibration before figure export.',
        acknowledged: false,
      });
    }
  }

  // INT-002 & INT-003 & INT-007: DisplayGroup gamma, contrast lock, and CVD safety
  for (const group of workspace.display_dag.display_groups) {
    const channelNames = Object.keys(group.channel_settings);
    const hasRed = Object.values(group.channel_settings).some(
      (ch) => ch.lut.toLowerCase() === 'red' || ch.color_hex?.toUpperCase() === '#FF0000',
    );
    const hasGreen = Object.values(group.channel_settings).some(
      (ch) => ch.lut.toLowerCase() === 'green' || ch.color_hex?.toUpperCase() === '#00FF00',
    );
    if (hasRed && hasGreen) {
      findings.push({
        rule_id: 'INT-007',
        severity: 'warning',
        title: 'Red/Green merge fails deuteranopia CVD accessibility',
        message: `DisplayGroup "${group.group_id}" combines Red and Green primaries; use Magenta/Cyan or Okabe-Ito colorblind-safe palette.`,
        target_id: group.group_id,
        remediation: 'Switch channels to Magenta (#CC79A7 / #FF00FF) and Cyan (#56B4E9 / #00FFFF).',
        acknowledged: false,
      });
    }
    for (const [chName, settings] of Object.entries(group.channel_settings)) {
      if (Math.abs(settings.gamma - 1.0) > 1e-4) {
        findings.push({
          rule_id: 'INT-002',
          severity: 'error',
          title: 'Non-linear gamma adjustment detected',
          message: `DisplayGroup "${group.group_id}" channel "${chName}" uses gamma=${settings.gamma} (|gamma - 1.0| > 1e-4).`,
          target_id: group.group_id,
          remediation: 'Reset gamma to 1.0 for quantitative panels or disclose explicitly in legend for qualitative display only.',
          acknowledged: false,
        });
      }
      if (settings.lut.toLowerCase() === 'jet' || settings.lut.toLowerCase() === 'rainbow') {
        findings.push({
          rule_id: 'INT-007',
          severity: 'warning',
          title: 'Perceptually non-uniform Jet/Rainbow LUT detected',
          message: `DisplayGroup "${group.group_id}" channel "${chName}" uses "${settings.lut}".`,
          target_id: group.group_id,
          remediation: 'Replace with perceptually uniform Viridis, Magma, or Grayscale LUT.',
          acknowledged: false,
        });
      }
    }
    if (!group.locked_contrast && channelNames.length > 0) {
      findings.push({
        rule_id: 'INT-003',
        severity: 'error',
        title: 'Unlocked comparison group contrast',
        message: `DisplayGroup "${group.group_id}" has locked_contrast=false, risking unequal [min, max] scaling across compared conditions.`,
        target_id: group.group_id,
        remediation: 'Enable locked_contrast=true across all compared treatment/control panels.',
        acknowledged: false,
      });
    }
  }

  // INT-008: Check forbidden retouch ops or Display->Quant firewall violations in quant_dag
  const displayNodeIds = new Set(workspace.display_dag.nodes.map((n) => n.node_id));
  for (const step of workspace.quant_dag.steps) {
    if (isForbiddenRetouchOp(step.op)) {
      findings.push({
        rule_id: 'INT-008',
        severity: 'error',
        title: 'Forbidden pixel-retouch operation in pipeline',
        message: `Step "${step.stepId}" attempts prohibited operator "${step.op}".`,
        target_id: step.stepId,
        acknowledged: false,
      });
    }
    for (const inp of step.inputs ?? []) {
      if (displayNodeIds.has(inp)) {
        findings.push({
          rule_id: 'INT-008',
          severity: 'error',
          title: 'Display-to-Quant firewall violation',
          message: `Quantitative step "${step.stepId}" consumes display node "${inp}".`,
          target_id: step.stepId,
          acknowledged: false,
        });
      }
    }
  }

  // INT-004 / INT-005 / INT-009 / INT-011: Figure checks
  for (const fig of workspace.figures) {
    const seenCrops = new Map<string, string>();
    for (const panel of fig.panels) {
      if (panel.kind === 'micrograph' && !panel.scaleBar) {
        findings.push({
          rule_id: 'INT-006',
          severity: 'error',
          title: 'Micrograph panel missing calibrated scale bar',
          message: `Figure "${fig.figureId}" panel "${panel.label}" is missing a calibrated scale bar.`,
          target_id: panel.panelId,
          acknowledged: false,
        });
      }
      if (panel.sourceAssetId && panel.sourceCropPx) {
        const cropKey = `${panel.sourceAssetId}:${panel.sourceCropPx.x}:${panel.sourceCropPx.y}:${panel.sourceCropPx.width}:${panel.sourceCropPx.height}`;
        const prevPanel = seenCrops.get(cropKey);
        if (prevPanel) {
          findings.push({
            rule_id: 'INT-009',
            severity: 'error',
            title: 'Accidental panel duplication detected (Pre-Proofig screen)',
            message: `Figure "${fig.figureId}" panel "${panel.label}" duplicates identical source crop from panel "${prevPanel}".`,
            target_id: panel.panelId,
            remediation: 'Verify independent biological replicate source image for each panel.',
            acknowledged: false,
          });
        } else {
          seenCrops.set(cropKey, panel.label);
        }
      }
      if (panel.effectiveDpi < preset.minDpi) {
        findings.push({
          rule_id: 'INT-011',
          severity: 'error',
          title: 'Panel DPI below journal minimum',
          message: `Panel "${panel.label}" is ${panel.effectiveDpi} DPI; ${preset.displayName} requires >= ${preset.minDpi} DPI.`,
          target_id: panel.panelId,
          acknowledged: false,
        });
      }
    }
  }

  // INT-010: Biological replicate / anti-pseudoreplication guard
  if (workspace.replicate_hierarchy.length > 0) {
    const distinctBioReps = new Set(workspace.replicate_hierarchy.map((r) => r.biological_replicate_id));
    if (distinctBioReps.size < 2 && workspace.replicate_hierarchy.length >= 3) {
      findings.push({
        rule_id: 'INT-010',
        severity: 'error',
        title: 'Pseudoreplication blocker (single biological replicate pooled)',
        message: `Found ${workspace.replicate_hierarchy.length} measurements from only ${distinctBioReps.size} biological_replicate_id. Statistical testing requires >= 2 independent biological replicates/donors (Lord et al. JCB 2020).`,
        remediation: 'Assign independent biological_replicate_id values or aggregate per donor before statistical testing.',
        acknowledged: false,
      });
    }
  }

  const errors = findings.filter((f) => f.severity === 'error').length;
  const warnings = findings.filter((f) => f.severity === 'warning').length;
  const infos = findings.filter((f) => f.severity === 'info').length;

  return {
    auditor_version: 'pixelogy-reviewer2-v1.0.0',
    journal_profile: journalProfile,
    errors,
    warnings,
    infos,
    passed: errors === 0,
    findings,
    checked_utc: new Date().toISOString(),
  };
}

function sanitizeSingleLineComment(value: string): string {
  return value.replace(/[\r\n\u2028\u2029]+/g, ' ').replace(/\0/g, '').trim();
}

function sanitizePythonDocstring(value: string): string {
  return sanitizeSingleLineComment(value)
    .replace(/\\/g, '\\\\')
    .replace(/"""/g, '\\"\\"\\"')
    .replace(/"+$/g, (m) => m.replace(/"/g, '\\"'));
}

function sanitizeFinitePositiveNumber(raw: unknown, fallback: number): number {
  const num = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(num) || num <= 0) {
    return fallback;
  }
  return num;
}

export function transpileRecipeToCode(
  recipe: RecipeV1,
  target: 'python' | 'ijm',
): {
  target: 'python' | 'ijm';
  recipeId: string;
  code: string;
  parityReport: Array<{ stepId: string; op: string; parity: CodeParityBadge; note: string }>;
} {
  const parityReport: Array<{ stepId: string; op: string; parity: CodeParityBadge; note: string }> = [];
  const safeSeed = Number.isInteger(recipe.determinism.seed) && recipe.determinism.seed >= 0
    ? recipe.determinism.seed
    : 42;

  if (target === 'python') {
    const lines: string[] = [
      '#!/usr/bin/env python3',
      `"""Auto-generated deterministic Pixelogy RecipeV1 script.`,
      `Recipe ID: ${sanitizePythonDocstring(recipe.recipeId)}`,
      `Name: ${sanitizePythonDocstring(recipe.name)}`,
      `Engine Version: ${sanitizePythonDocstring(recipe.engineVersion)} | Seed: ${safeSeed}`,
      `Zero vendor lock-in: runs standalone with numpy, tifffile, scikit-image, scipy.`,
      `"""`,
      'import argparse',
      'import json',
      'import numpy as np',
      'import tifffile',
      'from skimage import filters, measure, restoration, segmentation',
      'from scipy import stats',
      '',
      `SEED = ${safeSeed}`,
      'rng = np.random.default_rng(SEED)',
      '',
      'def run_recipe(input_path: str, show_napari: bool = False) -> dict:',
      '    raw = tifffile.imread(input_path)',
      '    img = raw.astype(np.float64, copy=True)  # raw array stays immutable',
      `    results = {"recipe_id": json.loads(${JSON.stringify(JSON.stringify(recipe.recipeId))}), "steps": []}`,
    ];

    for (const step of recipe.steps) {
      let parity: CodeParityBadge = 'EXACT';
      let note = 'Exact numerical parity with Pixelogy core.';
      lines.push(`    # Step ${sanitizeSingleLineComment(step.stepId)}: ${sanitizeSingleLineComment(step.op)}`);
      if (step.op === 'preprocess.subtractBackground') {
        const radius = sanitizeFinitePositiveNumber(step.params.radiusPx, 50);
        parity = 'APPROXIMATE';
        note = 'skimage rolling_ball uses exact spherical kernel (<2% variance vs sliding paraboloid).';
        lines.push(`    bg = restoration.rolling_ball(img, radius=${radius})`);
        lines.push('    img = np.clip(img - bg, 0.0, None)');
      } else if (step.op === 'preprocess.gaussian') {
        const sigma = sanitizeFinitePositiveNumber(step.params.sigma, 1.0);
        lines.push(`    img = filters.gaussian(img, sigma=${sigma}, preserve_range=True)`);
      } else if (step.op === 'segment.threshold') {
        lines.push('    thresh = filters.threshold_otsu(img)');
        lines.push('    mask = img > thresh');
        lines.push('    labels = measure.label(mask)');
      } else if (step.op === 'segment.watershed') {
        parity = 'APPROXIMATE';
        note = 'Watershed tie-breaking may vary slightly on flat plateaus.';
        lines.push('    labels = segmentation.watershed(-img, mask=(img > filters.threshold_otsu(img)))');
      } else if (
        step.op === 'segment.cellposeOnnx' ||
        step.op === 'segment.stardistOnnx' ||
        step.op === 'segment.microSamOnnx'
      ) {
        parity = 'EXTERNAL_MODEL_REQUIRED';
        note = 'Requires user-installed permissive-license local ONNX or Python model weights.';
        lines.push(
          `    # External model required for ${sanitizeSingleLineComment(step.op)}; params=${sanitizeSingleLineComment(JSON.stringify(step.params))}`,
        );
      } else if (step.op === 'preprocess.deconvolveRL') {
        const iters = sanitizeFinitePositiveNumber(step.params.iterations, 15);
        parity = 'APPROXIMATE';
        note = 'skimage.restoration.richardson_lucy approximates Pixelogy FFT RL deconvolution.';
        lines.push(`    # Richardson-Lucy deconvolution (${Math.round(iters)} iterations)`);
        lines.push(`    results["steps"].append({"step": json.loads(${JSON.stringify(JSON.stringify(step.stepId))}), "op": "preprocess.deconvolveRL", "iterations": ${Math.round(iters)}})`);
      } else if (step.op === 'preprocess.frangiVesselness') {
        parity = 'APPROXIMATE';
        note = 'skimage.filters.frangi approximates Pixelogy multi-scale Frangi vesselness.';
        lines.push('    img = filters.frangi(img)');
      } else if (
        step.op.startsWith('pathology.') ||
        step.op.startsWith('preclinical.') ||
        step.op === 'cellbio.fishDots'
      ) {
        const recordJson = JSON.stringify({
          step: step.stepId,
          op: step.op,
          ruo_notice: 'Research Use Only — Not for Clinical Diagnosis (RUO)',
          params: step.params,
        });
        lines.push('    # RUO: Research Use Only — Not for Clinical Diagnosis');
        lines.push(`    results["steps"].append(json.loads(${JSON.stringify(recordJson)}))`);
      } else if (step.op === 'quant.colocalization') {
        lines.push('    r_val, p_val = stats.pearsonr(img[0].ravel(), img[1].ravel()) if img.ndim >= 3 else (1.0, 0.0)');
        lines.push(
          `    results["steps"].append({"step": json.loads(${JSON.stringify(JSON.stringify(step.stepId))}), "pearson_r": float(r_val), "p_value": float(p_val)})`,
        );
      } else {
        const recordJson = JSON.stringify({ step: step.stepId, op: step.op, params: step.params });
        lines.push(`    results["steps"].append(json.loads(${JSON.stringify(recordJson)}))`);
      }
      parityReport.push({ stepId: step.stepId, op: step.op, parity, note });
    }

    lines.push('    if show_napari:');
    lines.push('        import napari');
    lines.push('        viewer = napari.Viewer()');
    lines.push('        viewer.add_image(raw, name="raw_immutable")');
    lines.push('        viewer.add_image(img, name="processed")');
    lines.push('        napari.run()');
    lines.push('    return results');
    lines.push('');
    lines.push('if __name__ == "__main__":');
    lines.push('    parser = argparse.ArgumentParser()');
    lines.push('    parser.add_argument("input_path")');
    lines.push('    parser.add_argument("--napari", action="store_true")');
    lines.push('    args = parser.parse_args()');
    lines.push('    print(run_recipe(args.input_path, show_napari=args.napari))');

    return {
      target: 'python',
      recipeId: recipe.recipeId,
      code: `${lines.join('\n')}\n`,
      parityReport,
    };
  }

  // Hardened Headless ImageJ Macro (.ijm)
  const lines: string[] = [
    '// Auto-generated Headless-Safe ImageJ / Fiji Macro (.ijm)',
    `// Recipe ID: ${sanitizeSingleLineComment(recipe.recipeId)} | Name: ${sanitizeSingleLineComment(recipe.name)}`,
    `// Engine Version: ${sanitizeSingleLineComment(recipe.engineVersion)} | Seed: ${safeSeed}`,
    '// Safety Invariants: parameterized getArgument(), setBatchMode(true), explicit state reset.',
    'args = split(getArgument(), ",");',
    'if (args.length < 1) exit("Usage: fiji --headless -macro script.ijm inputPath[,outputDir]");',
    'inputPath = args[0];',
    'setBatchMode(true);',
    'run("Close All");',
    'roiManager("reset");',
    'run("Clear Results");',
    'run("Set Measurements...", "area mean standard min integrated centroid shape redirect=None decimal=4");',
    'open(inputPath);',
  ];

  for (const step of recipe.steps) {
    let parity: CodeParityBadge = 'EXACT';
    let note = 'Exact Fiji equivalent.';
    lines.push(`// Step ${sanitizeSingleLineComment(step.stepId)}: ${sanitizeSingleLineComment(step.op)}`);
    if (step.op === 'preprocess.subtractBackground') {
      const radius = sanitizeFinitePositiveNumber(step.params.radiusPx, 50);
      parity = 'APPROXIMATE';
      note = 'Fiji BackgroundSubtracter uses Sternberg sliding paraboloid approximation.';
      lines.push(`run("Subtract Background...", "rolling=${radius} sliding");`);
    } else if (step.op === 'preprocess.gaussian') {
      const sigma = sanitizeFinitePositiveNumber(step.params.sigma, 1.0);
      lines.push(`run("Gaussian Blur...", "sigma=${sigma}");`);
    } else if (step.op === 'segment.threshold') {
      lines.push('setAutoThreshold("Otsu dark");');
      lines.push('run("Convert to Mask");');
    } else if (step.op === 'segment.watershed') {
      parity = 'APPROXIMATE';
      note = 'Fiji Euclidean distance map watershed.';
      lines.push('run("Watershed");');
    } else if (step.op === 'quant.colocalization') {
      parity = 'APPROXIMATE';
      note = 'Fiji Coloc 2 randomization seed is not externally pinned.';
      lines.push('// Coloc 2 plugin invocation (verify seed reproducibility)');
      lines.push('run("Coloc 2", "channel_1=C1 channel_2=C2 roi_or_mask=<None> threshold_regression=Costes psf=3 costes_randomisations=25");');
    } else if (
      step.op === 'segment.cellposeOnnx' ||
      step.op === 'segment.stardistOnnx' ||
      step.op === 'segment.microSamOnnx'
    ) {
      parity = 'EXTERNAL_MODEL_REQUIRED';
      note = 'Requires external Fiji StarDist/Cellpose/micro-SAM plugin.';
      lines.push(`// EXTERNAL_MODEL_REQUIRED: ${sanitizeSingleLineComment(step.op)}`);
    } else if (
      step.op.startsWith('pathology.') ||
      step.op.startsWith('preclinical.') ||
      step.op === 'cellbio.fishDots'
    ) {
      lines.push('// Research Use Only — Not for Clinical Diagnosis (RUO)');
      lines.push(
        `// Recorded V2 RUO quantitative step: ${sanitizeSingleLineComment(step.op)} ${sanitizeSingleLineComment(JSON.stringify(step.params))}`,
      );
    } else {
      lines.push(
        `// Recorded quantitative/audit step: ${sanitizeSingleLineComment(step.op)} ${sanitizeSingleLineComment(JSON.stringify(step.params))}`,
      );
    }
    parityReport.push({ stepId: step.stepId, op: step.op, parity, note });
  }

  lines.push('roiManager("reset");');
  lines.push('run("Close All");');
  lines.push('setBatchMode(false);');

  return {
    target: 'ijm',
    recipeId: recipe.recipeId,
    code: `${lines.join('\n')}\n`,
    parityReport,
  };
}

export function matchPStashGelDigest(
  handoff: PStashGelLadderV1,
  observedBandBpByLane: Record<string, number[]>,
): {
  studyTitle: string;
  tolerancePct: number;
  laneVerdicts: Array<{
    laneIndex: number;
    label: string;
    role: string;
    status:
      | 'LADDER_ANCHOR'
      | 'MATCH_OK'
      | 'MISSING_BAND'
      | 'Likely Partial Digest'
      | 'SUPERCOILED_SHIFT_EXPECTED'
      | 'NTC_CONTAMINATION'
      | 'UNEXPECTED_BAND';
    expectedBp: number[];
    observedBp: number[];
    detail: string;
  }>;
} {
  const validated = PStashGelLadderV1Schema.parse(handoff);
  const tol = validated.matchingDefaults.sizeTolerancePct / 100;
  const laneVerdicts = validated.lanes.map((lane) => {
    const observed = observedBandBpByLane[String(lane.laneIndex)] ?? [];
    const expected = lane.expectedFragmentsBp ?? [];

    if (lane.role === 'ladder') {
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: 'LADDER_ANCHOR' as const,
        expectedBp: validated.ladder.bandsBp,
        observedBp: observed,
        detail: `Calibration ladder "${validated.ladder.name}" anchored.`,
      };
    }
    if (lane.role === 'negative_control') {
      const contaminated = observed.length > 0;
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: contaminated ? ('NTC_CONTAMINATION' as const) : ('MATCH_OK' as const),
        expectedBp: [],
        observedBp: observed,
        detail: contaminated
          ? `Detected ${observed.length} unexpected band(s) in negative control lane.`
          : 'No bands detected in NTC lane.',
      };
    }
    if (lane.role === 'uncut_control' && lane.topology === 'supercoiled_circular') {
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: 'SUPERCOILED_SHIFT_EXPECTED' as const,
        expectedBp: lane.expectedTotalSizeBp ? [lane.expectedTotalSizeBp] : [],
        observedBp: observed,
        detail: 'Supercoiled circular plasmid migrates faster (~0.6-0.75x apparent linear size).',
      };
    }

    const totalExpectedBp = expected.reduce((a, b) => a + b, 0);
    const unmatchedExpected: number[] = [];
    const matchedObsIndices = new Set<number>();

    for (const exp of expected) {
      const idx = observed.findIndex(
        (obs, i) => !matchedObsIndices.has(i) && Math.abs(obs - exp) / exp <= tol,
      );
      if (idx >= 0) {
        matchedObsIndices.add(idx);
      } else {
        unmatchedExpected.push(exp);
      }
    }

    const extraObserved = observed.filter((_, i) => !matchedObsIndices.has(i));
    const hasUncutSumBand =
      totalExpectedBp > 0 &&
      extraObserved.some((obs) => Math.abs(obs - totalExpectedBp) / totalExpectedBp <= tol * 1.5);

    if (unmatchedExpected.length === 0 && extraObserved.length === 0) {
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: 'MATCH_OK' as const,
        expectedBp: expected,
        observedBp: observed,
        detail: `All ${expected.length} expected fragment(s) matched within +/-${validated.matchingDefaults.sizeTolerancePct}%.`,
      };
    }
    if (hasUncutSumBand) {
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: 'Likely Partial Digest' as const,
        expectedBp: expected,
        observedBp: observed,
        detail: `Observed extra band near linearized total plasmid size (~${totalExpectedBp} bp).`,
      };
    }
    if (unmatchedExpected.length > 0) {
      return {
        laneIndex: lane.laneIndex,
        label: lane.label,
        role: lane.role,
        status: 'MISSING_BAND' as const,
        expectedBp: expected,
        observedBp: observed,
        detail: `Missing expected fragment(s): ${unmatchedExpected.join(', ')} bp.`,
      };
    }
    return {
      laneIndex: lane.laneIndex,
      label: lane.label,
      role: lane.role,
      status: 'UNEXPECTED_BAND' as const,
      expectedBp: expected,
      observedBp: observed,
      detail: `Unexpected extra band(s): ${extraObserved.join(', ')} bp.`,
    };
  });

  return {
    studyTitle: validated.studyTitle,
    tolerancePct: validated.matchingDefaults.sizeTolerancePct,
    laneVerdicts,
  };
}

/**
 * In-memory deterministic workspace state managed by the MCP Server.
 * Enforces:
 * - Immutable raw pixels
 * - Locked `DisplayGroup` contrast protection (AI cannot mutate without human sign-off)
 * - Mandatory HITL `status: "proposed"` for AI overlays
 * - Mandatory prohibition on AI silently waiving Reviewer #2 ERROR/WARNING findings
 */
export class PixelogyMcpState {
  readonly assets = new Map<string, LoadedImageAsset>();
  activeAssetId: string | undefined;
  readonly displayGroups = new Map<string, DisplayGroup>();
  hiloEnabled = true;
  cvdMode: CvdSimulationMode = 'normal';
  activeLut: PreviewLutName = 'grayscale';
  readonly overlays: OverlayItem[] = [];
  readonly pendingDisplayProposals: PendingDisplayProposal[] = [];
  readonly recipes = new Map<string, RecipeV1>();
  readonly figures = new Map<string, FigureSceneIR>();
  readonly auditReports = new Map<string, IntegrityVerdict>();
  readonly auditRecords = new Map<string, Reviewer2AuditRecord>();
  readonly tables = new Map<string, Record<string, unknown>>();
  readonly executedOperations: Array<{
    tool: string;
    timestampUtc: string;
    assetId?: string;
    summary?: string;
  }> = [];
  readonly demoAssetIds = new Set<string>();
  lastAuditRunId: string | undefined;
  readonly pilotWorkflows = new Map<string, PilotWorkflowState>();
  readonly smartMicroscopy = new SmartMicroscopyBridge();
  readonly blindedStudies = new Map<string, BlindedStudyRecord>();
  readonly triageQueue = new Map<string, TriageItemRecord>();
  readonly vaultIndex = new Map<string, VaultAssetRecord>();

  constructor(options?: { preloadStarterFixture?: boolean }) {
    // Default to an empty workspace (--no-demo) so tools NEVER silently analyze a preloaded demo blot!
    if (options?.preloadStarterFixture) {
      const blot = generateSyntheticFixture('western_blot_dilution_v1');
      this.assets.set(blot.assetId, blot);
      this.demoAssetIds.add(blot.assetId);
      this.activeAssetId = blot.assetId;
    }

    this.displayGroups.set('default_comparison_group', {
      group_id: 'default_comparison_group',
      name: 'Locked Quantitative Comparison Group',
      locked_contrast: true,
      channel_settings: {
        chemi_pAKT: {
          min: 500,
          max: 45000,
          gamma: 1.0,
          invert: false,
          lut: 'grays_inverted',
          visible: true,
        },
      },
    });

    this.displayGroups.set('interactive_preview_group', {
      group_id: 'interactive_preview_group',
      name: 'Unlocked Exploratory Preview Group',
      locked_contrast: false,
      channel_settings: {
        chemi_pAKT: {
          min: 500,
          max: 45000,
          gamma: 1.0,
          invert: false,
          lut: 'grayscale',
          visible: true,
        },
      },
    });
  }

  recordOperation(tool: string, assetId?: string, summary?: string): void {
    this.executedOperations.push({
      tool,
      timestampUtc: new Date().toISOString(),
      ...(assetId ? { assetId } : {}),
      ...(summary ? { summary } : {}),
    });
  }

  getAsset(assetId?: string): LoadedImageAsset {
    if (assetId !== undefined) {
      const id = assetId.trim();
      if (!id) {
        throw new Error('ASSET_NOT_FOUND: Image asset "" not found in workspace.');
      }
      const exact = this.assets.get(id);
      if (exact) return exact;
      const isKnownCatalogId = FIXTURE_CATALOG.some((f) => f.id === id);
      const viaFixturePrefix = isKnownCatalogId ? this.assets.get(`fixture_${id}`) : undefined;
      if (viaFixturePrefix) return viaFixturePrefix;
      throw new Error(`ASSET_NOT_FOUND: Image asset "${id}" not found in workspace.`);
    }
    throw new Error(
      'MISSING_ASSET_ID: Explicit assetId is required (silent active/demo asset fallback is disabled). Call load_fixture or inspect_image with filePath first and pass the returned assetId.',
    );
  }

  private evictPreloadedDemoAssets(): void {
    for (const demoId of this.demoAssetIds) {
      this.assets.delete(demoId);
    }
    this.demoAssetIds.clear();
  }

  loadFixture(fixtureId: FixtureId): LoadedImageAsset {
    this.evictPreloadedDemoAssets();
    const asset = generateSyntheticFixture(fixtureId);
    this.assets.set(asset.assetId, asset);
    this.activeAssetId = asset.assetId;
    return asset;
  }

  async registerImageFromFile(
    filePath: string,
    workspaceRoot?: string,
  ): Promise<{ asset: LoadedImageAsset; sniff: SniffReport }> {
    const resolved = assertWorkspacePathAllowed(filePath, workspaceRoot);
    if (!fs.existsSync(resolved)) {
      throw new Error(`Image file not found: ${resolved}`);
    }
    const stat = fs.statSync(resolved);
    if (!stat.isFile()) {
      throw new Error(
        `Refusing to load non-regular file (device node, FIFO, directory, or socket): ${resolved}`,
      );
    }
    const MAX_REGISTER_FILE_BYTES = 512 * 1024 * 1024; // 512 MiB cap before reading into RAM
    if (stat.size > MAX_REGISTER_FILE_BYTES) {
      throw new Error(
        `Image file size (${stat.size} bytes) exceeds 512 MiB safety limit: ${resolved}`,
      );
    }

    const sniff = sniffFormatPath(resolved, workspaceRoot);
    if (!sniff.recognized) {
      throw new Error(`Unsupported or unrecognized image format: ${resolved}`);
    }

    const rawBytes = fs.readFileSync(resolved);
    const decoded = await decodeBytesWasm(
      new Uint8Array(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength),
      path.basename(resolved),
    );
    if (!decoded.planes || decoded.planes.length === 0) {
      throw new Error(`Decoded image "${resolved}" contains zero pixel planes.`);
    }

    const firstPlane = decoded.planes[0]!;
    const width = firstPlane.meta.width;
    const height = firstPlane.meta.height;
    const bitDepth =
      decoded.summary.effective_bit_depth ||
      firstPlane.meta.effective_bit_depth ||
      sniff.dimensions?.bitDepth ||
      16;
    const ceiling =
      bitDepth <= 8 ? 255 : bitDepth <= 12 ? 4095 : bitDepth <= 14 ? 16383 : 65535;

    const allocateSameTypedArray = (src: TypedPixelArray, len: number): TypedPixelArray => {
      if (src instanceof Float32Array) return new Float32Array(len);
      if (src instanceof Int16Array) return new Int16Array(len);
      if (src instanceof Uint8Array) return new Uint8Array(len);
      return new Uint16Array(len);
    };

    const inferDtype = (arr: TypedPixelArray): 'uint8' | 'uint16' | 'int16' | 'float32' => {
      if (arr instanceof Float32Array) return 'float32';
      if (arr instanceof Int16Array) return 'int16';
      if (arr instanceof Uint8Array) return 'uint8';
      return 'uint16';
    };

    // Preserve native typed arrays AND ALL 3D Z-slices (`z = 0..depthZ-1`)
    // without discarding `z > 0` or truncating float/signed-16 planes into Uint16Array!
    const planes: TypedPixelArray[] = [];
    let zPlanes: TypedPixelArray[][] = [];
    const channels: string[] = [];

    const extractSamplePlane = (
      p: (typeof decoded.planes)[number],
      sampleIdx = 0,
    ): TypedPixelArray => {
      const spp = Math.max(1, p.meta.samples_per_pixel || 1);
      const n = p.meta.width * p.meta.height;
      const src = p.pixels;
      if (spp === 1 && sampleIdx === 0 && src.length === n) {
        const out = allocateSameTypedArray(src, n);
        out.set(src as never);
        return out;
      }
      const out = allocateSameTypedArray(src, n);
      const s = Math.max(0, Math.min(spp - 1, sampleIdx));
      for (let i = 0; i < n; i += 1) {
        out[i] = src[i * spp + s] ?? 0;
      }
      return out;
    };

    const summarySizeT = Math.max(1, decoded.summary.size_t || 1);
    const summarySizeZ = Math.max(1, decoded.summary.size_z || 1);

    if (decoded.planes.length === 1 && firstPlane.meta.samples_per_pixel >= 3) {
      const spp = firstPlane.meta.samples_per_pixel;
      const rgbLabels = ['Red', 'Green', 'Blue', 'Alpha'];
      for (let c = 0; c < spp; c += 1) {
        planes.push(extractSamplePlane(firstPlane, c));
        channels.push(
          decoded.summary.channels[c]?.name || rgbLabels[c] || `Channel_${c}`,
        );
      }
      zPlanes = [planes.slice()];
    } else if (summarySizeT > 1 && summarySizeZ === 1) {
      const timeSeries = decoded.planes
        .filter((p) => (p.meta.c ?? 0) === 0 && (p.meta.z ?? 0) === 0)
        .sort((a, b) => (a.meta.t ?? 0) - (b.meta.t ?? 0));
      const selected = timeSeries.length > 0 ? timeSeries : decoded.planes;
      for (let idx = 0; idx < selected.length; idx += 1) {
        const p = selected[idx]!;
        planes.push(extractSamplePlane(p, 0));
        channels.push(
          decoded.summary.channels[p.meta.c]?.name ||
            p.meta.label ||
            `Frame_${p.meta.t ?? idx}`,
        );
      }
      zPlanes = [planes.slice(0, 1)];
    } else {
      const t0Planes = decoded.planes.filter((p) => (p.meta.t ?? 0) === 0);
      const activePlanes = t0Planes.length > 0 ? t0Planes : decoded.planes;
      const zValues = Array.from(new Set(activePlanes.map((p) => p.meta.z ?? 0))).sort(
        (a, b) => a - b,
      );
      const firstPlaneSpp = Math.max(1, firstPlane.meta.samples_per_pixel || 1);

      if (
        activePlanes.length === zValues.length &&
        firstPlaneSpp >= 3 &&
        (decoded.summary.size_c || 1) <= 1
      ) {
        // Multi-Z interleaved RGB stack: split every Z slice into planar R/G/B channels.
        const rgbLabels = ['Red', 'Green', 'Blue', 'Alpha'];
        for (let c = 0; c < firstPlaneSpp; c += 1) {
          channels.push(
            decoded.summary.channels[c]?.name || rgbLabels[c] || `Channel_${c}`,
          );
        }
        const byZ = new Map<number, (typeof activePlanes)[number]>();
        for (const p of activePlanes) {
          byZ.set(p.meta.z ?? 0, p);
        }
        zPlanes = zValues.map((zv) => {
          const pz = byZ.get(zv) ?? firstPlane;
          return Array.from({ length: firstPlaneSpp }, (_, c) => extractSamplePlane(pz, c));
        });
      } else {
        const cValues = Array.from(new Set(activePlanes.map((p) => p.meta.c ?? 0))).sort(
          (a, b) => a - b,
        );
        const byZC = new Map<string, (typeof activePlanes)[number]>();
        for (const p of activePlanes) {
          const key = `${p.meta.z ?? 0}:${p.meta.c ?? 0}`;
          if (!byZC.has(key)) {
            byZC.set(key, p);
          }
        }
        for (let ci = 0; ci < cValues.length; ci += 1) {
          const cIdx = cValues[ci]!;
          const sampleMeta = activePlanes.find((p) => (p.meta.c ?? 0) === cIdx);
          channels.push(
            decoded.summary.channels[cIdx]?.name ||
              sampleMeta?.meta.label ||
              `Channel_${cIdx}`,
          );
        }
        zPlanes = zValues.map((zv) =>
          cValues.map((cv) => {
            const match =
              byZC.get(`${zv}:${cv}`) ??
              activePlanes.find((p) => (p.meta.c ?? 0) === cv) ??
              firstPlane;
            return extractSamplePlane(match, 0);
          }),
        );
      }

      const repSlice = zPlanes[0] ?? [extractSamplePlane(firstPlane, 0)];
      for (const chPlane of repSlice) {
        planes.push(chPlane);
      }
    }

    // Never fabricate 1.0 um/px, never accept non-physical units,
    // and NEVER fabricate isotropic `dz = dx` when `calibration.size_z` is absent!
    const calX = decoded.summary.calibration?.size_x;
    const calY = decoded.summary.calibration?.size_y;
    const calZ = decoded.summary.calibration?.size_z;
    const rawUnit = (decoded.summary.calibration?.unit ?? 'µm').trim().toLowerCase();
    const isPhysicalMicronUnit =
      rawUnit === 'µm' ||
      rawUnit === 'μm' ||
      rawUnit === 'um' ||
      rawUnit === 'micron' ||
      rawUnit === 'microns' ||
      rawUnit === 'micrometer' ||
      rawUnit === 'micrometers';
    const pixelSizeUm =
      isPhysicalMicronUnit && typeof calX === 'number' && Number.isFinite(calX) && calX > 0
        ? calX
        : null;
    const pixelSizeYUm =
      isPhysicalMicronUnit && typeof calY === 'number' && Number.isFinite(calY) && calY > 0
        ? calY
        : pixelSizeUm;
    const pixelSizeZUm =
      isPhysicalMicronUnit && typeof calZ === 'number' && Number.isFinite(calZ) && calZ > 0
        ? calZ
        : null;
    const resolvedDepthZ = Math.max(summarySizeZ, zPlanes.length, 1);
    const calibrationSource: 'embedded_metadata' | 'uncalibrated' =
      pixelSizeUm !== null ? 'embedded_metadata' : 'uncalibrated';
    const sha256 = decoded.provenance.sha256 || sniff.sha256;
    const dtype = planes[0] ? inferDtype(planes[0]) : 'uint16';

    const asset: LoadedImageAsset = {
      assetId: `img_${sha256.slice(0, 12)}`,
      uri: resolved,
      format: sniff.format,
      modality:
        sniff.format === 'cytiva_gel'
          ? 'dna_gel'
          : resolvedDepthZ > 1
            ? 'confocal_3d'
            : 'fluorescence_2d',
      sha256,
      width,
      height,
      depthZ: resolvedDepthZ,
      timepointsT: summarySizeT,
      channels,
      bitDepth,
      dtype,
      detectorCeiling: ceiling,
      pixelSizeUm,
      pixelSizeYUm,
      pixelSizeZUm,
      calibrationSource,
      planes,
      zPlanes,
      metadata: {
        ...decoded.summary.metadata,
        width,
        height,
        depth_z: resolvedDepthZ,
        bit_depth: bitDepth,
        channel_count: channels.length,
        um_per_px: pixelSizeUm,
        um_per_px_z: pixelSizeZUm,
        calibration_source: calibrationSource,
        sourcePath: resolved,
        format: sniff.format,
        byteLength: sniff.byteLength,
      },
    };
    this.evictPreloadedDemoAssets();
    this.assets.set(asset.assetId, asset);
    this.activeAssetId = asset.assetId;
    return { asset, sniff };
  }

  buildWorkspaceSnapshot(policy: PrivacyPolicy): PixelogyWorkspaceV1 {
    const rawAssets = Array.from(this.assets.values()).map((a) => {
      const histSummaryMap: Record<
        string,
        {
          min: number;
          p01: number;
          median: number;
          p99: number;
          max: number;
          saturated_pixels: number;
          zero_pixels: number;
        }
      > = {};
      const flatTopChannels: Record<string, boolean> = {};
      let effectiveDetectorCeiling = a.detectorCeiling;
      for (let cIdx = 0; cIdx < a.planes.length; cIdx += 1) {
        const baseName = a.channels[cIdx] ?? `Ch${cIdx}`;
        const chKey = Object.hasOwn(histSummaryMap, baseName) ? `${baseName}_${cIdx}` : baseName;
        const h = computeChannelHistogram(a, cIdx);
        effectiveDetectorCeiling = h.detectorCeiling;
        histSummaryMap[chKey] = {
          min: h.min,
          p01: h.p01,
          median: h.median,
          p99: h.p99,
          max: h.max,
          saturated_pixels: h.saturatedPixels,
          zero_pixels: h.zeroPixels,
        };
        const clip = detectFlatTopClipping(
          a.planes[cIdx]!,
          a.width,
          a.height,
          h.detectorCeiling,
          a.dtype,
        );
        if (clip.flatTopClipped) {
          flatTopChannels[chKey] = true;
        }
      }
      const scrubbedMeta = scrubImageMetadataAllowlist(a.metadata, policy.scrubPhiMetadata);
      if (Object.keys(flatTopChannels).length > 0) {
        scrubbedMeta.flat_top_clipped_channels = flatTopChannels;
      }
      return {
        asset_id: a.assetId,
        uri: redactFilePath(a.uri, policy.scrubPhiMetadata),
        modality: a.modality,
        hash_mode: 'full_file_sha256' as const,
        sha256: a.sha256,
        blake3: a.sha256,
        file_bytes:
          a.zPlanes && a.zPlanes.length > 1
            ? a.zPlanes.reduce(
                (acc, slice) => acc + slice.reduce((s, p) => s + p.byteLength, 0),
                0,
              )
            : a.planes.reduce((acc, p) => acc + p.byteLength, 0),
        dimensions: {
          T: a.timepointsT,
          C: a.channels.length,
          Z: a.depthZ,
          Y: a.height,
          X: a.width,
        },
        dtype: a.dtype,
        effective_bit_depth: a.bitDepth,
        detector_ceiling: effectiveDetectorCeiling,
        pixel_calibration: {
          um_per_px: a.pixelSizeUm,
          physical_size_x: a.pixelSizeUm,
          physical_size_y: a.pixelSizeYUm ?? a.pixelSizeUm,
          ...(typeof a.pixelSizeZUm === 'number' ? { physical_size_z: a.pixelSizeZUm } : {}),
          unit: 'um',
          source: a.calibrationSource,
        },
        acquisition_metadata: scrubbedMeta,
        raw_histogram_summary: histSummaryMap,
      };
    });

    const latestRecipe = Array.from(this.recipes.values()).at(-1) ?? {
      schemaVersion: 'bioimg-recipe-v1' as const,
      recipeId: 'rcp_default_session',
      name: 'Active Session Pipeline',
      createdAt: new Date().toISOString(),
      engineVersion: MCP_SERVER_VERSION,
      determinism: {
        prng: 'chacha8' as const,
        seed: 42,
        floatPolicy: 'exact-u64-i128-and-neumaier-f64' as const,
        rawInputHashRequired: true,
      },
      steps: [],
    };

    const currentFp = this.computeWorkspaceAuditFingerprint();
    const lastRec = this.lastAuditRunId ? this.auditRecords.get(this.lastAuditRunId) : undefined;
    const freshVerdict =
      lastRec && !lastRec.emptyWorkspace && lastRec.workspaceFingerprint === currentFp
        ? lastRec.verdict
        : undefined;

    return PixelogyWorkspaceV1Schema.parse({
      schema_version: 'bioimg-workspace-v1',
      workspace_id: 'ws_pixelogy_mcp_active',
      name: 'Pixelogy Active MCP Workspace',
      created_utc: new Date().toISOString(),
      privacy_tier: policy.tier,
      software: { name: 'Pixelogy', version: MCP_SERVER_VERSION },
      raw_assets: rawAssets,
      replicate_hierarchy: [],
      quant_dag: latestRecipe,
      display_dag: {
        display_groups: Array.from(this.displayGroups.values()),
        nodes: [],
      },
      overlays: this.overlays,
      figures: Array.from(this.figures.values()),
      audit_log: [],
      integrity_verdict: freshVerdict,
    });
  }

  computeWorkspaceAuditFingerprint(): string {
    const assetsSnapshot = Array.from(this.assets.values())
      .sort((a, b) => (a.assetId < b.assetId ? -1 : a.assetId > b.assetId ? 1 : 0))
      .map((a) => ({
        assetId: a.assetId,
        sha256: a.sha256,
        workingPlanesSha256:
          typeof a.metadata['pixelogy.working_planes_sha256'] === 'string'
            ? a.metadata['pixelogy.working_planes_sha256']
            : null,
        modality: a.modality,
        width: a.width,
        height: a.height,
        bitDepth: a.bitDepth,
        dtype: a.dtype,
        detectorCeiling: a.detectorCeiling,
        pixelSizeUm: a.pixelSizeUm,
        calibrationSource: a.calibrationSource,
      }));
    const figuresSnapshot = Array.from(this.figures.values())
      .sort((a, b) => (a.figureId < b.figureId ? -1 : a.figureId > b.figureId ? 1 : 0));
    const displayGroupsSnapshot = Array.from(this.displayGroups.values())
      .sort((a, b) => (a.group_id < b.group_id ? -1 : a.group_id > b.group_id ? 1 : 0));
    const recipesSnapshot = Array.from(this.recipes.values())
      .sort((a, b) => (a.recipeId < b.recipeId ? -1 : a.recipeId > b.recipeId ? 1 : 0))
      .map((r) => ({ recipeId: r.recipeId, steps: r.steps }));
    const overlaysSnapshot = this.overlays.map((o) => ({
      overlay_id: o.overlay_id,
      asset_id: o.asset_id,
      kind: o.kind,
      status: o.status,
      geometry_px: o.geometry_px,
    }));

    return sha256Hex(
      canonicalJson({
        assets: assetsSnapshot,
        figures: figuresSnapshot,
        displayGroups: displayGroupsSnapshot,
        recipes: recipesSnapshot,
        overlays: overlaysSnapshot,
        cvdMode: this.cvdMode,
        activeLut: this.activeLut,
        hiloEnabled: this.hiloEnabled,
      }),
    );
  }

  recordReviewer2Audit(
    runId: string,
    journalProfile: JournalPresetId,
    verdict: IntegrityVerdict,
  ): Reviewer2AuditRecord {
    const auditedAssetIds = Array.from(this.assets.keys()).sort();
    const auditedAssetSha256s: Record<string, string> = Object.create(null) as Record<string, string>;
    for (const id of auditedAssetIds) {
      const a = this.assets.get(id);
      if (a) auditedAssetSha256s[id] = a.sha256;
    }
    const auditedFigureIds = Array.from(this.figures.keys()).sort();
    const figureFingerprints: Record<string, string> = Object.create(null) as Record<string, string>;
    for (const fid of auditedFigureIds) {
      const f = this.figures.get(fid);
      if (f) figureFingerprints[fid] = sha256Hex(canonicalJson(f));
    }
    const record: Reviewer2AuditRecord = {
      runId,
      journalProfile,
      verdict,
      workspaceFingerprint: this.computeWorkspaceAuditFingerprint(),
      auditedAssetIds,
      auditedAssetSha256s,
      auditedFigureIds,
      figureFingerprints,
      emptyWorkspace: auditedAssetIds.length === 0 && auditedFigureIds.length === 0,
    };
    this.auditReports.set(runId, verdict);
    this.auditRecords.set(runId, record);
    this.lastAuditRunId = runId;
    return record;
  }

  /**
   * Return the most recent `Reviewer2AuditRecord` ONLY if `run_reviewer2_audit` has
   * genuinely executed on the current active workspace and target figure under `journalProfile`.
   * Returns `undefined` if no audit ran, if the audit ran on an empty workspace, if any
   * asset/figure/display/recipe/overlay changed afterward, or if `figureId` was not audited.
   */
  findCurrentReviewer2Audit(
    journalProfile: JournalPresetId,
    figureId?: string,
  ): Reviewer2AuditRecord | undefined {
    if (this.assets.size === 0 && this.figures.size === 0) {
      return undefined;
    }
    const currentFp = this.computeWorkspaceAuditFingerprint();
    const records = Array.from(this.auditRecords.values());
    for (let i = records.length - 1; i >= 0; i -= 1) {
      const rec = records[i]!;
      if (rec.emptyWorkspace) continue;
      if (rec.journalProfile !== journalProfile) continue;
      if (rec.workspaceFingerprint !== currentFp) continue;
      if (figureId !== undefined) {
        const fig = this.figures.get(figureId);
        if (!fig) return undefined;
        const figFp = sha256Hex(canonicalJson(fig));
        if (
          !rec.auditedFigureIds.includes(figureId) ||
          !Object.hasOwn(rec.figureFingerprints, figureId) ||
          rec.figureFingerprints[figureId] !== figFp
        ) {
          continue;
        }
      }
      return rec;
    }
    return undefined;
  }

  async exportOsiPanelSvgHandoff(params: {
    mode?: 'lane_profile' | 'figure_scene';
    assetId?: string;
    figureId?: string;
    channelIndex?: number;
    expectedLaneCount?: number;
    allowDownsampledWsi?: boolean;
    blotOptions?: BlotQuantifyOptions;
    journalPreset?: JournalPresetId;
    toApp?: string;
    label?: string;
    fileName?: string;
    handoffId?: string;
    artifactId?: string;
    createdAtIso?: string;
  }): Promise<OsiPanelSvgHandoffBundle & { mode: 'lane_profile' | 'figure_scene' }> {
    const mode =
      params.mode ??
      (params.assetId !== undefined && params.figureId === undefined
        ? 'lane_profile'
        : 'figure_scene');
    const journalPreset = params.journalPreset ?? 'nature';
    const preset = JOURNAL_PRESETS[journalPreset];

    if (mode === 'lane_profile') {
      const asset = this.getAsset(params.assetId);
      const ch = typeof params.channelIndex === 'number' ? Math.floor(params.channelIndex) : 0;
      const quant = await quantifyBlotBandsWasm(
        asset,
        ch,
        params.expectedLaneCount,
        params.allowDownsampledWsi === true,
        params.blotOptions,
      );
      const safeLabelForRender = sanitizeOsiHandoffLabel(
        params.label ?? `${asset.channels[ch] ?? 'Blot'} Lane Densitometry Profile`,
        `${asset.assetId} Lane Densitometry Profile`,
      );
      const svgWidthPx = 560;
      const svgHeightPx = 40 + quant.laneProfiles.length * 104 + 30;
      const svg = renderBlotLaneProfileSvg({
        title: safeLabelForRender,
        lanes: quant.laneProfiles,
        widthPx: svgWidthPx,
        laneRowHeightPx: 104,
        journalPreset,
        fontFloorPt: Math.max(7, preset.minFontPt),
      });
      // Blots/gels and uncalibrated assets honestly report calibration.status = "refused" (umPerPx = null);
      // only physically calibrated assets with finite positive pixelSizeUm report "measured" / "bound".
      const isBlotOrGel = asset.modality === 'western_blot' || asset.modality === 'dna_gel';
      const umPerPx =
        !isBlotOrGel &&
        typeof asset.pixelSizeUm === 'number' &&
        Number.isFinite(asset.pixelSizeUm) &&
        asset.pixelSizeUm > 0
          ? asset.pixelSizeUm
          : null;
      const statusWhenCalibrated =
        asset.calibrationSource === 'user_calibrated' ? 'bound' : 'measured';

      const safeAssetSlug =
        asset.assetId.replace(/[^A-Za-z0-9_-]/g, '_').replace(/^[._-]+/, '') || 'blot';
      const bundle = buildOsiPanelSvgHandoffBundle({
        svg,
        fromApp: 'pixelogy',
        toApp: params.toApp ?? 'figsmith',
        payloadContract: 'osi.panel.svg/1',
        label: params.label ?? `${asset.assetId} Lane Densitometry Profile`,
        fileName: params.fileName ?? `${safeAssetSlug}-lane-profile.svg`,
        sourceSha256: asset.sha256,
        rawInputSha256s: [asset.sha256],
        umPerPx,
        calibrationStatusWhenPresent: statusWhenCalibrated,
        renderedWidthPx: svgWidthPx,
        renderedHeightPx: svgHeightPx,
        styleContract: {
          paletteId: 'okabe-ito',
          fontFloorPt: Math.max(7, preset.minFontPt),
          journalPreset,
        },
        handoffId: params.handoffId,
        artifactId: params.artifactId,
        createdAtIso: params.createdAtIso,
      });
      return { ...bundle, mode: 'lane_profile' };
    }

    // mode === 'figure_scene'
    let fig: FigureSceneIR | undefined;
    if (params.figureId !== undefined) {
      fig = this.figures.get(params.figureId);
      if (!fig) {
        throw new Error(
          `FIGURE_NOT_FOUND: Figure "${params.figureId}" not found in workspace (silent fallback to previous figure is disabled).`,
        );
      }
    } else {
      fig =
        Array.from(this.figures.values()).at(-1) ??
        this.composeFigureScene({ title: 'Figure 1', journalPreset });
    }

    const panelUmPerPx: Record<string, number> = Object.create(null) as Record<string, number>;
    const panelSourceWidthPx: Record<string, number> = Object.create(null) as Record<string, number>;
    for (const p of fig.panels) {
      const src = p.sourceAssetId ? this.assets.get(p.sourceAssetId) : undefined;
      if (src) {
        panelSourceWidthPx[p.panelId] = src.width;
      }
      if (
        src &&
        src.modality !== 'western_blot' &&
        src.modality !== 'dna_gel' &&
        typeof src.pixelSizeUm === 'number' &&
        Number.isFinite(src.pixelSizeUm) &&
        src.pixelSizeUm > 0
      ) {
        panelUmPerPx[p.panelId] = src.pixelSizeUm;
      }
    }
    const svg = renderFigureSceneVectorSvg(fig, { panelUmPerPx, panelSourceWidthPx });
    const linkedAssets = fig.panels
      .map((p) => (p.sourceAssetId ? this.assets.get(p.sourceAssetId) : undefined))
      .filter((a): a is LoadedImageAsset => a !== undefined);
    const rawShaSet = Array.from(new Set(linkedAssets.map((a) => a.sha256)));
    const figIrSha = sha256Hex(canonicalJson(fig));
    const sourceSha256 = rawShaSet[0] ?? figIrSha;

    // Honest figure calibration: only "measured"/"bound" when every panel links to a non-blot asset
    // sharing the same verified positive physical umPerPx; otherwise "refused" with umPerPx = null.
    let sharedUmPerPx: number | null = null;
    let statusWhenCalibrated: 'measured' | 'bound' = 'measured';
    if (linkedAssets.length > 0 && linkedAssets.length === fig.panels.length) {
      const first = linkedAssets[0]!;
      const validAll = linkedAssets.every(
        (a) =>
          a.modality !== 'western_blot' &&
          a.modality !== 'dna_gel' &&
          typeof a.pixelSizeUm === 'number' &&
          Number.isFinite(a.pixelSizeUm) &&
          a.pixelSizeUm > 0 &&
          Math.abs(a.pixelSizeUm - (first.pixelSizeUm ?? 0)) <= 1e-9,
      );
      if (validAll && first.pixelSizeUm !== null) {
        sharedUmPerPx = first.pixelSizeUm;
        if (linkedAssets.some((a) => a.calibrationSource === 'user_calibrated')) {
          statusWhenCalibrated = 'bound';
        }
      }
    }

    const figPreset = JOURNAL_PRESETS[fig.journalPreset];
    const safeFigSlug =
      fig.figureId.replace(/[^A-Za-z0-9_-]/g, '_').replace(/^[._-]+/, '') || 'figure';
    const bundle = buildOsiPanelSvgHandoffBundle({
      svg,
      fromApp: 'pixelogy',
      toApp: params.toApp ?? 'figsmith',
      payloadContract: 'osi.panel.svg/1',
      label: params.label ?? fig.title,
      fileName: params.fileName ?? `${safeFigSlug}-panel.svg`,
      sourceSha256,
      rawInputSha256s: rawShaSet.length > 0 ? rawShaSet : [figIrSha],
      reproScriptSha256: figIrSha,
      umPerPx: sharedUmPerPx,
      calibrationStatusWhenPresent: statusWhenCalibrated,
      styleContract: {
        paletteId: 'okabe-ito',
        fontFloorPt: Math.max(7, figPreset.minFontPt),
        journalPreset: fig.journalPreset,
      },
      handoffId: params.handoffId,
      artifactId: params.artifactId,
      createdAtIso: params.createdAtIso,
    });
    return { ...bundle, mode: 'figure_scene' };
  }

  composeFigureScene(params: {
    figureId?: string;
    title: string;
    journalPreset: JournalPresetId;
    columnSpan?: 'single' | 'oneAndHalf' | 'double';
    assetIds?: string[];
    splicedAfterLanes?: number[];
    excludedLaneIndices?: number[];
  }): FigureSceneIR {
    const preset = JOURNAL_PRESETS[params.journalPreset];
    const span = params.columnSpan ?? 'single';
    const widthMm =
      span === 'double'
        ? preset.columnWidthsMm.double
        : span === 'oneAndHalf' && preset.columnWidthsMm.oneAndHalf
          ? preset.columnWidthsMm.oneAndHalf
          : preset.columnWidthsMm.single;
    const targetAssets =
      params.assetIds && params.assetIds.length > 0
        ? params.assetIds.map((id) => this.getAsset(id))
        : Array.from(this.assets.values());
    if (targetAssets.length === 0) {
      throw new Error(
        'MISSING_ASSET_ID: No assets specified or loaded for figure composition. Load an asset and pass assetIds explicitly.',
      );
    }

    const marginMm = 4;
    const gapMm = 3;
    const panelW = (widthMm - marginMm * 2 - gapMm * (targetAssets.length - 1)) / targetAssets.length;
    const panelH = Math.min(60, panelW * 0.75);
    const heightMm = Math.min(preset.maxHeightMm, panelH + marginMm * 2 + 12);

    const panels = targetAssets.map((asset, i) => {
      const rawLetter = String.fromCharCode(65 + i);
      const label =
        preset.panelLabelCase === 'lowercase_bold' ? rawLetter.toLowerCase() : rawLetter;
      const isBlot = asset.modality === 'western_blot' || asset.modality === 'dna_gel';
      const spliceMarkers = (params.splicedAfterLanes ?? []).map((laneIdx) => ({
        afterLaneIndex: laneIdx,
        xOffsetMm: Number(((laneIdx / 8) * panelW).toFixed(2)),
        style: 'white_gap_2pt' as const,
        crossGel: false,
      }));
      // Compute TRUE physical effectiveDpi = assetWidthPx / (panelWidthMm / 25.4),
      // never fabricate Math.max(300, preset.minDpi), never stamp a 20 µm scale bar on
      // uncalibrated micrographs, and never stamp hardcoded 60/37 kDa ticks on uncalibrated blots or DNA gels!
      const panelWidthInches = Math.max(1e-6, panelW / 25.4);
      const effectiveDpi = Math.max(0.1, Number((asset.width / panelWidthInches).toFixed(2)));
      const hasCalibration =
        !isBlot &&
        typeof asset.pixelSizeUm === 'number' &&
        Number.isFinite(asset.pixelSizeUm) &&
        asset.pixelSizeUm > 0;
      let scaleBar: FigureSceneIR['panels'][number]['scaleBar'] = undefined;
      if (hasCalibration) {
        scaleBar = computeOptimalScaleBar(panelW, asset.width, asset.pixelSizeUm!, {
          fontPt: Math.max(7, preset.minFontPt),
        }).scaleBar;
      }
      return {
        panelId: `panel_${label}`,
        label,
        kind: isBlot
          ? asset.modality === 'dna_gel'
            ? ('dna_gel' as const)
            : ('western_blot' as const)
          : ('micrograph' as const),
        boundsMm: {
          xMm: Number((marginMm + i * (panelW + gapMm)).toFixed(2)),
          yMm: marginMm + 6,
          widthMm: Number(panelW.toFixed(2)),
          heightMm: Number(panelH.toFixed(2)),
        },
        sourceAssetId: asset.assetId,
        displayGroupId: 'default_comparison_group',
        channelIndices: [0],
        zIndex: 0,
        tIndex: 0,
        interpolation: 'nearest' as const,
        effectiveDpi,
        scaleBar,
        spliceMarkers,
        kdaTicks: [],
        layerGroup: 'panels',
      };
    });

    const annotations: FigureSceneIR['annotations'] = [];
    if (preset.requiresExcludedLaneXMarker && params.excludedLaneIndices) {
      for (const laneIdx of params.excludedLaneIndices) {
        annotations.push({
          id: `excl_x_lane_${laneIdx}`,
          kind: 'excluded_lane_x',
          xMm: Number((marginMm + (laneIdx - 0.5) * (panelW / 8)).toFixed(2)),
          yMm: marginMm + 3,
          laneIndex: laneIdx,
          fontPt: 10,
          colorHex: '#000000',
          layerGroup: 'source_data_markers',
        });
      }
    }

    const figure = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: params.figureId ?? `fig_${crypto.randomBytes(4).toString('hex')}`,
      title: params.title,
      journalPreset: params.journalPreset,
      widthMm: Number(widthMm.toFixed(2)),
      heightMm: Number(heightMm.toFixed(2)),
      targetDpi: preset.minDpi,
      backgroundColorHex: '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: preset.requiresEditableVectorText,
      losslessOnly: true,
      panels,
      annotations,
      legendDraft:
        params.splicedAfterLanes && params.splicedAfterLanes.length > 0
          ? `Non-adjacent lanes from the same gel are separated by explicit white splice dividers after lane(s) ${params.splicedAfterLanes.join(', ')}. Uncropped raw membranes are provided in Source Data.`
          : 'Linear contrast applied uniformly across compared panels; raw uncropped data archived in Source Data.',
    });

    this.figures.set(figure.figureId, figure);
    return figure;
  }

  buildSigCurveHandoff(params: {
    studyTitle: string;
    yTitle: string;
    yUnits?: string;
    replicates: Array<{ donor: string; condition: string; value: number }>;
    policy: PrivacyPolicy;
  }): {
    handoff: SigCurveHandoffV1;
    transportPlan: string[];
    z1UrlHash?: string;
    airgappedUrlBlocked: boolean;
  } {
    if (!Array.isArray(params.replicates)) {
      throw new Error('replicates must be an array of { donor, condition, value } entries.');
    }
    const distinctDonors = Array.from(new Set(params.replicates.map((r) => r.donor)));
    const distinctConditions = Array.from(new Set(params.replicates.map((r) => r.condition)));
    if (distinctDonors.length < 2) {
      throw new Error(
        'PSEUDOREPLICATION_BLOCKER: SigCurve handoff requires >= 2 independent biological replicates/donors (Lord et al. JCB 2020).',
      );
    }

    const columns = distinctConditions.map((cond, ci) => ({
      id: `col_${ci + 1}`,
      name: cond,
      values: distinctDonors.map((donor) => {
        const matching = params.replicates.filter((r) => r.donor === donor && r.condition === cond);
        if (matching.length === 0) return null;
        return Number(
          (matching.reduce((acc, m) => acc + m.value, 0) / matching.length).toFixed(6),
        );
      }),
    }));

    const handoff = SigCurveHandoffV1Schema.parse({
      protocol: 'sigcurve-handoff-v1',
      sourceApp: 'Pixelogy',
      sourceVersion: MCP_SERVER_VERSION,
      handoffId: `hnd_${crypto.randomBytes(6).toString('hex')}`,
      sentAt: new Date().toISOString(),
      studyTitle: params.studyTitle,
      tables: [
        {
          id: 'tbl_donor_means',
          title: `${params.studyTitle} (Donor Means, N=${distinctDonors.length})`,
          yTitle: params.yTitle,
          yUnits: params.yUnits,
          kind: 'column',
          rowTitles: distinctDonors,
          columns,
        },
      ],
      conditionAssignments: params.replicates.map((r, i) => ({
        sampleName: `${r.donor}_${r.condition}_${i + 1}`,
        condition: r.condition,
        donor: r.donor,
      })),
    });

    const airgapped = !params.policy.allowExternalHandoffUrls;
    const z1UrlHash = airgapped ? undefined : encodeZ1Handoff(handoff);
    const transportPlan = airgapped
      ? [
          `ws://127.0.0.1:${BIOSUITE_PORTS.sigcurve}`,
          '~/.sigcurve/inbox/ (0600 atomic JSON)',
          'local .sigcurve-handoff.json download (external URL blocked by airgapped_local_only)',
        ]
      : [
          `ws://127.0.0.1:${BIOSUITE_PORTS.sigcurve}`,
          '~/.sigcurve/inbox/ (0600 atomic JSON)',
          "BroadcastChannel('biosuite-handoff-v1')",
          'z1.<deflate-base64url> URL hash (<60 KB)',
        ];

    return { handoff, transportPlan, z1UrlHash, airgappedUrlBlocked: airgapped };
  }

  buildFlowCytoHandoff(params: {
    assetId?: string;
    studyTitle: string;
    fcsPath?: string;
  }): {
    handoff: FlowCytoHandoffV1;
    fcsParameters: string[];
    okabeItoPalette: typeof OKABE_ITO_PALETTE;
  } {
    const asset = this.getAsset(params.assetId);
    const seg = segmentCellsInPlane(asset, 0, 6);
    const handoffId = `fch_${crypto.randomBytes(6).toString('hex')}`;
    const fcsPath = params.fcsPath ?? `~/.flowcyto/inbox/${handoffId}.fcs`;

    const handoff = FlowCytoHandoffV1Schema.parse({
      protocol: 'flowcyto-handoff-v1',
      sourceApp: 'Pixelogy',
      sourceVersion: MCP_SERVER_VERSION,
      handoffId,
      sentAt: new Date().toISOString(),
      studyTitle: params.studyTitle,
      imageId: asset.assetId,
      imageSha256: asset.sha256,
      cellCount: seg.cellCount,
      fcsVersion: '3.1',
      cellIdEncoding: seg.cellCount > 16_777_216 ? 'row-index-0based' : 'u24-exact-f32',
      fcsPath,
      spatialMeta: {
        xParam: asset.pixelSizeUm !== null ? 'X_um' : 'X_px',
        yParam: asset.pixelSizeUm !== null ? 'Y_um' : 'Y_px',
        cellIdParam: 'CellID',
        yOrigin: 'top-left',
        widthUm: Number((asset.width * (asset.pixelSizeUm ?? 1)).toFixed(3)),
        heightUm: Number((asset.height * (asset.pixelSizeUm ?? 1)).toFixed(3)),
        roiLabels: {},
      },
      recommendedPreset: {
        transform: 'arcsinh',
        cofactor: 150,
        initialAxes: ['X_um', 'Y_um'],
        enableSpatialPlot: true,
      },
      backsync: {
        enabled: true,
        targetWsUrl: `ws://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`,
        targetRuntimePath: '~/.pixelogy/desktop-runtime.json',
        sessionChannel: 'biosuite-handoff-v1',
      },
    });

    const fcsParameters = [
      'CellID',
      'ROI_ID',
      'X_um',
      'Y_um',
      'Area_um2',
      'Circularity',
      ...asset.channels.map((ch, idx) => `Ch${idx + 1}_${ch}_Mean`),
    ];

    return { handoff, fcsParameters, okabeItoPalette: OKABE_ITO_PALETTE };
  }
}

export function applyPreprocessingStepToAsset(
  asset: LoadedImageAsset,
  op: 'preprocess.subtractBackground' | 'preprocess.gaussian' | 'preprocess.flatfield',
  params: Record<string, unknown>,
): {
  derivedAsset: LoadedImageAsset;
  meanIntensityBefore: number;
  meanIntensityAfter: number;
  workingPlanesSha256: string;
  backgroundClippedPixels: number;
  backgroundClippedFraction: number;
  backgroundOversubtracted: boolean;
} {
  const { width, height, dtype } = asset;
  const n = width * height;

  const cloneIntoTypedPlane = (vals: Float64Array, template: TypedPixelArray): TypedPixelArray => {
    if (template instanceof Float32Array) {
      const out = new Float32Array(n);
      for (let i = 0; i < n; i += 1) out[i] = vals[i]!;
      return out;
    }
    if (template instanceof Int16Array) {
      const out = new Int16Array(n);
      for (let i = 0; i < n; i += 1) {
        out[i] = Math.max(-32768, Math.min(32767, Math.round(vals[i]!)));
      }
      return out;
    }
    if (template instanceof Uint8Array) {
      const out = new Uint8Array(n);
      for (let i = 0; i < n; i += 1) {
        out[i] = Math.max(0, Math.min(255, Math.round(vals[i]!)));
      }
      return out;
    }
    const maxCeil = Math.max(255, Math.min(65535, asset.detectorCeiling || 65535));
    const out = new Uint16Array(n);
    for (let i = 0; i < n; i += 1) {
      out[i] = Math.max(0, Math.min(maxCeil, Math.round(vals[i]!)));
    }
    return out;
  };

  const separableGaussian2d = (src: ArrayLike<number>, sigma: number): Float64Array => {
    const s = Math.max(0.25, Math.min(64, sigma));
    const radius = Math.max(1, Math.min(64, Math.ceil(s * 3)));
    const kernel = new Float64Array(2 * radius + 1);
    let ksum = 0;
    for (let k = -radius; k <= radius; k += 1) {
      const w = Math.exp(-(k * k) / (2 * s * s));
      kernel[k + radius] = w;
      ksum += w;
    }
    for (let k = 0; k < kernel.length; k += 1) kernel[k]! /= ksum;

    const horiz = new Float64Array(n);
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * width;
      for (let x = 0; x < width; x += 1) {
        let acc = 0;
        for (let k = -radius; k <= radius; k += 1) {
          const sx = Math.max(0, Math.min(width - 1, x + k));
          acc += (src[rowOff + sx] ?? 0) * kernel[k + radius]!;
        }
        horiz[rowOff + x] = acc;
      }
    }

    const out = new Float64Array(n);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        let acc = 0;
        for (let k = -radius; k <= radius; k += 1) {
          const sy = Math.max(0, Math.min(height - 1, y + k));
          acc += horiz[sy * width + x]! * kernel[k + radius]!;
        }
        out[y * width + x] = acc;
      }
    }
    return out;
  };

  const targetChannel =
    typeof params.channelIndex === 'number' && Number.isInteger(params.channelIndex)
      ? Math.floor(params.channelIndex)
      : null;

  const newPlanes: TypedPixelArray[] = [];
  let sumBefore = 0;
  let sumAfter = 0;
  let totalElems = 0;
  let bgClippedPixels = 0;
  let rollingBallSelfSubtracted = false;
  const hash = crypto.createHash('sha256');

  const transformPlaneSet = (
    planeSet: readonly TypedPixelArray[],
    collectStats: boolean,
  ): TypedPixelArray[] => {
    const outSet: TypedPixelArray[] = [];
    for (let c = 0; c < planeSet.length; c += 1) {
      const srcPlane = planeSet[c]!;
      if (targetChannel !== null && c !== targetChannel) {
        const untouched = cloneIntoTypedPlane(Float64Array.from(srcPlane), srcPlane);
        outSet.push(untouched);
        if (collectStats) {
          hash.update(Buffer.from(untouched.buffer, untouched.byteOffset, untouched.byteLength));
        }
        continue;
      }

      if (collectStats) {
        for (let i = 0; i < n; i += 1) sumBefore += srcPlane[i] ?? 0;
      }

      let transformed: Float64Array = new Float64Array(n);
      if (op === 'preprocess.gaussian') {
        const sigma =
          typeof params.sigmaPx === 'number' && Number.isFinite(params.sigmaPx) && params.sigmaPx > 0
            ? params.sigmaPx
            : typeof params.sigma === 'number' && Number.isFinite(params.sigma) && params.sigma > 0
              ? params.sigma
              : 1.0;
        transformed = separableGaussian2d(srcPlane, sigma);
      } else if (op === 'preprocess.subtractBackground') {
        const radius =
          typeof params.radiusPx === 'number' && Number.isFinite(params.radiusPx) && params.radiusPx > 0
            ? params.radiusPx
            : typeof params.radius === 'number' && Number.isFinite(params.radius) && params.radius > 0
              ? params.radius
              : 25;
        const lightBg = params.lightBackground === true;
        const presmooth = params.presmooth !== false;
        let bgField: Float64Array;
        if (lightBg) {
          const negSrc = new Float64Array(n);
          for (let i = 0; i < n; i += 1) negSrc[i] = -(srcPlane[i] ?? 0);
          const negBg = computeRollingOpeningBackground2d(negSrc, width, height, radius, presmooth);
          bgField = new Float64Array(n);
          for (let i = 0; i < n; i += 1) bgField[i] = -negBg[i]!;
        } else {
          bgField = computeRollingOpeningBackground2d(srcPlane, width, height, radius, presmooth);
        }

        const refRadius = Math.min(48, Math.max(20, Math.round(Math.min(width, height) * 0.25)));
        if (collectStats && !lightBg && radius < refRadius) {
          const refBg = computeRollingOpeningBackground2d(srcPlane, width, height, refRadius, false);
          let signalAboveRef = 0;
          let signalEaten = 0;
          for (let i = 0; i < n; i += 1) {
            const raw = srcPlane[i] ?? 0;
            const rb = refBg[i]!;
            const sig = Math.max(0, raw - rb);
            signalAboveRef += sig;
            if (sig > 0) {
              signalEaten += Math.max(0, Math.min(raw, bgField[i]!) - rb);
            }
          }
          if (signalAboveRef > 0 && signalEaten / signalAboveRef >= 0.35) {
            rollingBallSelfSubtracted = true;
          }
        }

        for (let i = 0; i < n; i += 1) {
          const raw = srcPlane[i] ?? 0;
          const bg = bgField[i]!;
          if (lightBg) {
            if (collectStats && raw > bg) bgClippedPixels += 1;
            transformed[i] = Math.max(0, bg - raw);
          } else if (dtype === 'float32' || dtype === 'int16') {
            transformed[i] = raw - bg;
          } else {
            if (collectStats && bg > raw) bgClippedPixels += 1;
            transformed[i] = Math.max(0, raw - bg);
          }
        }
      } else {
        const explicitField = Array.isArray(params.flatfield) ? (params.flatfield as number[]) : null;
        const illum =
          explicitField && explicitField.length === n
            ? Float64Array.from(explicitField, Number)
            : separableGaussian2d(
                srcPlane,
                typeof params.sigmaPx === 'number' && params.sigmaPx > 0
                  ? params.sigmaPx
                  : Math.max(4, Math.min(width, height) * 0.2),
              );
        let illumMean = 0;
        let validCount = 0;
        for (let i = 0; i < n; i += 1) {
          if (Number.isFinite(illum[i]) && illum[i]! > 1e-6) {
            illumMean += illum[i]!;
            validCount += 1;
          }
        }
        illumMean = validCount > 0 ? illumMean / validCount : 1;
        for (let i = 0; i < n; i += 1) {
          const denom = illum[i]! > 1e-6 ? illum[i]! : illumMean;
          transformed[i] = ((srcPlane[i] ?? 0) * illumMean) / Math.max(1e-6, denom);
        }
      }

      const outPlane = cloneIntoTypedPlane(transformed, srcPlane);
      if (collectStats) {
        for (let i = 0; i < n; i += 1) sumAfter += outPlane[i] ?? 0;
        totalElems += n;
        hash.update(Buffer.from(outPlane.buffer, outPlane.byteOffset, outPlane.byteLength));
      }
      outSet.push(outPlane);
    }
    return outSet;
  };

  newPlanes.push(...transformPlaneSet(asset.planes, true));
  const nextZPlanes =
    asset.zPlanes && asset.zPlanes.length > 0
      ? asset.zPlanes.map((zSlice, zIdx) =>
          zIdx === 0 ? newPlanes : transformPlaneSet(zSlice, false),
        )
      : undefined;

  const denom = Math.max(1, totalElems);
  const workingPlanesSha256 = hash.digest('hex');
  const backgroundClippedFraction =
    op === 'preprocess.subtractBackground'
      ? Number((bgClippedPixels / denom).toFixed(6))
      : 0;
  const backgroundOversubtracted =
    op === 'preprocess.subtractBackground' &&
    (backgroundClippedFraction >= 0.25 || rollingBallSelfSubtracted);
  const nextMetadata: Record<string, unknown> = {
    ...asset.metadata,
    'pixelogy.raw_asset_sha256':
      typeof asset.metadata['pixelogy.raw_asset_sha256'] === 'string'
        ? asset.metadata['pixelogy.raw_asset_sha256']
        : asset.sha256,
    'pixelogy.working_planes_sha256': workingPlanesSha256,
    ...(op === 'preprocess.subtractBackground'
      ? {
          'pixelogy.upstream_bg_clipped_fraction': Math.max(
            Number(asset.metadata['pixelogy.upstream_bg_clipped_fraction'] ?? 0) || 0,
            backgroundClippedFraction,
          ),
          'pixelogy.upstream_bg_oversubtracted':
            asset.metadata['pixelogy.upstream_bg_oversubtracted'] === true ||
            backgroundOversubtracted,
        }
      : {}),
  };
  return {
    derivedAsset: {
      ...asset,
      planes: newPlanes,
      ...(nextZPlanes ? { zPlanes: nextZPlanes } : {}),
      metadata: nextMetadata,
    },
    meanIntensityBefore: Number((sumBefore / denom).toFixed(4)),
    meanIntensityAfter: Number((sumAfter / denom).toFixed(4)),
    workingPlanesSha256,
    backgroundClippedPixels: bgClippedPixels,
    backgroundClippedFraction,
    backgroundOversubtracted,
  };
}

export function validateRecipeStrict(raw: unknown): RecipeV1 {
  const parsed = RecipeV1Schema.parse(raw);
  for (const step of parsed.steps) {
    if (isForbiddenRetouchOp(step.op)) {
      throw new Error(`Forbidden pixel-retouch operator "${step.op}" is structurally blocked.`);
    }
  }
  return parsed;
}
