import {
  FigureAnnotation,
  FigurePanel,
  FigureSceneIR,
  FigureSceneIRSchema,
  JOURNAL_PRESETS,
  JournalPreset,
  JournalPresetId,
  OKABE_ITO_PALETTE,
  RectMm,
  ScaleBarSpec,
  SourceCropPx,
  SpliceMarkerSpec,
} from '@pixelogy/data';
import { deepClone } from './utils/hash.js';
import { PIXELOGY_VERSION } from './version.js';

// ---------------------------------------------------------------------------
// Errors & Types
// ---------------------------------------------------------------------------

export class StructuralSpliceError extends Error {
  readonly code = 'STRUCTURAL_SPLICE_NON_REMOVABLE';

  constructor(message: string) {
    super(message);
    this.name = 'StructuralSpliceError';
  }
}

export type ColumnSpan = 'single' | 'oneAndHalf' | 'double';

export interface BlotLaneSelection {
  /** 1-based lane index on the source gel/membrane */
  laneIndex: number;
  sourceGelId: string;
  sampleLabel?: string;
  widthPx?: number;
}

export interface SpliceComputationResult {
  markers: SpliceMarkerSpec[];
  spliced: boolean;
  hasCrossGelSplice: boolean;
  excludedLaneIndices: number[];
  disclosureText?: string;
}

export interface AddPanelInput {
  panelId: string;
  kind: FigurePanel['kind'];
  boundsMm?: RectMm;
  sourceAssetId?: string;
  displayGroupId?: string;
  sourceCropPx?: SourceCropPx;
  channelIndices?: number[];
  zIndex?: number;
  tIndex?: number;
  interpolation?: FigurePanel['interpolation'];
  effectiveDpi?: number;
  insetParentId?: string;
  scaleBar?: ScaleBarSpec;
  kdaTicks?: FigurePanel['kdaTicks'];
  layerGroup?: string;
}

export interface AddBlotStripPanelInput extends Omit<AddPanelInput, 'kind'> {
  kind?: 'western_blot' | 'dna_gel';
  targetProtein: string;
  expectedKda?: number;
  lanes: BlotLaneSelection[];
  /** Total lanes present on the original uncropped membrane (used to identify excluded lanes) */
  totalLanesOnRawGel?: number;
  bandHeightPx?: number;
  cropMarginAbovePx?: number;
  cropMarginBelowPx?: number;
  sameGelSpliceStyle?: 'white_gap_2pt' | 'black_line_1pt' | 'dashed_black_1pt';
}

export interface BlotStripResult {
  panel: FigurePanel;
  splice: SpliceComputationResult;
  marginAboveBw?: number;
  marginBelowBw?: number;
  cropMarginSeverity: 'ok' | 'warning' | 'error';
  cropMarginMessage?: string;
}

export interface SplitChannelGridInput {
  gridId: string;
  sourceAssetId: string;
  sourceCropPx?: SourceCropPx;
  channels: Array<{
    channelIndex: number;
    name: string;
    mergeColorHex: string;
    displayGroupId: string;
    /** Jambor 2021 & QUAREP-LiMi default: grayscale single channels */
    grayscaleSingle?: boolean;
  }>;
  originMm?: { xMm: number; yMm: number };
  cellWidthMm?: number;
  cellHeightMm?: number;
  gapMm?: number;
  includeMerge?: boolean;
  scaleBar?: ScaleBarSpec;
}

export interface ZoomedInsetInput {
  parentPanelId: string;
  insetPanelId: string;
  parentCropPx: SourceCropPx;
  insetCropPx: SourceCropPx;
  insetBoundsMm: RectMm;
  physicalSizeUmPerPx?: number;
  roiColorHex?: string;
  showLeaderLines?: boolean;
}

export interface PreflightIssue {
  severity: 'error' | 'warning' | 'info';
  code: string;
  message: string;
  panelId?: string;
}

export interface FigurePreflightReport {
  journalPreset: JournalPresetId;
  passed: boolean;
  errors: PreflightIssue[];
  warnings: PreflightIssue[];
  infos: PreflightIssue[];
}

export interface RawMembraneSourceSpec {
  assetId: string;
  uri: string;
  sha256: string;
  dtype: string;
  widthPx: number;
  heightPx: number;
  instrument?: string;
  exposureMs?: number;
  detectorCeiling: number;
  saturatedPixels: number;
  displayMin: number;
  displayMax: number;
  gamma: number;
  invert: boolean;
  rotationDeg?: number;
  /** Shared ID when a single membrane was physically cut horizontally prior to antibody hybridization */
  parentMembraneId?: string;
  cutPriorToHybridization?: boolean;
  cutKdaCoordinates?: number[];
  /** 1-based lane geometry on the full uncropped raw scan */
  allLanes: Array<{
    laneIndex: number;
    sampleLabel: string;
    xCenterPx: number;
    widthPx: number;
  }>;
  kdaLadder?: Array<{ value: number; unit: 'kDa' | 'bp'; yPx: number }>;
  normalizationMethod?: 'TPN_stainfree' | 'TPN_ponceau' | 'HKP_validated' | 'HKP_unvalidated';
}

export interface RawMembranePanelLink {
  mainPanelId: string;
  mainPanelLabel: string;
  targetName: string;
  expectedKda?: number;
  sourceAssetId: string;
  sourceCropPx: SourceCropPx;
  includedLanes: number[];
  spliced: boolean;
  crossGelSplice?: boolean;
}

export interface LinearAdjustmentLogEntry {
  assetId: string;
  uri: string;
  sha256: string;
  dtype: string;
  displayMin: number;
  displayMax: number;
  gamma: number;
  invert: boolean;
  rotationDeg: number;
  saturatedPixels: number;
  detectorCeiling: number;
  saturationPassed: boolean;
  cutPriorToHybridization: boolean;
  parentMembraneId?: string;
  linkedPanels: string[];
  excludedLanes: number[];
  spliced: boolean;
}

export interface SourceDataPackageManifest {
  journalPreset: JournalPresetId;
  recommendedMainFilename: string;
  recommendedSourceDataFilename: string;
  plosExcludedLaneXEnforced: boolean;
  dualLayerZipRequired: boolean;
  entries: Array<{
    assetId: string;
    uri: string;
    sha256: string;
    sheetId: string;
    linkedPanelLabels: string[];
    excludedLanes: number[];
  }>;
}

export interface UncroppedSourceDataPackage {
  mainFigure: FigureSceneIR;
  sourceDataSheets: FigureSceneIR[];
  linearAdjustmentLog: LinearAdjustmentLogEntry[];
  manifest: SourceDataPackageManifest;
  methodsBoilerplate: string;
}

// ---------------------------------------------------------------------------
// Panel Labeling & Scale Bar Math
// ---------------------------------------------------------------------------

/**
 * Auto panel labeling matching exact publisher conventions:
 * - Nature Portfolio (`lowercase_bold`): `a, b, c, ..., z, aa, ab`
 * - Cell / Science / JBC / EMBO / eLife / PLOS (`uppercase_bold`): `A, B, C, ..., Z, AA, AB`
 */
export function formatPanelLabel(index: number, presetId: JournalPresetId): string {
  if (!Number.isInteger(index) || index < 0) {
    throw new RangeError(`Panel index must be a non-negative integer; received ${index}.`);
  }
  const preset = JOURNAL_PRESETS[presetId];
  let n = index;
  let letters = '';
  do {
    letters = String.fromCharCode(97 + (n % 26)) + letters;
    n = Math.floor(n / 26) - 1;
  } while (n >= 0);

  return preset.panelLabelCase === 'lowercase_bold' ? letters : letters.toUpperCase();
}

export function resolveColumnWidthMm(preset: JournalPreset, span: ColumnSpan): number {
  if (span === 'single') return preset.columnWidthsMm.single;
  if (span === 'oneAndHalf') {
    return preset.columnWidthsMm.oneAndHalf ?? Math.round((preset.columnWidthsMm.single + preset.columnWidthsMm.double) / 2);
  }
  return preset.columnWidthsMm.double;
}

/**
 * Selects a clean human-readable scale bar length targeting ~16% of panel width (12–20% ideal).
 */
export function computeOptimalScaleBar(
  panelWidthMm: number,
  cropWidthPx: number,
  physicalSizeUmPerPx: number,
  options?: { colorHex?: string; fontPt?: number; position?: ScaleBarSpec['position'] },
): { scaleBar: ScaleBarSpec; barWidthMm: number; fractionOfPanel: number } {
  if (
    !Number.isFinite(panelWidthMm) ||
    panelWidthMm <= 0 ||
    !Number.isFinite(cropWidthPx) ||
    cropWidthPx <= 0 ||
    !Number.isFinite(physicalSizeUmPerPx) ||
    physicalSizeUmPerPx <= 0
  ) {
    throw new RangeError(
      'panelWidthMm, cropWidthPx, and physicalSizeUmPerPx must be finite positive numbers.',
    );
  }

  const fovUm = cropWidthPx * physicalSizeUmPerPx;
  const minBarMm = 0.5;
  const maxBarMm = panelWidthMm * 0.9;
  if (maxBarMm < minBarMm) {
    throw new RangeError(
      `panelWidthMm (${panelWidthMm} mm) is too narrow to render a calibrated scale bar (>= ${minBarMm} mm).`,
    );
  }
  const targetUm = fovUm * 0.16;
  const minUm = fovUm * (minBarMm / panelWidthMm);
  const maxUm = fovUm * (maxBarMm / panelWidthMm);
  const minExp = Math.floor(Math.log10(minUm)) - 1;
  const maxExp = Math.ceil(Math.log10(maxUm)) + 1;

  let bestUm: number | null = null;
  let bestDelta = Infinity;
  for (let exp = minExp; exp <= maxExp; exp += 1) {
    const base = Math.pow(10, exp);
    for (const mult of [1, 2, 5]) {
      const candidate = Number((mult * base).toPrecision(12));
      if (!(candidate > 0) || !Number.isFinite(candidate)) continue;
      const candMm = panelWidthMm * (candidate / fovUm);
      if (candMm < minBarMm || candMm > maxBarMm) continue;
      const delta = Math.abs(Math.log10(candidate / targetUm));
      if (delta < bestDelta) {
        bestDelta = delta;
        bestUm = candidate;
      }
    }
  }
  if (bestUm === null) {
    throw new RangeError(
      `FOV (${fovUm} um across ${panelWidthMm} mm) has no representable 1/2/5 calibrated scale bar in [${minBarMm}, ${maxBarMm}] mm.`,
    );
  }

  let physicalLength = Number(bestUm.toPrecision(6));
  let unit: ScaleBarSpec['unit'] = 'um';
  if (bestUm < 1) {
    physicalLength = Number((bestUm * 1000).toPrecision(6));
    unit = 'nm';
  } else if (bestUm >= 1000) {
    physicalLength = Number((bestUm / 1000).toPrecision(6));
    unit = 'mm';
  }

  const fractionOfPanel = bestUm / fovUm;
  const barWidthMm = Number((panelWidthMm * fractionOfPanel).toFixed(3));

  return {
    scaleBar: {
      physicalLength,
      unit,
      physicalSizeUmPerPx,
      barHeightMm: 0.8,
      position: options?.position ?? 'bottom_right',
      colorHex: options?.colorHex ?? '#FFFFFF',
      showLabel: true,
      fontPt: options?.fontPt ?? 7,
    },
    barWidthMm,
    fractionOfPanel,
  };
}

// ---------------------------------------------------------------------------
// Structural Non-Removable Blot Splice Engine
// ---------------------------------------------------------------------------

/**
 * Computes mandatory, structurally non-removable splice markers whenever
 * non-adjacent lanes (`lane[i+1] !== lane[i] + 1`) or cross-gel lanes are juxtaposed.
 */
export function computeStructuralSpliceMarkers(
  lanes: BlotLaneSelection[],
  panelWidthMm: number,
  options?: {
    totalLanesOnRawGel?: number;
    sameGelStyle?: 'white_gap_2pt' | 'black_line_1pt' | 'dashed_black_1pt';
  },
): SpliceComputationResult {
  const markers: SpliceMarkerSpec[] = [];
  if (lanes.length === 0) {
    return {
      markers,
      spliced: false,
      hasCrossGelSplice: false,
      excludedLaneIndices: [],
    };
  }

  const weights = lanes.map((l) => (l.widthPx && l.widthPx > 0 ? l.widthPx : 1));
  const totalWeight = weights.reduce((acc, w) => acc + w, 0);
  let cumulativeWeight = 0;
  let hasCrossGelSplice = false;

  for (let i = 0; i < lanes.length - 1; i += 1) {
    const curr = lanes[i]!;
    const next = lanes[i + 1]!;
    cumulativeWeight += weights[i]!;

    const sameGel = curr.sourceGelId === next.sourceGelId;
    const isAdjacent = sameGel && next.laneIndex === curr.laneIndex + 1;

    if (!isAdjacent) {
      if (!sameGel) hasCrossGelSplice = true;
      const xOffsetMm = Number(((cumulativeWeight / totalWeight) * panelWidthMm).toFixed(3));
      markers.push({
        afterLaneIndex: curr.laneIndex,
        xOffsetMm,
        style: sameGel ? (options?.sameGelStyle ?? 'white_gap_2pt') : 'double_border_cross_gel',
        crossGel: !sameGel,
      });
    }
  }

  // Compute excluded lanes for primary source gel
  const primaryGelId = lanes[0]!.sourceGelId;
  const includedSet = new Set(
    lanes.filter((l) => l.sourceGelId === primaryGelId).map((l) => l.laneIndex),
  );
  const maxLane = Math.max(
    options?.totalLanesOnRawGel ?? 0,
    ...Array.from(includedSet),
  );
  const excludedLaneIndices: number[] = [];
  for (let idx = 1; idx <= maxLane; idx += 1) {
    if (!includedSet.has(idx)) {
      excludedLaneIndices.push(idx);
    }
  }

  let disclosureText: string | undefined;
  if (markers.length > 0) {
    if (hasCrossGelSplice) {
      disclosureText =
        'Lanes from separate gels/membranes are separated by double borders and were processed under matched linear conditions; full uncropped source membranes are provided in Source Data.';
    } else {
      const omitted = excludedLaneIndices.length > 0
        ? ` (omitted lane${excludedLaneIndices.length > 1 ? 's' : ''} ${excludedLaneIndices.join(', ')})`
        : '';
      disclosureText =
        `Non-adjacent lanes from the same gel${omitted} were juxtaposed as indicated by the vertical splice divider; full uncropped membranes with molecular weight markers are provided in Source Data.`;
    }
  }

  return {
    markers,
    spliced: markers.length > 0,
    hasCrossGelSplice,
    excludedLaneIndices,
    disclosureText,
  };
}

// ---------------------------------------------------------------------------
// Interactive Millimeter/Point FigureSceneIR Composer
// ---------------------------------------------------------------------------

export interface CreateFigureOptions {
  figureId: string;
  title: string;
  journalPreset: JournalPresetId;
  columnSpan?: ColumnSpan;
  heightMm?: number;
  targetDpi?: number;
  backgroundColorHex?: string;
}

export class FigureComposer {
  private scene: FigureSceneIR;
  private readonly panelLanes = new Map<string, BlotLaneSelection[]>();
  private readonly panelExcludedLanes = new Map<string, number[]>();

  constructor(options: CreateFigureOptions) {
    const preset = JOURNAL_PRESETS[options.journalPreset];
    const widthMm = resolveColumnWidthMm(preset, options.columnSpan ?? 'double');
    const requestedHeight = options.heightMm ?? Math.min(120, preset.maxHeightMm);
    const heightMm = Math.min(requestedHeight, preset.maxHeightMm);
    const rawDpi = options.targetDpi ?? preset.minDpi;
    const targetDpi = preset.maxDpi ? Math.min(Math.max(rawDpi, preset.minDpi), preset.maxDpi) : Math.max(rawDpi, preset.minDpi);

    this.scene = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: options.figureId,
      title: options.title,
      journalPreset: options.journalPreset,
      widthMm,
      heightMm,
      targetDpi,
      backgroundColorHex: options.backgroundColorHex ?? '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: preset.requiresEditableVectorText,
      losslessOnly: true,
      panels: [],
      annotations: [],
    });
  }

  getPreset(): JournalPreset {
    return JOURNAL_PRESETS[this.scene.journalPreset];
  }

  toSceneIR(): FigureSceneIR {
    return FigureSceneIRSchema.parse(deepClone(this.scene));
  }

  addPanel(input: AddPanelInput): FigurePanel {
    if (this.scene.panels.some((p) => p.panelId === input.panelId)) {
      throw new Error(
        `Duplicate panelId "${input.panelId}": every panel in a FigureSceneIR must have a unique panelId.`,
      );
    }
    const preset = this.getPreset();
    const label = formatPanelLabel(this.scene.panels.length, this.scene.journalPreset);
    const boundsMm = input.boundsMm ?? this.computeNextGridBounds();

    const panel: FigurePanel = {
      panelId: input.panelId,
      label,
      kind: input.kind,
      boundsMm,
      sourceAssetId: input.sourceAssetId,
      displayGroupId: input.displayGroupId,
      sourceCropPx: input.sourceCropPx,
      channelIndices: input.channelIndices ?? [0],
      zIndex: input.zIndex ?? 0,
      tIndex: input.tIndex ?? 0,
      interpolation: input.interpolation ?? 'nearest',
      effectiveDpi: input.effectiveDpi ?? this.scene.targetDpi,
      insetParentId: input.insetParentId,
      scaleBar: input.scaleBar,
      spliceMarkers: [],
      kdaTicks: input.kdaTicks ?? [],
      layerGroup: input.layerGroup ?? 'panels',
    };

    this.scene.panels.push(panel);
    this.syncPanelLabelAnnotations(preset);
    return deepClone(panel);
  }

  /**
   * Add a Western blot or DNA gel strip panel with structurally enforced,
   * non-removable splice markers whenever non-adjacent or cross-gel lanes are juxtaposed.
   */
  addBlotStripPanel(input: AddBlotStripPanelInput): BlotStripResult {
    if (this.scene.panels.some((p) => p.panelId === input.panelId)) {
      throw new Error(
        `Duplicate panelId "${input.panelId}": every panel in a FigureSceneIR must have a unique panelId.`,
      );
    }
    const preset = this.getPreset();
    const boundsMm = input.boundsMm ?? this.computeNextGridBounds();
    const splice = computeStructuralSpliceMarkers(input.lanes, boundsMm.widthMm, {
      totalLanesOnRawGel: input.totalLanesOnRawGel,
      sameGelStyle: input.sameGelSpliceStyle ?? 'white_gap_2pt',
    });

    const label = formatPanelLabel(this.scene.panels.length, this.scene.journalPreset);
    const panel: FigurePanel = {
      panelId: input.panelId,
      label,
      kind: input.kind ?? 'western_blot',
      boundsMm,
      sourceAssetId: input.sourceAssetId,
      displayGroupId: input.displayGroupId,
      sourceCropPx: input.sourceCropPx,
      channelIndices: input.channelIndices ?? [0],
      zIndex: input.zIndex ?? 0,
      tIndex: input.tIndex ?? 0,
      interpolation: input.interpolation ?? 'nearest',
      effectiveDpi: input.effectiveDpi ?? this.scene.targetDpi,
      scaleBar: input.scaleBar,
      spliceMarkers: splice.markers,
      kdaTicks: input.kdaTicks ?? [],
      layerGroup: input.layerGroup ?? 'blot_panels',
    };

    this.scene.panels.push(panel);
    this.panelLanes.set(panel.panelId, deepClone(input.lanes));
    this.panelExcludedLanes.set(panel.panelId, [...splice.excludedLaneIndices]);

    // Add clean target protein label to left/top of strip
    this.scene.annotations.push({
      id: `ann_target_${panel.panelId}`,
      kind: 'text',
      xMm: boundsMm.xMm,
      yMm: Math.max(2, boundsMm.yMm - 2.2),
      text: input.expectedKda ? `${input.targetProtein} (${input.expectedKda} kDa)` : input.targetProtein,
      fontFamily: preset.allowedFonts[0] ?? 'Arial',
      fontPt: Math.max(preset.minFontPt, Math.min(preset.maxFontPt, 7)),
      bold: false,
      colorHex: '#000000',
      layerGroup: 'annotations',
    });

    if (splice.disclosureText) {
      const prefix = this.scene.legendDraft ? `${this.scene.legendDraft} ` : '';
      this.scene.legendDraft = `${prefix}Panel ${label} (${input.targetProtein}): ${splice.disclosureText}`;
    }

    this.syncPanelLabelAnnotations(preset);

    // Evaluate band-width cropping margin guardrail (Nature/JBC ~5 BW warn, <2.5 BW error)
    let marginAboveBw: number | undefined;
    let marginBelowBw: number | undefined;
    let cropMarginSeverity: 'ok' | 'warning' | 'error' = 'ok';
    let cropMarginMessage: string | undefined;

    if (
      input.bandHeightPx &&
      input.bandHeightPx > 0 &&
      input.cropMarginAbovePx !== undefined &&
      input.cropMarginBelowPx !== undefined
    ) {
      marginAboveBw = Number((input.cropMarginAbovePx / input.bandHeightPx).toFixed(2));
      marginBelowBw = Number((input.cropMarginBelowPx / input.bandHeightPx).toFixed(2));
      const minBw = Math.min(marginAboveBw, marginBelowBw);
      if (minBw < preset.minCropBandWidthsError) {
        cropMarginSeverity = 'error';
        cropMarginMessage = `Tight blot crop (${minBw} BW < ${preset.minCropBandWidthsError} BW error threshold for ${preset.displayName}).`;
      } else if (minBw < preset.minCropBandWidthsWarning) {
        cropMarginSeverity = 'warning';
        cropMarginMessage = `Blot crop margin (${minBw} BW) is below recommended ${preset.minCropBandWidthsWarning} BW context.`;
      }
    }

    return {
      panel: deepClone(panel),
      splice,
      marginAboveBw,
      marginBelowBw,
      cropMarginSeverity,
      cropMarginMessage,
    };
  }

  /**
   * Structurally blocks removing a splice divider from a panel whose lanes remain
   * non-adjacent or from separate gels (prevents unmarked gel splicing by construction).
   */
  removeSpliceMarker(panelId: string, afterLaneIndex: number): void {
    const lanes = this.panelLanes.get(panelId);
    const panel = this.scene.panels.find((p) => p.panelId === panelId);
    if (!panel) {
      throw new Error(`Panel "${panelId}" not found.`);
    }
    if (lanes) {
      const recomputed = computeStructuralSpliceMarkers(lanes, panel.boundsMm.widthMm);
      if (recomputed.markers.some((m) => m.afterLaneIndex === afterLaneIndex)) {
        throw new StructuralSpliceError(
          `Splice divider after lane ${afterLaneIndex} on panel "${panelId}" is structurally non-removable while non-adjacent or cross-gel lanes are juxtaposed.`,
        );
      }
    }
    panel.spliceMarkers = panel.spliceMarkers.filter((m) => m.afterLaneIndex !== afterLaneIndex);
  }

  /**
   * Generates a QUAREP-LiMi / Jambor 2021 compliant split-channel + merge grid
   * defaulting to grayscale single channels with colored headers and linked DisplayGroups.
   */
  addSplitChannelGrid(input: SplitChannelGridInput): FigurePanel[] {
    const preset = this.getPreset();
    const includeMerge = input.includeMerge ?? true;
    const totalCols = input.channels.length + (includeMerge ? 1 : 0);
    const gapMm = input.gapMm ?? 2.5;
    const originX = input.originMm?.xMm ?? 6;
    const originY = input.originMm?.yMm ?? 10;
    const availW = this.scene.widthMm - originX * 2 - gapMm * (totalCols - 1);
    const cellW = input.cellWidthMm ?? Number((availW / totalCols).toFixed(2));
    const cellH = input.cellHeightMm ?? cellW;

    const created: FigurePanel[] = [];
    for (let i = 0; i < input.channels.length; i += 1) {
      const ch = input.channels[i]!;
      const xMm = Number((originX + i * (cellW + gapMm)).toFixed(2));
      const panel = this.addPanel({
        panelId: `${input.gridId}_ch${ch.channelIndex}`,
        kind: 'split_channel_grid',
        boundsMm: { xMm, yMm: originY, widthMm: cellW, heightMm: cellH },
        sourceAssetId: input.sourceAssetId,
        displayGroupId: ch.displayGroupId,
        sourceCropPx: input.sourceCropPx,
        channelIndices: [ch.channelIndex],
        scaleBar: i === 0 ? input.scaleBar : undefined,
        layerGroup: 'split_channel_grid',
      });
      created.push(panel);

      this.scene.annotations.push({
        id: `ann_ch_hdr_${panel.panelId}`,
        kind: 'text',
        xMm,
        yMm: Math.max(2, originY - 2.0),
        text: `${ch.name}${(ch.grayscaleSingle ?? true) ? ' (Gray)' : ''}`,
        fontFamily: preset.allowedFonts[0] ?? 'Arial',
        fontPt: Math.max(preset.minFontPt, Math.min(preset.maxFontPt, 7)),
        bold: true,
        colorHex: ch.mergeColorHex,
        layerGroup: 'annotations',
      });
    }

    if (includeMerge) {
      const xMm = Number((originX + input.channels.length * (cellW + gapMm)).toFixed(2));
      const mergePanel = this.addPanel({
        panelId: `${input.gridId}_merge`,
        kind: 'split_channel_grid',
        boundsMm: { xMm, yMm: originY, widthMm: cellW, heightMm: cellH },
        sourceAssetId: input.sourceAssetId,
        sourceCropPx: input.sourceCropPx,
        channelIndices: input.channels.map((c) => c.channelIndex),
        scaleBar: input.scaleBar,
        layerGroup: 'split_channel_grid',
      });
      created.push(mergePanel);

      this.scene.annotations.push({
        id: `ann_ch_hdr_${mergePanel.panelId}`,
        kind: 'text',
        xMm,
        yMm: Math.max(2, originY - 2.0),
        text: 'Merge',
        fontFamily: preset.allowedFonts[0] ?? 'Arial',
        fontPt: Math.max(preset.minFontPt, Math.min(preset.maxFontPt, 7)),
        bold: true,
        colorHex: '#000000',
        layerGroup: 'annotations',
      });
    }

    return created;
  }

  /**
   * Spawns a linked zoomed inset panel (`interpolation: 'nearest'`), adds the synchronized
   * Okabe-Ito ROI box on the parent panel, optional leader lines, and an auto-matched scale bar.
   */
  addZoomedInset(input: ZoomedInsetInput): FigurePanel {
    const parent = this.scene.panels.find((p) => p.panelId === input.parentPanelId);
    if (!parent) {
      throw new Error(`Parent panel "${input.parentPanelId}" not found.`);
    }

    const preset = this.getPreset();
    const colorHex = input.roiColorHex ?? OKABE_ITO_PALETTE[0].hex;
    const scaleBar = input.physicalSizeUmPerPx
      ? computeOptimalScaleBar(
          input.insetBoundsMm.widthMm,
          input.insetCropPx.width,
          input.physicalSizeUmPerPx,
          { fontPt: Math.max(preset.minFontPt, Math.min(preset.maxFontPt, 7)) },
        ).scaleBar
      : undefined;

    const inset = this.addPanel({
      panelId: input.insetPanelId,
      kind: 'inset_zoom',
      boundsMm: input.insetBoundsMm,
      sourceAssetId: parent.sourceAssetId,
      displayGroupId: parent.displayGroupId,
      sourceCropPx: input.insetCropPx,
      channelIndices: [...parent.channelIndices],
      interpolation: 'nearest',
      insetParentId: parent.panelId,
      scaleBar,
      layerGroup: 'insets',
    });

    // Map insetCropPx relative to parentCropPx into parent's mm coordinates
    const relX = (input.insetCropPx.x - input.parentCropPx.x) / input.parentCropPx.width;
    const relY = (input.insetCropPx.y - input.parentCropPx.y) / input.parentCropPx.height;
    const relW = input.insetCropPx.width / input.parentCropPx.width;
    const relH = input.insetCropPx.height / input.parentCropPx.height;

    const roiRectMm: RectMm = {
      xMm: Number((parent.boundsMm.xMm + relX * parent.boundsMm.widthMm).toFixed(3)),
      yMm: Number((parent.boundsMm.yMm + relY * parent.boundsMm.heightMm).toFixed(3)),
      widthMm: Number((Math.max(0.5, relW * parent.boundsMm.widthMm)).toFixed(3)),
      heightMm: Number((Math.max(0.5, relH * parent.boundsMm.heightMm)).toFixed(3)),
    };

    this.scene.annotations.push({
      id: `ann_inset_roi_${inset.panelId}`,
      kind: 'rect',
      boundsMm: roiRectMm,
      strokePt: 0.75,
      strokeHex: colorHex,
      dashed: false,
      layerGroup: 'inset_callouts',
    });

    if (input.showLeaderLines ?? true) {
      this.scene.annotations.push({
        id: `ann_inset_leader_top_${inset.panelId}`,
        kind: 'line',
        x1Mm: roiRectMm.xMm + roiRectMm.widthMm,
        y1Mm: roiRectMm.yMm,
        x2Mm: input.insetBoundsMm.xMm,
        y2Mm: input.insetBoundsMm.yMm,
        strokePt: 0.5,
        colorHex,
        dashed: true,
        arrowHead: false,
        layerGroup: 'inset_callouts',
      });
    }

    return inset;
  }

  addAnnotation(annotation: FigureAnnotation): void {
    this.scene.annotations.push(deepClone(annotation));
  }

  /**
   * Switch target journal preset on the fly: updates artboard width/height, DPI bounds,
   * editable text policy, allowed font families, and re-formats all panel labels (`a,b,c` <-> `A,B,C`).
   */
  switchJournalPreset(presetId: JournalPresetId, columnSpan: ColumnSpan = 'double'): FigureSceneIR {
    const preset = JOURNAL_PRESETS[presetId];
    const oldWidthMm = this.scene.widthMm;
    const oldHeightMm = this.scene.heightMm;
    const newWidthMm = resolveColumnWidthMm(preset, columnSpan);
    const newHeightMm = Math.min(this.scene.heightMm, preset.maxHeightMm);

    this.scene.journalPreset = presetId;
    this.scene.widthMm = newWidthMm;
    this.scene.heightMm = newHeightMm;
    this.scene.targetDpi = preset.maxDpi
      ? Math.min(Math.max(this.scene.targetDpi, preset.minDpi), preset.maxDpi)
      : Math.max(this.scene.targetDpi, preset.minDpi);
    this.scene.editableText = preset.requiresEditableVectorText;

    // Proportionally rescale panels & annotations if the new journal artboard is smaller
    // than the previous canvas (preserving panel aspect ratios so panels never overflow).
    const shrinkScale = Math.min(
      1,
      oldWidthMm > 0 ? newWidthMm / oldWidthMm : 1,
      oldHeightMm > 0 ? newHeightMm / oldHeightMm : 1,
    );
    const r3 = (v: number) => Number(v.toFixed(3));

    for (let i = 0; i < this.scene.panels.length; i += 1) {
      const panel = this.scene.panels[i]!;
      panel.label = formatPanelLabel(i, presetId);
      if (shrinkScale < 1) {
        panel.boundsMm = {
          xMm: r3(panel.boundsMm.xMm * shrinkScale),
          yMm: r3(panel.boundsMm.yMm * shrinkScale),
          widthMm: r3(panel.boundsMm.widthMm * shrinkScale),
          heightMm: r3(panel.boundsMm.heightMm * shrinkScale),
        };
        for (const marker of panel.spliceMarkers) {
          marker.xOffsetMm = r3(marker.xOffsetMm * shrinkScale);
        }
        for (const tick of panel.kdaTicks) {
          tick.yOffsetMm = r3(tick.yOffsetMm * shrinkScale);
        }
      }
      if (panel.scaleBar) {
        if (panel.scaleBar.fontPt < preset.minFontPt) panel.scaleBar.fontPt = preset.minFontPt;
        if (panel.scaleBar.fontPt > preset.maxFontPt) panel.scaleBar.fontPt = preset.maxFontPt;
      }
      if (preset.maxDpi && panel.effectiveDpi > preset.maxDpi) {
        panel.effectiveDpi = preset.maxDpi;
      }
      if (panel.effectiveDpi < preset.minDpi) {
        panel.effectiveDpi = preset.minDpi;
      }
    }

    const compliantFont = preset.allowedFonts[0] ?? 'Arial';
    for (const ann of this.scene.annotations) {
      if (shrinkScale < 1 && ann.layerGroup !== 'panel_labels') {
        if (ann.kind === 'text' || ann.kind === 'excluded_lane_x') {
          ann.xMm = r3(ann.xMm * shrinkScale);
          ann.yMm = r3(ann.yMm * shrinkScale);
        } else if (ann.kind === 'rect') {
          ann.boundsMm = {
            xMm: r3(ann.boundsMm.xMm * shrinkScale),
            yMm: r3(ann.boundsMm.yMm * shrinkScale),
            widthMm: r3(ann.boundsMm.widthMm * shrinkScale),
            heightMm: r3(ann.boundsMm.heightMm * shrinkScale),
          };
        } else if (ann.kind === 'line') {
          ann.x1Mm = r3(ann.x1Mm * shrinkScale);
          ann.y1Mm = r3(ann.y1Mm * shrinkScale);
          ann.x2Mm = r3(ann.x2Mm * shrinkScale);
          ann.y2Mm = r3(ann.y2Mm * shrinkScale);
        }
      }
      if (ann.kind === 'text' && !preset.allowedFonts.includes(ann.fontFamily)) {
        ann.fontFamily = compliantFont;
      }
      if (ann.kind === 'text' && ann.layerGroup !== 'panel_labels') {
        if (ann.fontPt < preset.minFontPt) ann.fontPt = preset.minFontPt;
        if (ann.fontPt > preset.maxFontPt) ann.fontPt = preset.maxFontPt;
      }
    }

    this.syncPanelLabelAnnotations(preset);
    return this.toSceneIR();
  }

  preflight(): FigurePreflightReport {
    return preflightFigureScene(this.scene);
  }

  private computeNextGridBounds(): RectMm {
    const idx = this.scene.panels.length;
    const cols = 2;
    const margin = 6;
    const gap = 5;
    const panelW = Number(((this.scene.widthMm - margin * 2 - gap * (cols - 1)) / cols).toFixed(2));
    const panelH = 38;
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    return {
      xMm: Number((margin + col * (panelW + gap)).toFixed(2)),
      yMm: Number((10 + row * (panelH + gap + 4)).toFixed(2)),
      widthMm: Math.max(10, panelW),
      heightMm: panelH,
    };
  }

  private syncPanelLabelAnnotations(preset: JournalPreset): void {
    this.scene.annotations = this.scene.annotations.filter((a) => a.layerGroup !== 'panel_labels');
    const fontFamily = preset.allowedFonts[0] ?? 'Arial';
    for (const panel of this.scene.panels) {
      this.scene.annotations.push({
        id: `lbl_${panel.panelId}`,
        kind: 'text',
        xMm: Math.max(0.5, Number((panel.boundsMm.xMm - 3.5).toFixed(2))),
        yMm: Math.max(2.0, Number((panel.boundsMm.yMm + 2.5).toFixed(2))),
        text: panel.label,
        fontFamily,
        fontPt: preset.panelLabelPt,
        bold: true,
        colorHex: '#000000',
        layerGroup: 'panel_labels',
      });
    }
  }
}

// ---------------------------------------------------------------------------
// Journal Technical Preflight Validator (INT-011)
// ---------------------------------------------------------------------------

export function preflightFigureScene(scene: FigureSceneIR): FigurePreflightReport {
  const preset = JOURNAL_PRESETS[scene.journalPreset];
  const errors: PreflightIssue[] = [];
  const warnings: PreflightIssue[] = [];
  const infos: PreflightIssue[] = [];

  if (scene.widthMm > preset.columnWidthsMm.double + 0.5) {
    errors.push({
      severity: 'error',
      code: 'WIDTH_EXCEEDS_JOURNAL_MAX',
      message: `Figure width ${scene.widthMm} mm exceeds ${preset.displayName} double-column limit (${preset.columnWidthsMm.double} mm).`,
    });
  }
  if (scene.heightMm > preset.maxHeightMm + 0.5) {
    errors.push({
      severity: 'error',
      code: 'HEIGHT_EXCEEDS_JOURNAL_MAX',
      message: `Figure height ${scene.heightMm} mm exceeds ${preset.displayName} max height (${preset.maxHeightMm} mm).`,
    });
  }
  if (scene.targetDpi < preset.minDpi) {
    errors.push({
      severity: 'error',
      code: 'DPI_BELOW_MINIMUM',
      message: `Target DPI (${scene.targetDpi}) is below ${preset.displayName} minimum (${preset.minDpi} DPI).`,
    });
  }
  if (preset.maxDpi && scene.targetDpi > preset.maxDpi) {
    errors.push({
      severity: 'error',
      code: 'DPI_ABOVE_MAXIMUM',
      message: `Target DPI (${scene.targetDpi}) exceeds ${preset.displayName} PACE maximum (${preset.maxDpi} DPI).`,
    });
  }
  if (preset.requiresEditableVectorText && !scene.editableText) {
    errors.push({
      severity: 'error',
      code: 'EDITABLE_TEXT_REQUIRED',
      message: `${preset.displayName} mandates editable vector text (do not outline fonts).`,
    });
  }

  for (let i = 0; i < scene.panels.length; i += 1) {
    const panel = scene.panels[i]!;
    const expectedLabel = formatPanelLabel(i, scene.journalPreset);
    if (panel.label !== expectedLabel) {
      const isOnlyCaseMismatch = panel.label.toLowerCase() === expectedLabel.toLowerCase();
      errors.push({
        severity: 'error',
        code: isOnlyCaseMismatch ? 'PANEL_LABEL_CASE_MISMATCH' : 'PANEL_LABEL_MISMATCH',
        panelId: panel.panelId,
        message: `Panel "${panel.panelId}" label "${panel.label}" violates ${preset.displayName} sequential labeling (expected "${expectedLabel}").`,
      });
    }
    if (
      panel.boundsMm.xMm < -0.01 ||
      panel.boundsMm.yMm < -0.01 ||
      panel.boundsMm.xMm + panel.boundsMm.widthMm > scene.widthMm + 0.01 ||
      panel.boundsMm.yMm + panel.boundsMm.heightMm > scene.heightMm + 0.01
    ) {
      errors.push({
        severity: 'error',
        code: 'PANEL_OUT_OF_BOUNDS',
        panelId: panel.panelId,
        message: `Panel "${panel.panelId}" bounds (${panel.boundsMm.xMm}..${(panel.boundsMm.xMm + panel.boundsMm.widthMm).toFixed(2)} mm x ${panel.boundsMm.yMm}..${(panel.boundsMm.yMm + panel.boundsMm.heightMm).toFixed(2)} mm) overflow artboard (${scene.widthMm} x ${scene.heightMm} mm).`,
      });
    }
    if (panel.effectiveDpi < preset.minDpi) {
      errors.push({
        severity: 'error',
        code: 'PANEL_DPI_TOO_LOW',
        panelId: panel.panelId,
        message: `Panel "${panel.panelId}" effective DPI (${panel.effectiveDpi}) is below ${preset.minDpi} DPI.`,
      });
    }
    if (preset.maxDpi && panel.effectiveDpi > preset.maxDpi) {
      errors.push({
        severity: 'error',
        code: 'PANEL_DPI_TOO_HIGH',
        panelId: panel.panelId,
        message: `Panel "${panel.panelId}" effective DPI (${panel.effectiveDpi}) exceeds ${preset.maxDpi} DPI.`,
      });
    }
    if ((panel.kind === 'micrograph' || panel.kind === 'inset_zoom') && !panel.scaleBar) {
      errors.push({
        severity: 'error',
        code: 'MISSING_SCALE_BAR',
        panelId: panel.panelId,
        message: `${panel.kind === 'inset_zoom' ? 'Zoomed inset' : 'Micrograph'} panel "${panel.panelId}" is missing a calibrated scale bar.`,
      });
    }
    if (panel.scaleBar) {
      if (panel.scaleBar.fontPt < preset.minFontPt) {
        errors.push({
          severity: 'error',
          code: 'SCALE_BAR_FONT_BELOW_MINIMUM',
          panelId: panel.panelId,
          message: `Panel "${panel.panelId}" scale bar font size ${panel.scaleBar.fontPt} pt is below ${preset.displayName} minimum (${preset.minFontPt} pt).`,
        });
      }
      if (panel.scaleBar.fontPt > preset.maxFontPt) {
        errors.push({
          severity: 'error',
          code: 'SCALE_BAR_FONT_ABOVE_MAXIMUM',
          panelId: panel.panelId,
          message: `Panel "${panel.panelId}" scale bar font size ${panel.scaleBar.fontPt} pt exceeds ${preset.displayName} maximum (${preset.maxFontPt} pt).`,
        });
      }
    }
    if (panel.kind === 'western_blot' && panel.kdaTicks.length === 0) {
      warnings.push({
        severity: 'warning',
        code: 'MISSING_KDA_TICKS',
        panelId: panel.panelId,
        message: `Western blot panel "${panel.panelId}" has no molecular weight (kDa) ticks annotated.`,
      });
    }
  }

  for (const ann of scene.annotations) {
    if (ann.kind === 'text') {
      if (!preset.allowedFonts.includes(ann.fontFamily)) {
        errors.push({
          severity: 'error',
          code: 'DISALLOWED_FONT_FAMILY',
          message: `Annotation "${ann.id}" uses font "${ann.fontFamily}" outside ${preset.displayName} whitelist (${preset.allowedFonts.join(', ')}).`,
        });
      }
      if (ann.layerGroup !== 'panel_labels' && ann.fontPt < preset.minFontPt) {
        errors.push({
          severity: 'error',
          code: 'FONT_BELOW_MINIMUM',
          message: `Annotation "${ann.id}" font size ${ann.fontPt} pt is below ${preset.displayName} minimum (${preset.minFontPt} pt).`,
        });
      }
      if (ann.layerGroup !== 'panel_labels' && ann.fontPt > preset.maxFontPt) {
        errors.push({
          severity: 'error',
          code: 'FONT_ABOVE_MAXIMUM',
          message: `Annotation "${ann.id}" font size ${ann.fontPt} pt exceeds ${preset.displayName} maximum (${preset.maxFontPt} pt).`,
        });
      }
    }
  }

  if (preset.requiresUncroppedSourceData && scene.panels.some((p) => p.kind === 'western_blot' || p.kind === 'dna_gel')) {
    infos.push({
      severity: 'info',
      code: 'SOURCE_DATA_REQUIRED',
      message: `${preset.displayName} requires uncropped raw gel/blot Source Data (${preset.requiresExcludedLaneXMarker ? 'S1_raw_images.pdf with "X" above excluded lanes' : 'uncropped raw membrane PDF/ZIP'}).`,
    });
  }

  return {
    journalPreset: scene.journalPreset,
    passed: errors.length === 0,
    errors,
    warnings,
    infos,
  };
}

// ---------------------------------------------------------------------------
// 1-Click Uncropped Source Data Package Builder
// ---------------------------------------------------------------------------

export interface BuildSourceDataPackageInput {
  mainFigure: FigureSceneIR;
  membranes: RawMembraneSourceSpec[];
  panelLinks: RawMembranePanelLink[];
  /** Force PLOS-style bold "X" excluded lane markers even for non-PLOS journals ("Universal Strict") */
  forcePlosExcludedLaneX?: boolean;
}

/**
 * 1-click builder for journal-compliant Uncropped Source Data packages:
 * - Full uncropped raw membrane sheets (including cut-prior-to-hybridization grouping)
 * - Okabe-Ito dashed crop rectangles mapped directly to main figure panel IDs
 * - Automatic bold `"X"` above every excluded lane for PLOS `S1_raw_images.pdf` (or Universal Strict)
 * - Structured linear adjustment & saturation log + Methods Boilerplate prose
 */
export function buildUncroppedSourceDataPackage(
  input: BuildSourceDataPackageInput,
): UncroppedSourceDataPackage {
  const mainFigure = FigureSceneIRSchema.parse(input.mainFigure);
  const preset = JOURNAL_PRESETS[mainFigure.journalPreset];
  const emitExcludedLaneX = preset.requiresExcludedLaneXMarker || Boolean(input.forcePlosExcludedLaneX);
  const compliantFont = preset.allowedFonts[0] ?? 'Arial';

  const sourceDataSheets: FigureSceneIR[] = [];
  const linearAdjustmentLog: LinearAdjustmentLogEntry[] = [];
  const manifestEntries: SourceDataPackageManifest['entries'] = [];
  const cutMembraneGroups = new Set<string>();

  for (let mIdx = 0; mIdx < input.membranes.length; mIdx += 1) {
    const membrane = input.membranes[mIdx]!;
    const links = input.panelLinks.filter((link) => link.sourceAssetId === membrane.assetId);

    // Union of included lanes across all main panels drawn from this raw membrane
    const includedLaneUnion = new Set<number>();
    let anySpliced = false;
    for (const link of links) {
      if (link.spliced) anySpliced = true;
      for (const laneIdx of link.includedLanes) {
        includedLaneUnion.add(laneIdx);
      }
    }

    const excludedLanes = membrane.allLanes
      .map((l) => l.laneIndex)
      .filter((idx) => !includedLaneUnion.has(idx));

    // A4-friendly physical layout inside journal max dimensions
    const sheetWidthMm = Math.min(180, preset.columnWidthsMm.double);
    const sheetHeightMm = Math.min(200, preset.maxHeightMm);
    const marginX = 12;
    const topHeaderY = 26;
    const footerReserve = 34;

    const maxImgW = sheetWidthMm - marginX * 2;
    const maxImgH = sheetHeightMm - topHeaderY - footerReserve;
    const scale = Math.min(maxImgW / membrane.widthPx, maxImgH / membrane.heightPx);
    const imgW = Number((membrane.widthPx * scale).toFixed(2));
    const imgH = Number((membrane.heightPx * scale).toFixed(2));
    const imgX = Number(((sheetWidthMm - imgW) / 2).toFixed(2));
    const imgY = topHeaderY;

    const annotations: FigureAnnotation[] = [
      {
        id: `sd_title_${mIdx}`,
        kind: 'text',
        xMm: marginX,
        yMm: 8,
        text: `Source Data (${preset.displayName}) — Uncropped Raw Membrane: ${membrane.assetId}`,
        fontFamily: compliantFont,
        fontPt: Math.max(preset.minFontPt, 9),
        bold: true,
        colorHex: '#000000',
        layerGroup: 'source_data_header',
      },
      {
        id: `sd_meta_${mIdx}`,
        kind: 'text',
        xMm: marginX,
        yMm: 13.5,
        text: `Panels: ${links.map((l) => `Fig ${mainFigure.figureId}${l.mainPanelLabel} (${l.targetName})`).join(', ') || 'Unlinked'} | SHA-256: ${membrane.sha256.slice(0, 16)}…`,
        fontFamily: compliantFont,
        fontPt: Math.max(preset.minFontPt, 8),
        bold: false,
        colorHex: '#000000',
        layerGroup: 'source_data_header',
      },
    ];

    if (membrane.cutPriorToHybridization) {
      cutMembraneGroups.add(membrane.parentMembraneId ?? membrane.assetId);
      const cutNote = membrane.cutKdaCoordinates?.length
        ? ` (cut near ${membrane.cutKdaCoordinates.join(', ')} kDa)`
        : '';
      annotations.push({
        id: `sd_cut_note_${mIdx}`,
        kind: 'text',
        xMm: marginX,
        yMm: 18,
        text: `Membrane physically cut horizontally prior to primary antibody hybridization${cutNote}; all resulting strips are shown in full.`,
        fontFamily: compliantFont,
        fontPt: Math.max(preset.minFontPt, 8),
        bold: false,
        colorHex: '#D55E00',
        layerGroup: 'source_data_header',
      });
    }

    // Lane labels + automatic bold "X" above every excluded lane for PLOS S1_raw_images.pdf
    for (const lane of membrane.allLanes) {
      const laneXMm = Number((imgX + lane.xCenterPx * scale).toFixed(2));
      const isExcluded = !includedLaneUnion.has(lane.laneIndex);

      annotations.push({
        id: `sd_lane_lbl_${mIdx}_${lane.laneIndex}`,
        kind: 'text',
        xMm: laneXMm,
        yMm: Number((imgY - 2.0).toFixed(2)),
        text: `L${lane.laneIndex}: ${lane.sampleLabel}`,
        fontFamily: compliantFont,
        fontPt: Math.max(preset.minFontPt, 8),
        bold: false,
        colorHex: '#000000',
        layerGroup: 'source_data_lanes',
      });

      if (emitExcludedLaneX && isExcluded) {
        annotations.push({
          id: `sd_excluded_x_${mIdx}_${lane.laneIndex}`,
          kind: 'excluded_lane_x',
          xMm: laneXMm,
          yMm: Number((imgY - 6.0).toFixed(2)),
          laneIndex: lane.laneIndex,
          fontPt: 11,
          colorHex: '#000000',
          layerGroup: 'source_data_markers',
        });
      }
    }

    // Okabe-Ito color-coded crop rectangles mapped from sourceCropPx onto uncropped scan
    for (let lIdx = 0; lIdx < links.length; lIdx += 1) {
      const link = links[lIdx]!;
      const paletteColor = OKABE_ITO_PALETTE[lIdx % 7]!;
      const rectMm: RectMm = {
        xMm: Number((imgX + link.sourceCropPx.x * scale).toFixed(2)),
        yMm: Number((imgY + link.sourceCropPx.y * scale).toFixed(2)),
        widthMm: Number((Math.max(1, link.sourceCropPx.width * scale)).toFixed(2)),
        heightMm: Number((Math.max(1, link.sourceCropPx.height * scale)).toFixed(2)),
      };

      annotations.push({
        id: `sd_crop_rect_${mIdx}_${lIdx}`,
        kind: 'rect',
        boundsMm: rectMm,
        strokePt: 1.0,
        strokeHex: paletteColor.hex,
        dashed: true,
        layerGroup: 'source_data_crops',
      });

      annotations.push({
        id: `sd_crop_lbl_${mIdx}_${lIdx}`,
        kind: 'text',
        xMm: rectMm.xMm,
        yMm: Number((rectMm.yMm + rectMm.heightMm + 3.0).toFixed(2)),
        text: `Panel ${link.mainPanelLabel} — ${link.targetName}${link.expectedKda ? ` (${link.expectedKda} kDa)` : ''}`,
        fontFamily: compliantFont,
        fontPt: Math.max(preset.minFontPt, 8),
        bold: true,
        colorHex: paletteColor.hex,
        layerGroup: 'source_data_crops',
      });
    }

    // Linear adjustment & saturation diagnostic footer
    const footerY = Number((imgY + imgH + 8).toFixed(2));
    annotations.push({
      id: `sd_log_${mIdx}`,
      kind: 'text',
      xMm: marginX,
      yMm: footerY,
      text: `Linear Display Log: dtype=${membrane.dtype}, min=${membrane.displayMin}, max=${membrane.displayMax}, gamma=${membrane.gamma.toFixed(2)}, invert=${membrane.invert}, rot=${(membrane.rotationDeg ?? 0).toFixed(2)}deg | Sat: ${membrane.saturatedPixels} px (ceiling=${membrane.detectorCeiling})`,
      fontFamily: compliantFont,
      fontPt: Math.max(preset.minFontPt, 8),
      bold: false,
      colorHex: '#000000',
      layerGroup: 'source_data_footer',
    });

    const kdaTicks = (membrane.kdaLadder ?? []).map((tick) => ({
      value: tick.value,
      unit: tick.unit,
      yOffsetMm: Number((tick.yPx * scale).toFixed(2)),
    }));

    const sheetId = `${mainFigure.figureId}_source_sheet_${mIdx + 1}`;
    const sheet = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: sheetId,
      title: `Uncropped Source Data — ${membrane.assetId}`,
      journalPreset: mainFigure.journalPreset,
      widthMm: sheetWidthMm,
      heightMm: sheetHeightMm,
      targetDpi: mainFigure.targetDpi,
      backgroundColorHex: '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: true,
      losslessOnly: true,
      panels: [
        {
          panelId: `raw_membrane_${membrane.assetId}`,
          label: formatPanelLabel(mIdx, mainFigure.journalPreset),
          kind: 'western_blot',
          boundsMm: { xMm: imgX, yMm: imgY, widthMm: imgW, heightMm: imgH },
          sourceAssetId: membrane.assetId,
          sourceCropPx: { x: 0, y: 0, width: membrane.widthPx, height: membrane.heightPx },
          channelIndices: [0],
          zIndex: 0,
          tIndex: 0,
          interpolation: 'nearest',
          effectiveDpi: mainFigure.targetDpi,
          spliceMarkers: [],
          kdaTicks,
          layerGroup: 'uncropped_raw',
        },
      ],
      annotations,
    });

    sourceDataSheets.push(sheet);

    linearAdjustmentLog.push({
      assetId: membrane.assetId,
      uri: membrane.uri,
      sha256: membrane.sha256,
      dtype: membrane.dtype,
      displayMin: membrane.displayMin,
      displayMax: membrane.displayMax,
      gamma: membrane.gamma,
      invert: membrane.invert,
      rotationDeg: membrane.rotationDeg ?? 0,
      saturatedPixels: membrane.saturatedPixels,
      detectorCeiling: membrane.detectorCeiling,
      saturationPassed: membrane.saturatedPixels === 0,
      cutPriorToHybridization: Boolean(membrane.cutPriorToHybridization),
      parentMembraneId: membrane.parentMembraneId,
      linkedPanels: links.map((l) => l.mainPanelLabel),
      excludedLanes,
      spliced: anySpliced,
    });

    manifestEntries.push({
      assetId: membrane.assetId,
      uri: membrane.uri,
      sha256: membrane.sha256,
      sheetId,
      linkedPanelLabels: links.map((l) => l.mainPanelLabel),
      excludedLanes,
    });
  }

  const recommendedSourceDataFilename =
    mainFigure.journalPreset === 'plos'
      ? 'S1_raw_images.pdf'
      : mainFigure.journalPreset === 'embo' || mainFigure.journalPreset === 'elife'
        ? `${mainFigure.figureId}-source-data.zip`
        : `SourceData_${mainFigure.figureId}.pdf`;

  const recommendedMainFilename =
    mainFigure.journalPreset === 'plos'
      ? `${mainFigure.figureId}_PACE_300dpi_LZW.tif`
      : `${mainFigure.figureId}_${mainFigure.journalPreset}.pdf`;

  const manifest: SourceDataPackageManifest = {
    journalPreset: mainFigure.journalPreset,
    recommendedMainFilename,
    recommendedSourceDataFilename,
    plosExcludedLaneXEnforced: emitExcludedLaneX,
    dualLayerZipRequired: mainFigure.journalPreset === 'embo' || mainFigure.journalPreset === 'elife',
    entries: manifestEntries,
  };

  const methodsBoilerplate = generateSourceDataMethodsBoilerplate(
    mainFigure,
    linearAdjustmentLog,
    recommendedSourceDataFilename,
    emitExcludedLaneX,
    cutMembraneGroups.size > 0,
  );

  return {
    mainFigure,
    sourceDataSheets,
    linearAdjustmentLog,
    manifest,
    methodsBoilerplate,
  };
}

function generateSourceDataMethodsBoilerplate(
  mainFigure: FigureSceneIR,
  logs: LinearAdjustmentLogEntry[],
  sourceFilename: string,
  plosXUsed: boolean,
  hasCutMembranes: boolean,
): string {
  const preset = JOURNAL_PRESETS[mainFigure.journalPreset];
  const totalSat = logs.reduce((acc, l) => acc + l.saturatedPixels, 0);
  const anySpliced = logs.some((l) => l.spliced);
  const rangeNotes = logs
    .map(
      (l) =>
        `${l.assetId} (${l.dtype}, linear min=${l.displayMin}, max=${l.displayMax}, gamma=${l.gamma.toFixed(2)}, SHA-256 ${l.sha256.slice(0, 12)})`,
    )
    .join('; ');

  const sentences: string[] = [
    `Raw unprocessed blot/gel image files (${logs.length} source membrane${logs.length === 1 ? '' : 's'}) were verified by SHA-256 checksums and analyzed non-destructively in Pixelogy v${PIXELOGY_VERSION} (${totalSat} saturated pixels within quantified regions).`,
    `For visualization only, global linear intensity scaling was applied uniformly across each full membrane without altering quantitative pixel arrays: ${rangeNotes}.`,
  ];
  if (hasCutMembranes) {
    sentences.push(
      'Selected membranes were physically cut horizontally prior to primary antibody hybridization; all resulting strips are presented in full in Source Data.',
    );
  }
  if (anySpliced) {
    sentences.push(
      'Non-adjacent lanes juxtaposed from the same gel are demarcated with explicit vertical splice dividers in the main figure.',
    );
  }
  sentences.push(
    `Full uncropped original scans with molecular weight markers, color-coded Okabe-Ito crop boxes${plosXUsed ? ', and explicit "X" indicators above all excluded lanes' : ''} are provided in ${sourceFilename} (${preset.displayName} profile).`,
  );

  return sentences.join(' ');
}
