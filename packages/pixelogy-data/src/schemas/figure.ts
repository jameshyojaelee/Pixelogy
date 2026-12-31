import { z } from 'zod';

/**
 * Publication Figure Scene Intermediate Representation (`FigureSceneIR`)
 * in physical millimeters / points, plus all 7 verified journal presets
 * (Nature, Cell, Science, JBC, EMBO, eLife, PLOS).
 */

export const JournalPresetIdSchema = z.enum([
  'nature',
  'cell',
  'science',
  'jbc',
  'embo',
  'elife',
  'plos',
]);
export type JournalPresetId = z.infer<typeof JournalPresetIdSchema>;

export const PanelLabelCaseSchema = z.enum(['lowercase_bold', 'uppercase_bold']);
export type PanelLabelCase = z.infer<typeof PanelLabelCaseSchema>;

export const ExportFormatSchema = z.enum(['svg', 'pdf', 'tiff_lzw_8bit', 'tiff_lzw_16bit', 'eps']);
export type ExportFormat = z.infer<typeof ExportFormatSchema>;

export const CvdSimulationModeSchema = z.enum([
  'normal',
  'deuteranopia',
  'protanopia',
  'tritanopia',
  'grayscale_luminance',
]);
export type CvdSimulationMode = z.infer<typeof CvdSimulationModeSchema>;

export const JournalPresetSchema = z.object({
  id: JournalPresetIdSchema,
  displayName: z.string().min(1),
  columnWidthsMm: z.object({
    single: z.number().positive(),
    oneAndHalf: z.number().positive().optional(),
    double: z.number().positive(),
  }),
  maxHeightMm: z.number().positive(),
  allowedFonts: z.array(z.string().min(1)).min(1),
  minFontPt: z.number().positive(),
  maxFontPt: z.number().positive(),
  panelLabelCase: PanelLabelCaseSchema,
  panelLabelPt: z.number().positive(),
  minDpi: z.number().int().positive(),
  maxDpi: z.number().int().positive().optional(),
  acceptedFormats: z.array(ExportFormatSchema).min(1),
  preferredColorMode: z.enum(['RGB', 'RGB_or_CMYK']),
  requiresEditableVectorText: z.boolean(),
  requiresFlatLzwTiffNoAlpha: z.boolean(),
  requiresUncroppedSourceData: z.boolean(),
  requiresExcludedLaneXMarker: z.boolean(),
  minCropBandWidthsWarning: z.number().positive(),
  minCropBandWidthsError: z.number().positive(),
  allowGammaForQuant: z.boolean(),
  prefersTotalProteinNorm: z.boolean(),
  zeroLossyJpeg: z.literal(true),
  notes: z.string(),
});
export type JournalPreset = z.infer<typeof JournalPresetSchema>;

export const JOURNAL_PRESETS: Record<JournalPresetId, JournalPreset> = {
  nature: {
    id: 'nature',
    displayName: 'Nature Portfolio',
    columnWidthsMm: { single: 89, oneAndHalf: 120, double: 183 },
    maxHeightMm: 170,
    allowedFonts: ['Helvetica', 'Arial', 'Liberation Sans'],
    minFontPt: 5,
    maxFontPt: 7,
    panelLabelCase: 'lowercase_bold',
    panelLabelPt: 8,
    minDpi: 300,
    acceptedFormats: ['pdf', 'svg', 'eps', 'tiff_lzw_8bit', 'tiff_lzw_16bit'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: true,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: true,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'Lowercase bold 8pt panel labels (a, b, c); editable vector text mandatory; uncropped Source Data mandatory for all gels/blots.',
  },
  cell: {
    id: 'cell',
    displayName: 'Cell Press',
    columnWidthsMm: { single: 85, oneAndHalf: 114, double: 174 },
    maxHeightMm: 234,
    allowedFonts: ['Arial', 'Helvetica', 'Liberation Sans'],
    minFontPt: 6,
    maxFontPt: 8,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 12,
    minDpi: 300,
    acceptedFormats: ['tiff_lzw_8bit', 'tiff_lzw_16bit', 'pdf', 'eps', 'svg'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: true,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: false,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'Uppercase bold panel labels (A, B, C); RGB preferred; STAR Methods & automated post-acceptance image screening.',
  },
  science: {
    id: 'science',
    displayName: 'Science (AAAS)',
    columnWidthsMm: { single: 55, oneAndHalf: 120, double: 184 },
    maxHeightMm: 220,
    allowedFonts: ['Helvetica', 'Arial', 'Liberation Sans'],
    minFontPt: 6,
    maxFontPt: 8,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 10,
    minDpi: 300,
    acceptedFormats: ['pdf', 'eps', 'svg', 'tiff_lzw_8bit', 'tiff_lzw_16bit'],
    preferredColorMode: 'RGB_or_CMYK',
    requiresEditableVectorText: false,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: false,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'Proofig AI screening across all 6 Science journals; gamma strictly prohibited for quantitative panels.',
  },
  jbc: {
    id: 'jbc',
    displayName: 'JBC (ASBMB)',
    columnWidthsMm: { single: 85, oneAndHalf: 127, double: 174 },
    maxHeightMm: 225,
    allowedFonts: ['Arial', 'Helvetica', 'Liberation Sans'],
    minFontPt: 6,
    maxFontPt: 12,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 10,
    minDpi: 300,
    acceptedFormats: ['tiff_lzw_8bit', 'tiff_lzw_16bit', 'pdf', 'eps', 'svg'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: false,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: false,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: true,
    zeroLossyJpeg: true,
    notes:
      'Total Protein Normalization (TPN) preferred over unvalidated housekeeping proteins; mandatory MW markers and ~5 band-width blot cropping.',
  },
  embo: {
    id: 'embo',
    displayName: 'EMBO Press',
    columnWidthsMm: { single: 90, double: 180 },
    maxHeightMm: 220,
    allowedFonts: ['Arial', 'Helvetica', 'Liberation Sans'],
    minFontPt: 6,
    maxFontPt: 8,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 10,
    minDpi: 300,
    acceptedFormats: ['tiff_lzw_8bit', 'tiff_lzw_16bit', 'pdf', 'eps', 'svg'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: true,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: true,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'Mandatory per-figure Source Data ZIP + checklist with annotated uncropped blots and embedded microscopy scale bars.',
  },
  elife: {
    id: 'elife',
    displayName: 'eLife',
    columnWidthsMm: { single: 90, double: 180 },
    maxHeightMm: 200,
    allowedFonts: ['Arial', 'Helvetica', 'Liberation Sans'],
    minFontPt: 6,
    maxFontPt: 10,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 10,
    minDpi: 300,
    acceptedFormats: ['tiff_lzw_8bit', 'tiff_lzw_16bit', 'pdf', 'eps', 'svg'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: true,
    requiresFlatLzwTiffNoAlpha: false,
    requiresUncroppedSourceData: true,
    requiresExcludedLaneXMarker: false,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'Mandatory dual-layer Source Data ZIP (raw + annotated crop boxes) and visibly embedded scale bars on every micrograph.',
  },
  plos: {
    id: 'plos',
    displayName: 'PLOS (ONE / Biology)',
    columnWidthsMm: { single: 66.8, oneAndHalf: 132, double: 190.5 },
    maxHeightMm: 222.3,
    allowedFonts: ['Arial', 'Times', 'Times New Roman', 'Symbol', 'Liberation Sans'],
    minFontPt: 8,
    maxFontPt: 12,
    panelLabelCase: 'uppercase_bold',
    panelLabelPt: 12,
    minDpi: 300,
    maxDpi: 600,
    acceptedFormats: ['tiff_lzw_8bit', 'eps'],
    preferredColorMode: 'RGB',
    requiresEditableVectorText: true,
    requiresFlatLzwTiffNoAlpha: true,
    requiresUncroppedSourceData: true,
    requiresExcludedLaneXMarker: true,
    minCropBandWidthsWarning: 5.0,
    minCropBandWidthsError: 2.5,
    allowGammaForQuant: false,
    prefersTotalProteinNorm: false,
    zeroLossyJpeg: true,
    notes:
      'PLOS PACE preflight: strictly 300-600 DPI flat no-alpha LZW TIFF or EPS; Arial/Times/Symbol 8-12pt; mandatory S1_raw_images.pdf with "X" above every excluded lane.',
  },
};

export const OKABE_ITO_PALETTE = [
  { name: 'Orange', hex: '#E69F00' },
  { name: 'Sky Blue', hex: '#56B4E9' },
  { name: 'Bluish Green', hex: '#009E73' },
  { name: 'Yellow', hex: '#F0E442' },
  { name: 'Blue', hex: '#0072B2' },
  { name: 'Vermillion', hex: '#D55E00' },
  { name: 'Reddish Purple', hex: '#CC79A7' },
  { name: 'Black', hex: '#000000' },
] as const;

export const ScaleBarSpecSchema = z.object({
  physicalLength: z.number().positive(),
  unit: z.enum(['nm', 'um', 'mm']),
  physicalSizeUmPerPx: z.number().finite().positive().optional(),
  barHeightMm: z.number().positive().default(0.8),
  position: z.enum(['bottom_right', 'bottom_left', 'top_right', 'top_left', 'external_below']).default('bottom_right'),
  colorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#FFFFFF'),
  pillBackgroundHex: z.string().regex(/^#[0-9A-Fa-f]{6,8}$/).optional(),
  showLabel: z.boolean().default(true),
  fontPt: z.number().positive().default(7),
});
export type ScaleBarSpec = z.infer<typeof ScaleBarSpecSchema>;

export const SpliceMarkerSpecSchema = z.object({
  afterLaneIndex: z.number().int().nonnegative(),
  xOffsetMm: z.number().nonnegative(),
  style: z.enum(['white_gap_2pt', 'black_line_1pt', 'dashed_black_1pt', 'double_border_cross_gel']).default('white_gap_2pt'),
  crossGel: z.boolean().default(false),
});
export type SpliceMarkerSpec = z.infer<typeof SpliceMarkerSpecSchema>;

export const RectMmSchema = z.object({
  xMm: z.number().finite(),
  yMm: z.number().finite(),
  widthMm: z.number().finite().positive(),
  heightMm: z.number().finite().positive(),
});
export type RectMm = z.infer<typeof RectMmSchema>;

export const SourceCropPxSchema = z.object({
  x: z.number().nonnegative(),
  y: z.number().nonnegative(),
  width: z.number().positive(),
  height: z.number().positive(),
});
export type SourceCropPx = z.infer<typeof SourceCropPxSchema>;

export const FigurePanelSchema = z.object({
  panelId: z.string().min(1),
  label: z.string().min(1),
  kind: z.enum(['micrograph', 'western_blot', 'dna_gel', 'split_channel_grid', 'inset_zoom', 'quant_plot']),
  boundsMm: RectMmSchema,
  sourceAssetId: z.string().min(1).optional(),
  displayGroupId: z.string().min(1).optional(),
  sourceCropPx: SourceCropPxSchema.optional(),
  channelIndices: z.array(z.number().int().nonnegative()).default([0]),
  zIndex: z.number().int().nonnegative().default(0),
  tIndex: z.number().int().nonnegative().default(0),
  interpolation: z.enum(['nearest', 'bilinear', 'lanczos3']).default('nearest'),
  effectiveDpi: z.number().positive().default(300),
  insetParentId: z.string().min(1).optional(),
  scaleBar: ScaleBarSpecSchema.optional(),
  spliceMarkers: z.array(SpliceMarkerSpecSchema).default([]),
  kdaTicks: z
    .array(
      z.object({
        value: z.number().positive(),
        unit: z.enum(['kDa', 'bp']),
        yOffsetMm: z.number(),
      }),
    )
    .default([]),
  layerGroup: z.string().default('panels'),
});
export type FigurePanel = z.infer<typeof FigurePanelSchema>;

export const FigureAnnotationSchema = z.discriminatedUnion('kind', [
  z.object({
    id: z.string().min(1),
    kind: z.literal('text'),
    xMm: z.number(),
    yMm: z.number(),
    text: z.string(),
    fontFamily: z.string().default('Arial'),
    fontPt: z.number().positive().default(7),
    bold: z.boolean().default(false),
    colorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#000000'),
    layerGroup: z.string().default('annotations'),
  }),
  z.object({
    id: z.string().min(1),
    kind: z.literal('line'),
    x1Mm: z.number(),
    y1Mm: z.number(),
    x2Mm: z.number(),
    y2Mm: z.number(),
    strokePt: z.number().positive().default(0.75),
    colorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#000000'),
    dashed: z.boolean().default(false),
    arrowHead: z.boolean().default(false),
    layerGroup: z.string().default('annotations'),
  }),
  z.object({
    id: z.string().min(1),
    kind: z.literal('rect'),
    boundsMm: RectMmSchema,
    strokePt: z.number().positive().default(0.75),
    strokeHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#E69F00'),
    fillHex: z.string().regex(/^#[0-9A-Fa-f]{6,8}$/).optional(),
    dashed: z.boolean().default(false),
    layerGroup: z.string().default('annotations'),
  }),
  z.object({
    id: z.string().min(1),
    kind: z.literal('excluded_lane_x'),
    xMm: z.number(),
    yMm: z.number(),
    laneIndex: z.number().int().positive(),
    fontPt: z.number().positive().default(10),
    colorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#000000'),
    layerGroup: z.string().default('source_data_markers'),
  }),
]);
export type FigureAnnotation = z.infer<typeof FigureAnnotationSchema>;

export const InsetCalloutSpecSchema = z.object({
  parentPanelId: z.string().min(1),
  insetPanelId: z.string().min(1),
  cropRectPx: SourceCropPxSchema,
  borderColorHex: z
    .string()
    .regex(/^#[0-9A-Fa-f]{6}$/)
    .default('#E69F00'),
  strokeWidthPt: z.number().finite().positive().default(0.75),
  connectorLines: z.boolean().default(true),
  label: z.string().optional(),
});
export type InsetCalloutSpec = z.infer<typeof InsetCalloutSpecSchema>;

export const FigureSceneIRSchema = z.object({
  schemaVersion: z.literal('figure-scene-ir-v1'),
  figureId: z.string().min(1),
  title: z.string().min(1),
  journalPreset: JournalPresetIdSchema,
  widthMm: z.number().positive(),
  heightMm: z.number().positive(),
  targetDpi: z.number().int().min(300).max(1200).default(300),
  backgroundColorHex: z.string().regex(/^#[0-9A-Fa-f]{6}$/).default('#FFFFFF'),
  colorProfile: z.enum(['sRGB_IEC61966_2_1', 'CMYK_USWebCoatedSWOP']).default('sRGB_IEC61966_2_1'),
  editableText: z.boolean().default(true),
  losslessOnly: z.literal(true).default(true),
  panels: z.array(FigurePanelSchema),
  annotations: z.array(FigureAnnotationSchema).default([]),
  insetCallouts: z.array(InsetCalloutSpecSchema).default([]),
  legendDraft: z.string().optional(),
});
export type FigureSceneIR = z.infer<typeof FigureSceneIRSchema>;
