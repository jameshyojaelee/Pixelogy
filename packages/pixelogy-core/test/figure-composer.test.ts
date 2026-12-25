import { describe, expect, it } from 'vitest';
import { JOURNAL_PRESETS, JournalPresetId, OKABE_ITO_PALETTE } from '@pixelogy/data';
import {
  FigureComposer,
  StructuralSpliceError,
  buildUncroppedSourceDataPackage,
  computeOptimalScaleBar,
  computeStructuralSpliceMarkers,
  formatPanelLabel,
  preflightFigureScene,
} from '../src/index.js';

const SAMPLE_SHA256 = 'a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0';

describe('FigureComposer: 7 Journal Presets, Panel Labeling & Splice Dividers', () => {
  it('supports all 7 journal presets with exact Nature lowercase (a,b,c) vs Cell/Science/JBC uppercase (A,B,C) labeling', () => {
    const allPresets: JournalPresetId[] = ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'];
    expect(Object.keys(JOURNAL_PRESETS)).toHaveLength(7);

    expect([0, 1, 2, 26].map((i) => formatPanelLabel(i, 'nature'))).toEqual(['a', 'b', 'c', 'aa']);
    for (const presetId of allPresets.filter((p) => p !== 'nature')) {
      expect([0, 1, 2].map((i) => formatPanelLabel(i, presetId))).toEqual(['A', 'B', 'C']);
    }

    const composer = new FigureComposer({
      figureId: 'fig1',
      title: 'p-AKT Signaling Figure',
      journalPreset: 'nature',
      columnSpan: 'double',
    });

    composer.addPanel({
      panelId: 'p_micro',
      kind: 'micrograph',
      scaleBar: computeOptimalScaleBar(80, 1024, 0.108).scaleBar,
    });
    const superResBar = computeOptimalScaleBar(80, 512, 0.001);
    expect(superResBar.scaleBar.physicalSizeUmPerPx).toBe(0.001);
    expect(superResBar.scaleBar.unit).toBe('nm');
    expect(superResBar.scaleBar.physicalLength).toBe(100);
    const macroBar = computeOptimalScaleBar(80, 512, 500);
    expect(macroBar.scaleBar.physicalSizeUmPerPx).toBe(500);
    expect(macroBar.scaleBar.unit).toBe('mm');
    expect(macroBar.scaleBar.physicalLength).toBe(50);
    composer.addPanel({
      panelId: 'p_plot',
      kind: 'quant_plot',
    });

    const natureIr = composer.toSceneIR();
    expect(natureIr.widthMm).toBe(183);
    expect(natureIr.panels.map((p) => p.label)).toEqual(['a', 'b']);
    expect(composer.preflight().passed).toBe(true);

    // Switching preset to Cell Press automatically converts width to 174mm and labels to A, B
    const cellIr = composer.switchJournalPreset('cell', 'double');
    expect(cellIr.widthMm).toBe(174);
    expect(cellIr.panels.map((p) => p.label)).toEqual(['A', 'B']);
    expect(composer.preflight().passed).toBe(true);

    // Switching to PLOS enforces 300-600 DPI cap and Arial/Times/Symbol whitelist
    const plosIr = composer.switchJournalPreset('plos', 'single');
    expect(plosIr.widthMm).toBe(66.8);
    expect(plosIr.targetDpi).toBeGreaterThanOrEqual(300);
    expect(plosIr.targetDpi).toBeLessThanOrEqual(600);
  });

  it('inserts structurally non-removable blot splice dividers whenever non-adjacent or cross-gel lanes are juxtaposed', () => {
    const composer = new FigureComposer({
      figureId: 'fig2',
      title: 'Western Blot Splice Integrity',
      journalPreset: 'nature',
      columnSpan: 'single',
    });

    // Lanes [1, 2, 3, 5, 6] from gel_1 (omitting lane 4) + lane 1 from gel_2 (cross-gel)
    const result = composer.addBlotStripPanel({
      panelId: 'blot_pakt',
      targetProtein: 'p-AKT',
      expectedKda: 60,
      sourceAssetId: 'raw_blot_1',
      totalLanesOnRawGel: 6,
      bandHeightPx: 20,
      cropMarginAbovePx: 110,
      cropMarginBelowPx: 108,
      lanes: [
        { laneIndex: 1, sourceGelId: 'gel_1', sampleLabel: 'Veh_1' },
        { laneIndex: 2, sourceGelId: 'gel_1', sampleLabel: 'Veh_2' },
        { laneIndex: 3, sourceGelId: 'gel_1', sampleLabel: 'Drug_1' },
        { laneIndex: 5, sourceGelId: 'gel_1', sampleLabel: 'Drug_2' },
        { laneIndex: 6, sourceGelId: 'gel_1', sampleLabel: 'Drug_3' },
        { laneIndex: 1, sourceGelId: 'gel_2', sampleLabel: 'PosCtrl' },
      ],
      kdaTicks: [{ value: 60, unit: 'kDa', yOffsetMm: 12 }],
    });

    expect(result.splice.spliced).toBe(true);
    expect(result.splice.hasCrossGelSplice).toBe(true);
    expect(result.splice.excludedLaneIndices).toEqual([4]);
    expect(result.splice.markers).toHaveLength(2);
    expect(result.splice.markers[0]!.afterLaneIndex).toBe(3);
    expect(result.splice.markers[0]!.crossGel).toBe(false);
    expect(result.splice.markers[1]!.afterLaneIndex).toBe(6);
    expect(result.splice.markers[1]!.style).toBe('double_border_cross_gel');
    expect(result.cropMarginSeverity).toBe('ok');

    // Attempting to remove either required splice marker throws StructuralSpliceError
    expect(() => composer.removeSpliceMarker('blot_pakt', 3)).toThrow(StructuralSpliceError);
    expect(() => composer.removeSpliceMarker('blot_pakt', 6)).toThrow(StructuralSpliceError);

    // Contiguous same-gel lanes produce zero splice markers
    const contiguous = computeStructuralSpliceMarkers(
      [
        { laneIndex: 1, sourceGelId: 'gel_1' },
        { laneIndex: 2, sourceGelId: 'gel_1' },
        { laneIndex: 3, sourceGelId: 'gel_1' },
      ],
      60,
    );
    expect(contiguous.spliced).toBe(false);
    expect(contiguous.markers).toHaveLength(0);
  });

  it('builds 1-click Uncropped Source Data Package with automatic PLOS bold "X" excluded-lane markers, Okabe-Ito crop boxes, and linear adjustment log', () => {
    const composer = new FigureComposer({
      figureId: 'fig3',
      title: 'PLOS Blot Panel',
      journalPreset: 'plos',
      columnSpan: 'double',
    });

    composer.addBlotStripPanel({
      panelId: 'blot_akt',
      targetProtein: 'Total AKT',
      expectedKda: 60,
      sourceAssetId: 'raw_membrane_01',
      totalLanesOnRawGel: 6,
      lanes: [
        { laneIndex: 1, sourceGelId: 'raw_membrane_01', sampleLabel: 'Ctrl_1' },
        { laneIndex: 2, sourceGelId: 'raw_membrane_01', sampleLabel: 'Ctrl_2' },
        { laneIndex: 4, sourceGelId: 'raw_membrane_01', sampleLabel: 'Treat_1' },
        { laneIndex: 5, sourceGelId: 'raw_membrane_01', sampleLabel: 'Treat_2' },
      ],
      kdaTicks: [{ value: 60, unit: 'kDa', yOffsetMm: 10 }],
    });

    const pkg = buildUncroppedSourceDataPackage({
      mainFigure: composer.toSceneIR(),
      membranes: [
        {
          assetId: 'raw_membrane_01',
          uri: './raw/akt_chemi_16bit.tif',
          sha256: SAMPLE_SHA256,
          dtype: 'uint16',
          widthPx: 2048,
          heightPx: 1536,
          detectorCeiling: 65535,
          saturatedPixels: 0,
          displayMin: 140,
          displayMax: 48500,
          gamma: 1.0,
          invert: true,
          cutPriorToHybridization: true,
          parentMembraneId: 'mem_A',
          cutKdaCoordinates: [75, 45],
          allLanes: [
            { laneIndex: 1, sampleLabel: 'Ctrl_1', xCenterPx: 300, widthPx: 180 },
            { laneIndex: 2, sampleLabel: 'Ctrl_2', xCenterPx: 550, widthPx: 180 },
            { laneIndex: 3, sampleLabel: 'Failed_Load', xCenterPx: 800, widthPx: 180 },
            { laneIndex: 4, sampleLabel: 'Treat_1', xCenterPx: 1050, widthPx: 180 },
            { laneIndex: 5, sampleLabel: 'Treat_2', xCenterPx: 1300, widthPx: 180 },
            { laneIndex: 6, sampleLabel: 'Empty', xCenterPx: 1550, widthPx: 180 },
          ],
          kdaLadder: [
            { value: 75, unit: 'kDa', yPx: 450 },
            { value: 60, unit: 'kDa', yPx: 680 },
            { value: 50, unit: 'kDa', yPx: 890 },
          ],
        },
      ],
      panelLinks: [
        {
          mainPanelId: 'blot_akt',
          mainPanelLabel: 'A',
          targetName: 'Total AKT',
          expectedKda: 60,
          sourceAssetId: 'raw_membrane_01',
          sourceCropPx: { x: 200, y: 540, width: 1200, height: 280 },
          includedLanes: [1, 2, 4, 5],
          spliced: true,
        },
      ],
    });

    expect(pkg.manifest.recommendedSourceDataFilename).toBe('S1_raw_images.pdf');
    expect(pkg.manifest.plosExcludedLaneXEnforced).toBe(true);
    expect(pkg.sourceDataSheets).toHaveLength(1);

    const sheet = pkg.sourceDataSheets[0]!;
    // PLOS mandatory bold "X" markers placed on excluded lanes 3 and 6
    const xMarkers = sheet.annotations.filter((a) => a.kind === 'excluded_lane_x');
    expect(xMarkers).toHaveLength(2);
    expect(xMarkers.map((m) => m.laneIndex)).toEqual([3, 6]);

    // Okabe-Ito dashed crop rectangle matches palette index 0
    const cropRects = sheet.annotations.filter((a) => a.kind === 'rect');
    expect(cropRects).toHaveLength(1);
    expect(cropRects[0]!.strokeHex).toBe(OKABE_ITO_PALETTE[0].hex);
    expect(cropRects[0]!.dashed).toBe(true);

    // Cut-prior-to-hybridization disclosure & linear adjustment log verified
    expect(pkg.linearAdjustmentLog[0]!.excludedLanes).toEqual([3, 6]);
    expect(pkg.linearAdjustmentLog[0]!.saturationPassed).toBe(true);
    expect(pkg.methodsBoilerplate).toContain('S1_raw_images.pdf');
    expect(pkg.methodsBoilerplate).toContain('cut horizontally prior to primary antibody hybridization');
    expect(pkg.methodsBoilerplate).toContain('"X" indicators');
  });

  it('builds split-channel grids and zoomed insets with nearest-neighbor default & calibrated scale bars', () => {
    const composer = new FigureComposer({
      figureId: 'fig4',
      title: 'Confocal Split Grid + Inset',
      journalPreset: 'elife',
      columnSpan: 'double',
    });

    const scale = computeOptimalScaleBar(40, 1024, 0.2).scaleBar;
    const gridPanels = composer.addSplitChannelGrid({
      gridId: 'g1',
      sourceAssetId: 'raw_confocal',
      channels: [
        { channelIndex: 0, name: 'DAPI', mergeColorHex: '#00FFFF', displayGroupId: 'dg_dapi' },
        { channelIndex: 1, name: 'Ki67', mergeColorHex: '#FF00FF', displayGroupId: 'dg_ki67' },
      ],
      scaleBar: scale,
    });
    expect(gridPanels).toHaveLength(3); // DAPI + Ki67 + Merge

    const inset = composer.addZoomedInset({
      parentPanelId: 'g1_merge',
      insetPanelId: 'g1_inset',
      parentCropPx: { x: 0, y: 0, width: 1024, height: 1024 },
      insetCropPx: { x: 400, y: 400, width: 128, height: 128 },
      insetBoundsMm: { xMm: 10, yMm: 75, widthMm: 35, heightMm: 35 },
      physicalSizeUmPerPx: 0.2,
    });

    expect(inset.interpolation).toBe('nearest');
    expect(inset.insetParentId).toBe('g1_merge');
    expect(inset.scaleBar).toBeDefined();
    expect(composer.preflight().passed).toBe(true);
  });

  it('flags tight blot crops (<5 BW warn, <2.5 BW error) and journal preflight violations (PLOS font/DPI, missing scale bar)', () => {
    const composer = new FigureComposer({
      figureId: 'fig5',
      title: 'Preflight Guardrails',
      journalPreset: 'plos',
      columnSpan: 'single',
    });

    const tightWarn = composer.addBlotStripPanel({
      panelId: 'blot_warn',
      targetProtein: 'ERK',
      bandHeightPx: 20,
      cropMarginAbovePx: 70, // 3.5 BW -> warning
      cropMarginBelowPx: 110,
      lanes: [
        { laneIndex: 1, sourceGelId: 'g1' },
        { laneIndex: 2, sourceGelId: 'g1' },
      ],
    });
    expect(tightWarn.cropMarginSeverity).toBe('warning');

    const tightErr = composer.addBlotStripPanel({
      panelId: 'blot_err',
      targetProtein: 'p-ERK',
      bandHeightPx: 20,
      cropMarginAbovePx: 30, // 1.5 BW -> error
      cropMarginBelowPx: 40,
      lanes: [
        { laneIndex: 1, sourceGelId: 'g1' },
        { laneIndex: 2, sourceGelId: 'g1' },
      ],
    });
    expect(tightErr.cropMarginSeverity).toBe('error');

    // Micrograph without scale bar + disallowed font triggers preflight errors
    composer.addPanel({ panelId: 'micro_no_scale', kind: 'micrograph' });
    composer.addAnnotation({
      id: 'bad_font',
      kind: 'text',
      xMm: 5,
      yMm: 5,
      text: 'Comic Sans not allowed',
      fontFamily: 'Comic Sans MS',
      fontPt: 6, // below PLOS 8 pt minimum too!
      bold: false,
      colorHex: '#000000',
      layerGroup: 'annotations',
    });

    const report = composer.preflight();
    expect(report.passed).toBe(false);
    const codes = report.errors.map((e) => e.code);
    expect(codes).toContain('MISSING_SCALE_BAR');
    expect(codes).toContain('DISALLOWED_FONT_FAMILY');
    expect(codes).toContain('FONT_BELOW_MINIMUM');
  });

  it('rejects duplicate panelIds and catches invalid labels, maxFontPt, scaleBar fontPt, and off-canvas panel bounds in preflight', () => {
    const composer = new FigureComposer({
      figureId: 'fig6',
      title: 'Preflight & Duplicate PanelId Hardening',
      journalPreset: 'nature',
      columnSpan: 'double',
    });

    composer.addBlotStripPanel({
      panelId: 'blot_dup',
      targetProtein: 'p-AKT',
      lanes: [
        { laneIndex: 1, sourceGelId: 'g1' },
        { laneIndex: 3, sourceGelId: 'g1' },
      ],
    });
    expect(() =>
      composer.addBlotStripPanel({
        panelId: 'blot_dup',
        targetProtein: 'Contiguous Attempt',
        lanes: [
          { laneIndex: 1, sourceGelId: 'g1' },
          { laneIndex: 2, sourceGelId: 'g1' },
        ],
      }),
    ).toThrow(/Duplicate panelId/);
    expect(() => composer.addPanel({ panelId: 'blot_dup', kind: 'quant_plot' })).toThrow(/Duplicate panelId/);
    expect(() => composer.removeSpliceMarker('blot_dup', 1)).toThrow(StructuralSpliceError);

    // Switching to PLOS single column rescales panels to stay inside 66.8 mm width
    const plosRescaled = composer.switchJournalPreset('plos', 'single');
    expect(plosRescaled.widthMm).toBe(66.8);
    expect(plosRescaled.panels[0]!.boundsMm.xMm + plosRescaled.panels[0]!.boundsMm.widthMm).toBeLessThanOrEqual(66.81);
    expect(composer.preflight().passed).toBe(true);

    // Crafted FigureSceneIR with invalid panel label ("1"), off-canvas bounds, 48pt annotation, and 7pt PLOS scale bar
    const badScene = composer.toSceneIR();
    badScene.panels[0]!.label = '1';
    badScene.panels[0]!.boundsMm = { xMm: 94, yMm: 10, widthMm: 83, heightMm: 38 };
    badScene.panels[0]!.scaleBar = computeOptimalScaleBar(40, 1024, 0.2, { fontPt: 7 }).scaleBar;
    badScene.annotations.push({
      id: 'huge_font',
      kind: 'text',
      xMm: 5,
      yMm: 5,
      text: 'Oversized 48pt title',
      fontFamily: 'Arial',
      fontPt: 48,
      bold: false,
      colorHex: '#000000',
      layerGroup: 'annotations',
    });

    const badReport = preflightFigureScene(badScene);
    expect(badReport.passed).toBe(false);
    const badCodes = badReport.errors.map((e) => e.code);
    expect(badCodes).toContain('PANEL_LABEL_MISMATCH');
    expect(badCodes).toContain('PANEL_OUT_OF_BOUNDS');
    expect(badCodes).toContain('SCALE_BAR_FONT_BELOW_MINIMUM');
    expect(badCodes).toContain('FONT_ABOVE_MAXIMUM');
  });
});
