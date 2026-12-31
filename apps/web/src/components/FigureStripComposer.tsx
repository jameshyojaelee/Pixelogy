import { useEffect, useMemo, useState } from 'react'
import { CheckCircle2, Download, FileJson, Image as ImageIcon, Layers3, ShieldAlert, Upload } from 'lucide-react'
import {
  FigureSceneIRSchema,
  JOURNAL_PRESETS,
  OKABE_ITO_PALETTE,
  type FigurePanel,
  type FigureSceneIR,
  type ScaleBarSpec,
  type SourceCropPx,
} from '@pixelogy/data'
import {
  buildUncroppedSourceDataPackage,
  computeOptimalScaleBar,
} from '@pixelogy/core'
import type { Session } from '../studio'
import { clamp, download, effectivePixelSize, stats } from '../lib/model'
import { handoffCalibratedImageToFigSmith } from '../lib/osi-handoff'
import { preview, stainPlane } from './Viewport'

export type FigureTemplateId = 'channel_strip_inset' | 'before_after_split' | 'ortho_3d_plate'
export type SupportedJournalKey = 'nature' | 'cell' | 'science' | 'plos'
export type LabelCaseMode = 'lowercase_bold' | 'uppercase_bold'

export interface InsetCalloutSpecIR {
  parentPanelId: string
  insetPanelId: string
  cropRectPx: SourceCropPx
  borderColorHex: string
  strokeWidthPt: number
  connectorLines: boolean
  label?: string
}

export interface FigureSceneIRWithCallouts extends FigureSceneIR {
  insetCallouts: InsetCalloutSpecIR[]
  inset_callouts: InsetCalloutSpecIR[]
}

export interface PreflightCheckItem {
  id: 'dpi' | 'font' | 'scale_bar' | 'colorblind' | 'width_mm'
  label: string
  passed: boolean
  detail: string
}

export interface FigureStripPreflightReport {
  journalId: SupportedJournalKey
  journalLabel: string
  passed: boolean
  checks: PreflightCheckItem[]
}

export interface FigureStripBuildInput {
  figureId?: string
  title: string
  sourceAssetId: string
  widthPx: number
  heightPx: number
  channelNames: readonly string[]
  channelLuts: readonly string[]
  umPerPx?: number | null
  journalPreset: SupportedJournalKey
  columnSpan: 'single' | 'double'
  template: FigureTemplateId
  labelCase: LabelCaseMode
  fontPt?: number
  insetRoiPx: { x: number; y: number; size: number }
}

const JOURNAL_LABELS: Record<SupportedJournalKey, string> = {
  nature: 'Nature',
  cell: 'Cell',
  science: 'Science',
  plos: 'PLOS-PACE',
}

const TEMPLATE_LABELS: Record<FigureTemplateId, string> = {
  channel_strip_inset: 'Grayscale Channels + Colorblind-Safe Merge + Zoom Inset',
  before_after_split: 'Before / After Restoration Split',
  ortho_3d_plate: '3D Ortho XY / XZ / YZ + Volume Plate',
}

function panelLetter(index: number, labelCase: LabelCaseMode): string {
  const ch = String.fromCharCode(65 + (index % 26))
  return labelCase === 'lowercase_bold' ? ch.toLowerCase() : ch
}

function r3(v: number): number {
  return Number(v.toFixed(3))
}

function computeBarSpec(
  panelWidthMm: number,
  cropWidthPx: number,
  umPerPx: number | null | undefined,
  fontPt: number,
): ScaleBarSpec | undefined {
  if (!umPerPx || !Number.isFinite(umPerPx) || umPerPx <= 0) return undefined
  try {
    const res = computeOptimalScaleBar(panelWidthMm, cropWidthPx, umPerPx, {
      colorHex: '#FFFFFF',
      fontPt,
      position: 'bottom_right',
    })
    return {
      ...res.scaleBar,
      physicalSizeUmPerPx: umPerPx,
      showLabel: true,
    }
  } catch {
    return undefined
  }
}

export function checkColorblindSafeLuts(luts: readonly string[]): { safe: boolean; detail: string } {
  const lower = luts.map((l) => l.toLowerCase())
  const hasRed = lower.some((l) => l === 'red')
  const hasGreen = lower.some((l) => l === 'green')
  if (hasRed && hasGreen) {
    return {
      safe: false,
      detail: 'Red + Green pair detected; switch merge to Magenta + Cyan/Green (Okabe-Ito).',
    }
  }
  return {
    safe: true,
    detail: 'Colorblind-safe grayscale / Cyan-Magenta-Yellow merge LUTs verified.',
  }
}

export function buildFigureStripSceneIR(input: FigureStripBuildInput): {
  scene: FigureSceneIRWithCallouts
  preflight: FigureStripPreflightReport
  zoomFactor: number
  panelTitles: Record<string, string>
} {
  const preset = JOURNAL_PRESETS[input.journalPreset]
  const widthMm =
    input.columnSpan === 'double' ? preset.columnWidthsMm.double : preset.columnWidthsMm.single
  const fontPt = Math.max(input.fontPt ?? 8, preset.minFontPt)
  const imgW = Math.max(16, Math.round(input.widthPx))
  const imgH = Math.max(16, Math.round(input.heightPx))

  const roiSize = clamp(Math.round(input.insetRoiPx.size), 12, Math.min(imgW, imgH))
  const roiX = clamp(Math.round(input.insetRoiPx.x), 0, Math.max(0, imgW - roiSize))
  const roiY = clamp(Math.round(input.insetRoiPx.y), 0, Math.max(0, imgH - roiSize))
  const cropRect: SourceCropPx = { x: roiX, y: roiY, width: roiSize, height: roiSize }

  const margin = 5
  const gap = 3.5
  const topPad = 9
  const aspect = imgH / imgW

  const panels: FigurePanel[] = []
  const insetCallouts: InsetCalloutSpecIR[] = []
  const panelTitles: Record<string, string> = {}

  let heightMm = 48
  let zoomFactor = 1

  if (input.template === 'channel_strip_inset') {
    const numCh = clamp(input.channelNames.length, 1, 3)
    const totalCols = numCh + 2 // grayscale channels + merge + zoom inset
    const panelW = r3((widthMm - margin * 2 - gap * (totalCols - 1)) / totalCols)
    const panelH = r3(clamp(panelW * aspect, 14, 54))
    heightMm = r3(topPad + panelH + margin + 4)

    const fullBar = computeBarSpec(panelW, imgW, input.umPerPx, fontPt)
    const insetBar = computeBarSpec(panelW, cropRect.width, input.umPerPx, fontPt)
    zoomFactor = r3((panelW / cropRect.width) / (panelW / imgW))

    for (let c = 0; c < numCh; c++) {
      const pid = `panel_ch_${c}`
      panelTitles[pid] = `${input.channelNames[c] ?? `Ch${c + 1}`} (Gray)`
      panels.push({
        panelId: pid,
        label: panelLetter(panels.length, input.labelCase),
        kind: 'split_channel_grid',
        boundsMm: { xMm: r3(margin + c * (panelW + gap)), yMm: topPad, widthMm: panelW, heightMm: panelH },
        sourceAssetId: input.sourceAssetId,
        channelIndices: [c],
        zIndex: 0,
        tIndex: 0,
        interpolation: 'nearest',
        effectiveDpi: Math.round((imgW * 25.4) / panelW),
        scaleBar: c === 0 ? fullBar : undefined,
        spliceMarkers: [],
        kdaTicks: [],
        layerGroup: 'panels',
      })
    }

    const mergeId = 'panel_merge'
    const mergeCol = numCh
    panelTitles[mergeId] = 'CVD-Safe Merge'
    panels.push({
      panelId: mergeId,
      label: panelLetter(panels.length, input.labelCase),
      kind: 'micrograph',
      boundsMm: {
        xMm: r3(margin + mergeCol * (panelW + gap)),
        yMm: topPad,
        widthMm: panelW,
        heightMm: panelH,
      },
      sourceAssetId: input.sourceAssetId,
      channelIndices: Array.from({ length: numCh }, (_, i) => i),
      zIndex: 0,
      tIndex: 0,
      interpolation: 'nearest',
      effectiveDpi: Math.round((imgW * 25.4) / panelW),
      scaleBar: fullBar,
      spliceMarkers: [],
      kdaTicks: [],
      layerGroup: 'panels',
    })

    const insetId = 'panel_inset'
    const insetCol = numCh + 1
    panelTitles[insetId] = `Zoom Inset (${zoomFactor.toFixed(1)}×)`
    panels.push({
      panelId: insetId,
      label: panelLetter(panels.length, input.labelCase),
      kind: 'inset_zoom',
      boundsMm: {
        xMm: r3(margin + insetCol * (panelW + gap)),
        yMm: topPad,
        widthMm: panelW,
        heightMm: panelH,
      },
      sourceAssetId: input.sourceAssetId,
      sourceCropPx: cropRect,
      channelIndices: Array.from({ length: numCh }, (_, i) => i),
      zIndex: 0,
      tIndex: 0,
      interpolation: 'nearest',
      effectiveDpi: Math.round((cropRect.width * 25.4) / panelW),
      insetParentId: mergeId,
      scaleBar: insetBar,
      spliceMarkers: [],
      kdaTicks: [],
      layerGroup: 'insets',
    })

    insetCallouts.push({
      parentPanelId: mergeId,
      insetPanelId: insetId,
      cropRectPx: cropRect,
      borderColorHex: OKABE_ITO_PALETTE[0].hex,
      strokeWidthPt: 1.0,
      connectorLines: true,
      label: `ROI (${zoomFactor.toFixed(1)}×)`,
    })
  } else if (input.template === 'before_after_split') {
    const totalCols = 3 // Raw Before + Restored After + Zoom Inset
    const panelW = r3((widthMm - margin * 2 - gap * (totalCols - 1)) / totalCols)
    const panelH = r3(clamp(panelW * aspect, 18, 56))
    heightMm = r3(topPad + panelH + margin + 4)

    const fullBar = computeBarSpec(panelW, imgW, input.umPerPx, fontPt)
    const insetBar = computeBarSpec(panelW, cropRect.width, input.umPerPx, fontPt)
    zoomFactor = r3(imgW / cropRect.width)

    panelTitles['panel_raw'] = 'Raw (Before)'
    panels.push({
      panelId: 'panel_raw',
      label: panelLetter(0, input.labelCase),
      kind: 'micrograph',
      boundsMm: { xMm: margin, yMm: topPad, widthMm: panelW, heightMm: panelH },
      sourceAssetId: input.sourceAssetId,
      channelIndices: [0],
      zIndex: 0,
      tIndex: 0,
      interpolation: 'nearest',
      effectiveDpi: Math.round((imgW * 25.4) / panelW),
      scaleBar: fullBar,
      spliceMarkers: [],
      kdaTicks: [],
      layerGroup: 'panels',
    })

    panelTitles['panel_restored'] = 'Restored (After)'
    panels.push({
      panelId: 'panel_restored',
      label: panelLetter(1, input.labelCase),
      kind: 'micrograph',
      boundsMm: { xMm: r3(margin + panelW + gap), yMm: topPad, widthMm: panelW, heightMm: panelH },
      sourceAssetId: input.sourceAssetId,
      channelIndices: [0],
      zIndex: 0,
      tIndex: 0,
      interpolation: 'nearest',
      effectiveDpi: Math.round((imgW * 25.4) / panelW),
      scaleBar: fullBar,
      spliceMarkers: [],
      kdaTicks: [],
      layerGroup: 'panels',
    })

    panelTitles['panel_inset'] = `Detail (${zoomFactor.toFixed(1)}×)`
    panels.push({
      panelId: 'panel_inset',
      label: panelLetter(2, input.labelCase),
      kind: 'inset_zoom',
      boundsMm: { xMm: r3(margin + 2 * (panelW + gap)), yMm: topPad, widthMm: panelW, heightMm: panelH },
      sourceAssetId: input.sourceAssetId,
      sourceCropPx: cropRect,
      channelIndices: [0],
      zIndex: 0,
      tIndex: 0,
      interpolation: 'nearest',
      effectiveDpi: Math.round((cropRect.width * 25.4) / panelW),
      insetParentId: 'panel_restored',
      scaleBar: insetBar,
      spliceMarkers: [],
      kdaTicks: [],
      layerGroup: 'insets',
    })

    insetCallouts.push({
      parentPanelId: 'panel_restored',
      insetPanelId: 'panel_inset',
      cropRectPx: cropRect,
      borderColorHex: OKABE_ITO_PALETTE[1].hex,
      strokeWidthPt: 1.0,
      connectorLines: true,
      label: `Zoom (${zoomFactor.toFixed(1)}×)`,
    })
  } else {
    // 3D Ortho XY / XZ / YZ + Volume Plate (2x2 grid)
    const panelW = r3((widthMm - margin * 2 - gap) / 2)
    const panelH = r3(clamp(panelW * 0.65, 16, 42))
    heightMm = r3(topPad + panelH * 2 + gap + margin + 5)
    const fullBar = computeBarSpec(panelW, imgW, input.umPerPx, fontPt)
    const insetBar = computeBarSpec(panelW, cropRect.width, input.umPerPx, fontPt)
    zoomFactor = r3(imgW / cropRect.width)

    const orthoSpecs: [string, string, number, number, FigurePanel['kind'], boolean][] = [
      ['panel_xy', 'XY Mid-Slice', margin, topPad, 'micrograph', false],
      ['panel_xz', 'XZ Orthogonal', r3(margin + panelW + gap), topPad, 'micrograph', false],
      ['panel_yz', 'YZ Orthogonal', margin, r3(topPad + panelH + gap + 3), 'micrograph', false],
      ['panel_vol', `3D Volume / Inset (${zoomFactor.toFixed(1)}×)`, r3(margin + panelW + gap), r3(topPad + panelH + gap + 3), 'inset_zoom', true],
    ]
    orthoSpecs.forEach(([pid, title, xMm, yMm, kind, isInset], idx) => {
      panelTitles[pid] = title
      panels.push({
        panelId: pid,
        label: panelLetter(idx, input.labelCase),
        kind,
        boundsMm: { xMm, yMm, widthMm: panelW, heightMm: panelH },
        sourceAssetId: input.sourceAssetId,
        sourceCropPx: isInset ? cropRect : undefined,
        channelIndices: [0],
        zIndex: 0,
        tIndex: 0,
        interpolation: 'nearest',
        effectiveDpi: Math.round(((isInset ? cropRect.width : imgW) * 25.4) / panelW),
        insetParentId: isInset ? 'panel_xy' : undefined,
        scaleBar: isInset ? insetBar : fullBar,
        spliceMarkers: [],
        kdaTicks: [],
        layerGroup: isInset ? 'insets' : 'panels',
      })
    })
    insetCallouts.push({
      parentPanelId: 'panel_xy',
      insetPanelId: 'panel_vol',
      cropRectPx: cropRect,
      borderColorHex: OKABE_ITO_PALETTE[0].hex,
      strokeWidthPt: 1.0,
      connectorLines: true,
      label: `3D ROI (${zoomFactor.toFixed(1)}×)`,
    })
  }

  const baseScene = FigureSceneIRSchema.parse({
    schemaVersion: 'figure-scene-ir-v1',
    figureId: input.figureId ?? 'fig_strip_1',
    title: input.title,
    journalPreset: input.journalPreset,
    widthMm,
    heightMm,
    targetDpi: Math.max(300, preset.minDpi),
    backgroundColorHex: '#FFFFFF',
    colorProfile: 'sRGB_IEC61966_2_1',
    editableText: true,
    losslessOnly: true,
    panels,
    annotations: panels.map((p) => ({
      id: `lbl_${p.panelId}`,
      kind: 'text' as const,
      xMm: p.boundsMm.xMm,
      yMm: Math.max(3, r3(p.boundsMm.yMm - 1.5)),
      text: p.label,
      fontFamily: preset.allowedFonts[0] ?? 'Arial',
      fontPt: Math.max(fontPt, preset.panelLabelPt),
      bold: true,
      colorHex: '#000000',
      layerGroup: 'panel_labels',
    })),
  })

  const scene: FigureSceneIRWithCallouts = {
    ...baseScene,
    insetCallouts,
    inset_callouts: insetCallouts,
  }

  const mainPanel = panels.find((p) => p.kind === 'micrograph') ?? panels[0]!
  const effectiveDpi = Math.floor((imgW * 25.4) / Math.max(1, mainPanel.boundsMm.widthMm))
  const dpiOk = effectiveDpi >= 300 && (!preset.maxDpi || scene.targetDpi <= preset.maxDpi)
  const fontOk = fontPt >= 8 && fontPt >= preset.minFontPt
  const insetPanel = panels.find((p) => p.kind === 'inset_zoom')
  const scaleBarOk = Boolean(mainPanel.scaleBar) && (!insetPanel || Boolean(insetPanel.scaleBar))
  const cvd = checkColorblindSafeLuts(input.channelLuts)
  const widthOk = widthMm <= preset.columnWidthsMm.double + 0.5 && heightMm <= preset.maxHeightMm + 0.5

  const checks: PreflightCheckItem[] = [
    {
      id: 'dpi',
      label: 'Resolution (≥ 300 DPI)',
      passed: dpiOk,
      detail: `Effective ${effectiveDpi} DPI · target ${scene.targetDpi} DPI (min ${preset.minDpi}${preset.maxDpi ? `, max ${preset.maxDpi}` : ''})`,
    },
    {
      id: 'font',
      label: 'Typography (≥ 8 pt)',
      passed: fontOk,
      detail: `Labels ${fontPt} pt ${preset.allowedFonts[0] ?? 'Arial'} (journal min ${preset.minFontPt} pt)`,
    },
    {
      id: 'scale_bar',
      label: 'Calibrated Scale Bars',
      passed: scaleBarOk,
      detail: scaleBarOk
        ? `Main ${mainPanel.scaleBar!.physicalLength} ${mainPanel.scaleBar!.unit} + Inset ${insetPanel?.scaleBar?.physicalLength ?? ''} ${insetPanel?.scaleBar?.unit ?? ''}`.trim()
        : 'Physical µm/px calibration missing; calibrate via Line ROI.',
    },
    {
      id: 'colorblind',
      label: 'Colorblind Safety',
      passed: cvd.safe,
      detail: cvd.detail,
    },
    {
      id: 'width_mm',
      label: 'Physical Width (mm)',
      passed: widthOk,
      detail: `${widthMm} × ${heightMm} mm (max ${preset.columnWidthsMm.double} × ${preset.maxHeightMm} mm)`,
    },
  ]

  return {
    scene,
    preflight: {
      journalId: input.journalPreset,
      journalLabel: JOURNAL_LABELS[input.journalPreset],
      passed: checks.every((c) => c.passed),
      checks,
    },
    zoomFactor,
    panelTitles,
  }
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;')
}

/**
 * Render editable vector SVG in exact physical millimeter coordinates, including
 * zoom-inset ROI callout rectangle, dashed connector leader lines, panel labels, and scale bars.
 */
export function renderFigureStripSvg(
  scene: FigureSceneIRWithCallouts,
  opts: {
    widthPx: number
    heightPx: number
    panelTitles: Record<string, string>
    previewDataUrl?: string
  },
): string {
  const W = scene.widthMm
  const H = scene.heightMm
  const lines: string[] = []
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}mm" height="${H}mm" viewBox="0 0 ${W} ${H}">`,
  )
  lines.push(`  <rect x="0" y="0" width="${W}" height="${H}" fill="${scene.backgroundColorHex}" />`)

  const panelById = new Map<string, FigurePanel>()
  for (const p of scene.panels) panelById.set(p.panelId, p)

  // Clip paths for zoomed inset panels
  lines.push('  <defs>')
  for (const p of scene.panels) {
    lines.push(
      `    <clipPath id="clip_${escapeXml(p.panelId)}"><rect x="${p.boundsMm.xMm}" y="${p.boundsMm.yMm}" width="${p.boundsMm.widthMm}" height="${p.boundsMm.heightMm}" /></clipPath>`,
    )
  }
  lines.push('  </defs>')

  // Panels
  for (const p of scene.panels) {
    const { xMm, yMm, widthMm, heightMm } = p.boundsMm
    const fillBg = p.kind === 'split_channel_grid' ? '#121417' : '#0b0d11'
    lines.push(`  <g id="${escapeXml(p.panelId)}">`)
    lines.push(
      `    <rect x="${xMm}" y="${yMm}" width="${widthMm}" height="${heightMm}" fill="${fillBg}" stroke="#27272a" stroke-width="0.25" />`,
    )
    if (opts.previewDataUrl) {
      if (p.sourceCropPx && opts.widthPx > 0 && opts.heightPx > 0) {
        const scaleX = widthMm / (p.sourceCropPx.width / opts.widthPx)
        const scaleY = heightMm / (p.sourceCropPx.height / opts.heightPx)
        const imgX = r3(xMm - (p.sourceCropPx.x / opts.widthPx) * scaleX)
        const imgY = r3(yMm - (p.sourceCropPx.y / opts.heightPx) * scaleY)
        lines.push(
          `    <image href="${escapeXml(opts.previewDataUrl)}" x="${imgX}" y="${imgY}" width="${r3(scaleX)}" height="${r3(scaleY)}" preserveAspectRatio="none" clip-path="url(#clip_${escapeXml(p.panelId)})" style="image-rendering:pixelated" />`,
        )
      } else {
        const filterAttr = p.kind === 'split_channel_grid' ? ' style="filter:grayscale(100%)"' : ''
        lines.push(
          `    <image href="${escapeXml(opts.previewDataUrl)}" x="${xMm}" y="${yMm}" width="${widthMm}" height="${heightMm}" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip_${escapeXml(p.panelId)})"${filterAttr} />`,
        )
      }
    }
    // Panel label & title
    const title = opts.panelTitles[p.panelId] ?? p.panelId
    lines.push(
      `    <text x="${xMm}" y="${r3(yMm - 1.5)}" font-family="Arial, Helvetica, sans-serif" font-size="3.1" font-weight="700" fill="#09090b">${escapeXml(p.label)}</text>`,
    )
    lines.push(
      `    <text x="${r3(xMm + 3.6)}" y="${r3(yMm - 1.6)}" font-family="Arial, Helvetica, sans-serif" font-size="2.3" fill="#3f3f46">${escapeXml(title)}</text>`,
    )

    // Calibrated scale bar
    if (p.scaleBar) {
      const cropW = p.sourceCropPx?.width ?? opts.widthPx
      const umPerPx = p.scaleBar.physicalSizeUmPerPx ?? 1
      const barUm =
        p.scaleBar.unit === 'mm'
          ? p.scaleBar.physicalLength * 1000
          : p.scaleBar.unit === 'nm'
            ? p.scaleBar.physicalLength / 1000
            : p.scaleBar.physicalLength
      const frac = clamp(barUm / Math.max(1e-6, cropW * umPerPx), 0.1, 0.45)
      const barW = r3(widthMm * frac)
      const barH = Math.max(0.6, p.scaleBar.barHeightMm)
      const bx = r3(xMm + widthMm - barW - 1.5)
      const by = r3(yMm + heightMm - barH - 1.5)
      lines.push(
        `    <rect x="${bx}" y="${by}" width="${barW}" height="${barH}" fill="${p.scaleBar.colorHex}" />`,
      )
      if (p.scaleBar.showLabel) {
        const unitLabel = p.scaleBar.unit === 'um' ? 'µm' : p.scaleBar.unit
        lines.push(
          `    <text x="${r3(bx + barW / 2)}" y="${r3(by - 0.8)}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="2.1" fill="${p.scaleBar.colorHex}">${p.scaleBar.physicalLength} ${unitLabel}</text>`,
        )
      }
    }
    lines.push('  </g>')
  }

  // Zoom-inset callout ROI boxes + connector leader lines
  lines.push('  <g id="inset_callouts">')
  for (const callout of scene.insetCallouts) {
    const parent = panelById.get(callout.parentPanelId)
    const inset = panelById.get(callout.insetPanelId)
    if (!parent || !inset || opts.widthPx <= 0 || opts.heightPx <= 0) continue
    const rx = r3(parent.boundsMm.xMm + (callout.cropRectPx.x / opts.widthPx) * parent.boundsMm.widthMm)
    const ry = r3(parent.boundsMm.yMm + (callout.cropRectPx.y / opts.heightPx) * parent.boundsMm.heightMm)
    const rw = r3((callout.cropRectPx.width / opts.widthPx) * parent.boundsMm.widthMm)
    const rh = r3((callout.cropRectPx.height / opts.heightPx) * parent.boundsMm.heightMm)
    const strokeMm = r3(callout.strokeWidthPt * 0.352778)

    lines.push(
      `    <rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="none" stroke="${callout.borderColorHex}" stroke-width="${strokeMm}" />`,
    )
    lines.push(
      `    <rect x="${inset.boundsMm.xMm}" y="${inset.boundsMm.yMm}" width="${inset.boundsMm.widthMm}" height="${inset.boundsMm.heightMm}" fill="none" stroke="${callout.borderColorHex}" stroke-width="${strokeMm}" />`,
    )
    if (callout.connectorLines) {
      const fromX = r3(rx + rw)
      lines.push(
        `    <line x1="${fromX}" y1="${ry}" x2="${inset.boundsMm.xMm}" y2="${inset.boundsMm.yMm}" stroke="${callout.borderColorHex}" stroke-width="${r3(strokeMm * 0.75)}" stroke-dasharray="1.1 0.8" />`,
      )
      lines.push(
        `    <line x1="${fromX}" y1="${r3(ry + rh)}" x2="${inset.boundsMm.xMm}" y2="${r3(inset.boundsMm.yMm + inset.boundsMm.heightMm)}" stroke="${callout.borderColorHex}" stroke-width="${r3(strokeMm * 0.75)}" stroke-dasharray="1.1 0.8" />`,
      )
    }
  }
  lines.push('  </g>')
  lines.push('</svg>')
  return lines.join('\n')
}

export function FigureStripComposer({ v }: { v: Session }) {
  const { d, s } = v
  const [template, setTemplate] = useState<FigureTemplateId>('channel_strip_inset')
  const [journal, setJournal] = useState<SupportedJournalKey>('nature')
  const [columnSpan, setColumnSpan] = useState<'single' | 'double'>('double')
  const [labelCase, setLabelCase] = useState<LabelCaseMode>('lowercase_bold')
  const [fontPt, setFontPt] = useState(8)
  const [previewUrl, setPreviewUrl] = useState('')
  const [handoffBusy, setHandoffBusy] = useState(false)

  const minDim = Math.max(16, Math.min(d.width, d.height))
  const [roiSize, setRoiSize] = useState(() => Math.max(16, Math.round(minDim * 0.25)))
  const [roiX, setRoiX] = useState(() => Math.round((d.width - Math.round(minDim * 0.25)) / 2))
  const [roiY, setRoiY] = useState(() => Math.round((d.height - Math.round(minDim * 0.25)) / 2))

  useEffect(() => {
    const defSize = Math.max(16, Math.round(Math.min(d.width, d.height) * 0.25))
    setRoiSize(defSize)
    setRoiX(Math.max(0, Math.round((d.width - defSize) / 2)))
    setRoiY(Math.max(0, Math.round((d.height - defSize) / 2)))
  }, [d.width, d.height])

  useEffect(() => {
    let live = true
    void preview(d, { ...s, projection: 'Slice' }, Math.min(512, Math.max(d.width, d.height)), false, [], stainPlane(v))
      .then((u) => {
        if (live) setPreviewUrl(u)
      })
      .catch(() => {
        if (live) setPreviewUrl('')
      })
    return () => {
      live = false
    }
  }, [d, s, v.wasmSnap])

  const effPx = effectivePixelSize(d, s)

  const { scene, preflight, zoomFactor, panelTitles } = useMemo(
    () =>
      buildFigureStripSceneIR({
        figureId: `fig_${d.name.replace(/[^a-zA-Z0-9]+/g, '_').slice(0, 20) || 'strip'}`,
        title: d.name,
        sourceAssetId: d.fixtureId ?? d.name,
        widthPx: d.width,
        heightPx: d.height,
        channelNames: d.names,
        channelLuts: s.channels.map((c) => c.lut),
        umPerPx: effPx,
        journalPreset: journal,
        columnSpan,
        template,
        labelCase,
        fontPt,
        insetRoiPx: { x: roiX, y: roiY, size: roiSize },
      }),
    [d, s.channels, effPx, journal, columnSpan, template, labelCase, fontPt, roiX, roiY, roiSize],
  )

  const svgMarkup = useMemo(
    () =>
      renderFigureStripSvg(scene, {
        widthPx: d.width,
        heightPx: d.height,
        panelTitles,
        previewDataUrl: previewUrl || undefined,
      }),
    [scene, d.width, d.height, panelTitles, previewUrl],
  )

  function switchJournal(next: SupportedJournalKey) {
    setJournal(next)
    setLabelCase(JOURNAL_PRESETS[next].panelLabelCase)
  }

  function exportEditableSvg() {
    const stem = d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(`${stem}-${journal}-${template}.svg`, new Blob([svgMarkup], { type: 'image/svg+xml' }))
    v.u.notify(`Exported editable ${JOURNAL_LABELS[journal]} SVG (${scene.widthMm} mm)`)
  }

  function exportSceneJson() {
    const stem = d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(
      `${stem}-${journal}-figure-scene-ir.json`,
      new Blob([JSON.stringify(scene, null, 2)], { type: 'application/json' }),
    )
    v.u.notify(`Exported FigureSceneIR JSON with ${scene.insetCallouts.length} inset callout(s)`)
  }

  function exportUncroppedSourceData() {
    const c = s.channels[v.ch] ?? s.channels[0]!
    const pack = buildUncroppedSourceDataPackage({
      mainFigure: scene,
      forcePlosExcludedLaneX: journal === 'plos',
      membranes: [
        {
          assetId: d.fixtureId ?? d.name,
          uri: d.fixtureId ? 'fixture:' + d.fixtureId : './raw/' + encodeURIComponent(d.name),
          sha256: d.sha256 ?? 'unavailable',
          dtype: d.planes[0]![0] instanceof Float32Array ? 'float32' : 'uint16',
          widthPx: d.width,
          heightPx: d.height,
          detectorCeiling: Number.isFinite(d.ceiling) ? d.ceiling : 65535,
          saturatedPixels:
            v.wasmSnap?.saturation?.saturated_pixel_count ?? stats(d.planes[s.z]![v.ch]!, d.ceiling).clipped,
          displayMin: c.min,
          displayMax: c.max,
          gamma: c.gamma,
          invert: c.lut.toLowerCase().includes('invert'),
          allLanes: [],
        },
      ],
      panelLinks: scene.panels.map((p) => ({
        mainPanelId: p.panelId,
        mainPanelLabel: p.label,
        targetName: panelTitles[p.panelId] ?? d.name,
        sourceAssetId: d.fixtureId ?? d.name,
        sourceCropPx: p.sourceCropPx ?? { x: 0, y: 0, width: d.width, height: d.height },
        includedLanes: [],
        spliced: false,
      })),
    })
    const stem = d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(
      `${stem}-${journal}-source-data.json`,
      new Blob([JSON.stringify(pack, null, 2)], { type: 'application/json' }),
    )
    v.u.notify(`Exported ${JOURNAL_LABELS[journal]} Uncropped Source Data package`)
  }

  async function sendToFigSmith() {
    setHandoffBusy(true)
    try {
      const res = await handoffCalibratedImageToFigSmith(v)
      v.u.notify(`Sent ${res.fileName} to FigSmith`)
    } catch (e) {
      v.u.notify(e instanceof Error ? e.message : 'FigSmith handoff failed.')
    } finally {
      setHandoffBusy(false)
    }
  }

  return (
    <div className="stack" data-testid="figure-strip-composer" aria-label="Channel-Strip and Zoom-Inset Figure Composer">
      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
        <div className="segment" role="group" aria-label="Journal preflight preset">
          {(['nature', 'cell', 'science', 'plos'] as SupportedJournalKey[]).map((j) => (
            <button
              key={j}
              type="button"
              className={journal === j ? 'active' : ''}
              onClick={() => switchJournal(j)}
            >
              {JOURNAL_LABELS[j]}
            </button>
          ))}
        </div>
        <select
          aria-label="Column width"
          value={columnSpan}
          onChange={(e) => setColumnSpan(e.target.value as 'single' | 'double')}
        >
          <option value="single">Single ({JOURNAL_PRESETS[journal].columnWidthsMm.single} mm)</option>
          <option value="double">Double ({JOURNAL_PRESETS[journal].columnWidthsMm.double} mm)</option>
        </select>
        <div className="segment" role="group" aria-label="Panel label case">
          <button
            type="button"
            className={labelCase === 'lowercase_bold' ? 'active' : ''}
            onClick={() => setLabelCase('lowercase_bold')}
          >
            a, b, c
          </button>
          <button
            type="button"
            className={labelCase === 'uppercase_bold' ? 'active' : ''}
            onClick={() => setLabelCase('uppercase_bold')}
          >
            A, B, C
          </button>
        </div>
      </div>

      <label className="row">
        <Layers3 size={13} />
        Template
        <select
          aria-label="Figure layout template"
          className="grow"
          value={template}
          onChange={(e) => setTemplate(e.target.value as FigureTemplateId)}
        >
          {(Object.keys(TEMPLATE_LABELS) as FigureTemplateId[]).map((tpl) => (
            <option key={tpl} value={tpl}>
              {TEMPLATE_LABELS[tpl]}
            </option>
          ))}
        </select>
      </label>

      {/* Interactive Zoom-Inset ROI Selector */}
      <div className="card stack" style={{ gap: 6 }}>
        <div className="row">
          <strong>Zoom Inset ROI</strong>
          <span className="tag">{zoomFactor.toFixed(1)}× magnification</span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
            {roiX}, {roiY} · {roiSize}×{roiSize} px
          </span>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <label className="grow">
            <small>X ({roiX} px)</small>
            <input
              aria-label="Inset ROI X"
              type="range"
              min={0}
              max={Math.max(0, d.width - roiSize)}
              value={roiX}
              onChange={(e) => setRoiX(+e.target.value)}
            />
          </label>
          <label className="grow">
            <small>Y ({roiY} px)</small>
            <input
              aria-label="Inset ROI Y"
              type="range"
              min={0}
              max={Math.max(0, d.height - roiSize)}
              value={roiY}
              onChange={(e) => setRoiY(+e.target.value)}
            />
          </label>
          <label className="grow">
            <small>Size ({roiSize} px)</small>
            <input
              aria-label="Inset ROI size"
              type="range"
              min={16}
              max={minDim}
              value={roiSize}
              onChange={(e) => {
                const next = +e.target.value
                setRoiSize(next)
                setRoiX((cur) => clamp(cur, 0, Math.max(0, d.width - next)))
                setRoiY((cur) => clamp(cur, 0, Math.max(0, d.height - next)))
              }}
            />
          </label>
          <label style={{ width: 72 }}>
            <small>Font (pt)</small>
            <input
              aria-label="Annotation font pt"
              type="number"
              min={5}
              max={14}
              value={fontPt}
              onChange={(e) => setFontPt(clamp(+e.target.value || 8, 5, 14))}
            />
          </label>
        </div>
      </div>

      {/* Live WYSIWYG Vector SVG Preview */}
      <div
        className="paper"
        data-testid="figure-strip-svg-preview"
        style={{ padding: 8, background: '#ffffff', borderRadius: 6, overflow: 'hidden' }}
        dangerouslySetInnerHTML={{ __html: svgMarkup }}
      />

      {/* Live Journal Technical Preflight */}
      <div className="card stack" data-testid="figure-strip-preflight" style={{ gap: 4 }}>
        <div className="row">
          <strong>{preflight.journalLabel} Technical Preflight</strong>
          <span className={'tag ' + (preflight.passed ? 'green' : 'amber')}>
            {preflight.passed ? <CheckCircle2 size={12} /> : <ShieldAlert size={12} />}
            {preflight.passed ? 'All checks passed' : 'Review flagged items'}
          </span>
        </div>
        {preflight.checks.map((chk) => (
          <div key={chk.id} className="row" style={{ fontSize: 11 }}>
            <span className={'tag ' + (chk.passed ? 'green' : 'amber')}>{chk.passed ? 'PASS' : 'WARN'}</span>
            <strong>{chk.label}</strong>
            <small className="grow" style={{ textAlign: 'right' }}>
              {chk.detail}
            </small>
          </div>
        ))}
      </div>

      {/* 1-Click Exports */}
      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
        <button type="button" className="primary" onClick={exportEditableSvg}>
          <Download size={13} /> Export Editable SVG
        </button>
        <button type="button" className="secondary" onClick={exportSceneJson}>
          <FileJson size={13} /> FigureSceneIR JSON
        </button>
        <button type="button" className="secondary" onClick={exportUncroppedSourceData}>
          <ImageIcon size={13} /> Uncropped Source Data
        </button>
        <button type="button" className="secondary" disabled={handoffBusy} onClick={() => void sendToFigSmith()}>
          <Upload size={13} /> Handoff to FigSmith
        </button>
      </div>
    </div>
  )
}
