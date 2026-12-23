import zlib from 'node:zlib';
import type { CvdSimulationMode } from '@pixelogy/data';

export type PreviewLutName =
  | 'grayscale'
  | 'grays_inverted'
  | 'viridis'
  | 'magma'
  | 'cyan'
  | 'magenta'
  | 'yellow';

export interface RenderPreviewOptions {
  width: number;
  height: number;
  pixels: Uint16Array | Uint8Array | Int16Array | Float32Array;
  detectorCeiling: number;
  maxDim?: 512 | 768 | 1024;
  min?: number;
  max?: number;
  lut?: PreviewLutName;
  hiloEnabled?: boolean;
  cvdMode?: CvdSimulationMode;
  pixelSizeUm?: number | null;
  umPerPx?: number | null;
}

export type RenderedScaleBarMeta =
  | {
      status: 'measured';
      lengthUm: number;
      lengthPx: number;
      label: string;
      umPerExportedPx: number;
    }
  | {
      status: 'refused';
      reason: 'uncalibrated_image';
    };

export interface RenderedPreviewResult {
  pngBytes: Buffer;
  base64: string;
  outWidth: number;
  outHeight: number;
  scaleFactor: number;
  umPerPx: number | null;
  umPerExportedPx: number | null;
  contentRect: { x: number; y: number; width: number; height: number };
  scaleBar: RenderedScaleBarMeta;
  estimatedVisionTokens: {
    openaiHighDetail: number;
    anthropicApprox: number;
    geminiApprox: number;
  };
  calibrationFooterHeightPx: number;
  clippedHighFraction: number;
  clippedLowFraction: number;
}

const NICE_SCALE_BAR_UM = [
  0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000,
] as const;

// Minimal 3x5 pixel bitmap font for crisp deterministic footer labels without external font deps
const BITMAP_FONT_3X5: Record<string, string[]> = {
  '0': ['111', '101', '101', '101', '111'],
  '1': ['010', '110', '010', '010', '111'],
  '2': ['111', '001', '111', '100', '111'],
  '3': ['111', '001', '111', '001', '111'],
  '4': ['101', '101', '111', '001', '001'],
  '5': ['111', '100', '111', '001', '111'],
  '6': ['111', '100', '111', '101', '111'],
  '7': ['111', '001', '001', '010', '010'],
  '8': ['111', '101', '111', '101', '111'],
  '9': ['111', '101', '111', '001', '111'],
  '.': ['000', '000', '000', '000', '010'],
  ' ': ['000', '000', '000', '000', '000'],
  u: ['000', '101', '101', '101', '111'],
  m: ['000', '101', '111', '101', '101'],
  U: ['101', '101', '101', '101', '111'],
  N: ['101', '111', '111', '111', '101'],
  C: ['111', '100', '100', '100', '111'],
  A: ['010', '101', '111', '101', '101'],
  L: ['100', '100', '100', '100', '111'],
  I: ['111', '010', '010', '010', '111'],
  B: ['110', '101', '110', '101', '110'],
  R: ['110', '101', '110', '101', '101'],
  T: ['111', '010', '010', '010', '010'],
  E: ['111', '100', '110', '100', '111'],
  D: ['110', '101', '101', '101', '110'],
};

function drawBitmapText(
  rgb: Uint8Array,
  outW: number,
  outH: number,
  x0: number,
  y0: number,
  text: string,
  color: [number, number, number] = [240, 245, 255],
): void {
  let cursorX = x0;
  for (const ch of text) {
    const glyph = BITMAP_FONT_3X5[ch] ?? BITMAP_FONT_3X5[' ']!;
    for (let gy = 0; gy < glyph.length; gy += 1) {
      const row = glyph[gy]!;
      for (let gx = 0; gx < row.length; gx += 1) {
        if (row[gx] === '1') {
          const px = cursorX + gx;
          const py = y0 + gy;
          if (px >= 0 && px < outW && py >= 0 && py < outH) {
            const idx = (py * outW + px) * 3;
            rgb[idx] = color[0];
            rgb[idx + 1] = color[1];
            rgb[idx + 2] = color[2];
          }
        }
      }
    }
    cursorX += 4;
  }
}

export function choosePhysicalScaleBar(
  imgWidthPx: number,
  umPerExportedPx: number,
): { lengthUm: number; lengthPx: number; label: string } {
  const targetUm = imgWidthPx * 0.2 * umPerExportedPx;
  const maxBarPx = Math.max(12, Math.floor(imgWidthPx * 0.42));
  let chosenUm: number = NICE_SCALE_BAR_UM[0];
  let bestDiff = Number.POSITIVE_INFINITY;

  for (const candidate of NICE_SCALE_BAR_UM) {
    const px = Math.round(candidate / umPerExportedPx);
    if (px < 8 || px > maxBarPx) continue;
    const diff = Math.abs(Math.log(candidate / Math.max(1e-9, targetUm)));
    if (diff < bestDiff) {
      bestDiff = diff;
      chosenUm = candidate;
    }
  }
  const lengthPx = Math.max(8, Math.min(maxBarPx, Math.round(chosenUm / umPerExportedPx)));
  const label = chosenUm >= 1000 ? `${chosenUm / 1000} mm` : `${chosenUm} um`;
  return { lengthUm: chosenUm, lengthPx, label };
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    c = CRC_TABLE[(c ^ bytes[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Buffer {
  const typeBytes = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBytes, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, typeBytes, data, crcBuf]);
}

export function encodeRgbPng(width: number, height: number, rgb: Uint8Array): Buffer {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  ihdr[10] = 0; // deflate
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // non-interlaced

  const stride = width * 3;
  const raw = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * (stride + 1);
    raw[rowStart] = 0; // filter type None
    raw.set(rgb.subarray(y * stride, (y + 1) * stride), rowStart + 1);
  }
  const compressed = zlib.deflateSync(raw, { level: 6 });

  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function applyLut(t: number, lut: PreviewLutName): [number, number, number] {
  const u = Math.max(0, Math.min(1, t));
  switch (lut) {
    case 'grays_inverted': {
      const v = Math.round((1 - u) * 255);
      return [v, v, v];
    }
    case 'cyan':
      return [0, Math.round(u * 255), Math.round(u * 255)];
    case 'magenta':
      return [Math.round(u * 255), 0, Math.round(u * 255)];
    case 'yellow':
      return [Math.round(u * 255), Math.round(u * 255), 0];
    case 'viridis': {
      const r = Math.round(255 * Math.max(0, Math.min(1, 0.267 + u * (0.004 + u * 0.722))));
      const g = Math.round(255 * Math.max(0, Math.min(1, 0.005 + u * (0.873 - u * 0.028))));
      const b = Math.round(255 * Math.max(0, Math.min(1, 0.329 + u * (0.88 - u * 1.07))));
      return [r, g, b];
    }
    case 'magma': {
      const r = Math.round(255 * Math.max(0, Math.min(1, Math.pow(u, 0.65))));
      const g = Math.round(255 * Math.max(0, Math.min(1, Math.pow(u, 1.7))));
      const b = Math.round(255 * Math.max(0, Math.min(1, Math.sin(u * Math.PI) * 0.75 + u * 0.35)));
      return [r, g, b];
    }
    case 'grayscale':
    default: {
      const v = Math.round(u * 255);
      return [v, v, v];
    }
  }
}

function applyCvdSimulation(
  r: number,
  g: number,
  b: number,
  mode: CvdSimulationMode,
): [number, number, number] {
  if (mode === 'normal') {
    return [r, g, b];
  }
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  let nr = rf;
  let ng = gf;
  let nb = bf;
  if (mode === 'deuteranopia') {
    // Vienot 1999 deuteranopia matrix approximation
    nr = 0.625 * rf + 0.375 * gf;
    ng = 0.7 * rf + 0.3 * gf;
    nb = 0.3 * gf + 0.7 * bf;
  } else if (mode === 'protanopia') {
    nr = 0.56667 * rf + 0.43333 * gf;
    ng = 0.55833 * rf + 0.44167 * gf;
    nb = 0.24167 * gf + 0.75833 * bf;
  } else if (mode === 'tritanopia') {
    nr = 0.95 * rf + 0.05 * gf;
    ng = 0.43333 * gf + 0.56667 * bf;
    nb = 0.475 * gf + 0.525 * bf;
  } else if (mode === 'grayscale_luminance') {
    const lum = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
    nr = lum;
    ng = lum;
    nb = lum;
  }
  return [
    Math.round(Math.max(0, Math.min(1, nr)) * 255),
    Math.round(Math.max(0, Math.min(1, ng)) * 255),
    Math.round(Math.max(0, Math.min(1, nb)) * 255),
  ];
}

export function renderAnnotatedPreviewPng(options: RenderPreviewOptions): RenderedPreviewResult {
  const maxDim = options.maxDim ?? 512;
  const lut = options.lut ?? 'grayscale';
  const hilo = options.hiloEnabled ?? true;
  const cvdMode = options.cvdMode ?? 'normal';
  const footerHeight = 28;

  const srcW = Math.max(1, options.width);
  const srcH = Math.max(1, options.height);
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const imgW = Math.max(16, Math.round(srcW * scale));
  const imgH = Math.max(16, Math.round(srcH * scale));
  const outW = imgW;
  const outH = imgH + footerHeight;

  let minVal = options.min;
  let maxVal = options.max;
  let clippedHigh = 0;
  let clippedLow = 0;
  const totalPixels = srcW * srcH;

  if (minVal === undefined || maxVal === undefined) {
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < options.pixels.length; i += 1) {
      const v = options.pixels[i]!;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    minVal = minVal ?? (Number.isFinite(lo) ? lo : 0);
    maxVal = maxVal ?? (Number.isFinite(hi) && hi > minVal ? hi : minVal + 1);
  }
  for (let i = 0; i < options.pixels.length; i += 1) {
    const v = options.pixels[i]!;
    if (v >= options.detectorCeiling) clippedHigh += 1;
    if (v <= 0) clippedLow += 1;
  }

  const range = Math.max(1e-9, maxVal - minVal);
  const rgb = new Uint8Array(outW * outH * 3);

  for (let y = 0; y < imgH; y += 1) {
    const sy = Math.min(srcH - 1, Math.floor((y / imgH) * srcH));
    for (let x = 0; x < imgW; x += 1) {
      const sx = Math.min(srcW - 1, Math.floor((x / imgW) * srcW));
      const raw = options.pixels[sy * srcW + sx] ?? 0;

      let r: number;
      let g: number;
      let b: number;
      if (hilo && raw >= options.detectorCeiling) {
        // Unmistakable high-contrast magenta saturation clip overlay
        r = 255;
        g = 0;
        b = 200;
      } else if (hilo && raw <= 0) {
        // High-contrast cyan floor clip overlay
        r = 0;
        g = 210;
        b = 255;
      } else {
        const norm = (raw - minVal) / range;
        [r, g, b] = applyLut(norm, lut);
      }
      [r, g, b] = applyCvdSimulation(r, g, b, cvdMode);

      // Subtle coordinate tick marks along top/left edges every 64px
      if ((y < 4 && x % 64 === 0) || (x < 4 && y % 64 === 0)) {
        r = 230;
        g = 240;
        b = 255;
      }

      const idx = (y * outW + x) * 3;
      rgb[idx] = r;
      rgb[idx + 1] = g;
      rgb[idx + 2] = b;
    }
  }

  // Draw clean dark calibration footer (LUT ramp on left + calibrated scalebar on right)
  for (let y = imgH; y < outH; y += 1) {
    for (let x = 0; x < outW; x += 1) {
      const idx = (y * outW + x) * 3;
      rgb[idx] = 18;
      rgb[idx + 1] = 24;
      rgb[idx + 2] = 36;
    }
  }

  const rampStartX = 8;
  const rampWidth = Math.max(32, Math.floor(outW * 0.45));
  for (let y = imgH + 8; y < imgH + 20; y += 1) {
    for (let x = rampStartX; x < Math.min(outW - 8, rampStartX + rampWidth); x += 1) {
      const t = (x - rampStartX) / Math.max(1, rampWidth - 1);
      const [r, g, b] = applyCvdSimulation(...applyLut(t, lut), cvdMode);
      const idx = (y * outW + x) * 3;
      rgb[idx] = r;
      rgb[idx + 1] = g;
      rgb[idx + 2] = b;
    }
  }

  const rawUm = options.umPerPx ?? options.pixelSizeUm;
  const validUmPerPx =
    typeof rawUm === 'number' && Number.isFinite(rawUm) && rawUm > 0 ? rawUm : null;
  const effectiveScale = imgW / srcW;
  const umPerExportedPx =
    validUmPerPx !== null && effectiveScale > 0
      ? Number((validUmPerPx / effectiveScale).toFixed(6))
      : null;

  let scaleBar: RenderedScaleBarMeta;
  if (umPerExportedPx !== null) {
    const bar = choosePhysicalScaleBar(imgW, umPerExportedPx);
    const barRight = outW - 8;
    const barLeft = Math.max(rampStartX + rampWidth + 6, barRight - bar.lengthPx);
    const actualBarPx = Math.max(1, barRight - barLeft);
    for (let y = imgH + 17; y < imgH + 22; y += 1) {
      for (let x = barLeft; x < barRight; x += 1) {
        const idx = (y * outW + x) * 3;
        rgb[idx] = 255;
        rgb[idx + 1] = 255;
        rgb[idx + 2] = 255;
      }
    }
    const labelWidthPx = bar.label.length * 4;
    const textX = Math.max(rampStartX + rampWidth + 4, barRight - labelWidthPx);
    drawBitmapText(rgb, outW, outH, textX, imgH + 8, bar.label);
    scaleBar = {
      status: 'measured',
      lengthUm: bar.lengthUm,
      lengthPx: actualBarPx,
      label: bar.label,
      umPerExportedPx,
    };
  } else {
    // Uncalibrated image: NEVER draw a fake physical scale bar (P0-PX-6)
    const label = 'UNCALIBRATED';
    const textX = Math.max(rampStartX + rampWidth + 4, outW - label.length * 4 - 6);
    drawBitmapText(rgb, outW, outH, textX, imgH + 11, label, [230, 159, 0]);
    scaleBar = {
      status: 'refused',
      reason: 'uncalibrated_image',
    };
  }

  const pngBytes = encodeRgbPng(outW, outH, rgb);
  const tilesX = Math.ceil(outW / 512);
  const tilesY = Math.ceil(outH / 512);

  return {
    pngBytes,
    base64: pngBytes.toString('base64'),
    outWidth: outW,
    outHeight: outH,
    scaleFactor: effectiveScale,
    umPerPx: validUmPerPx,
    umPerExportedPx,
    contentRect: { x: 0, y: 0, width: imgW, height: imgH },
    scaleBar,
    estimatedVisionTokens: {
      openaiHighDetail: 85 + 170 * tilesX * tilesY,
      anthropicApprox: Math.ceil((outW * outH) / 750),
      geminiApprox: 258 * Math.ceil(outW / 768) * Math.ceil(outH / 768),
    },
    calibrationFooterHeightPx: footerHeight,
    clippedHighFraction: totalPixels > 0 ? clippedHigh / totalPixels : 0,
    clippedLowFraction: totalPixels > 0 ? clippedLow / totalPixels : 0,
  };
}
