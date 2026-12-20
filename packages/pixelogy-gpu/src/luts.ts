import { viridis, inferno, magma } from './colormaps.js';
import type { RGB, CvdMode, LutPresetName } from './types.js';

export const clamp = (x: number) => Math.min(1, Math.max(0, x));
export const srgbToLinear = (x: number) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
export const linearToSrgb = (x: number) => (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055);

export const LUT_NAMES: readonly LutPresetName[] = [
  'grays',
  'grays-inverted',
  'cyan',
  'magenta',
  'yellow',
  'viridis',
  'magma',
  'inferno',
  'fire',
  'hi-lo',
  'red',
  'green',
  'blue',
];

// Public-domain ImageJ Fire control points. Interpolate at i/8 and truncate.
// https://github.com/imagej/ImageJ/blob/master/ij/plugin/LutLoader.java
const fire = [
  [
    0, 0, 1, 25, 49, 73, 98, 122, 146, 162, 173, 184, 195, 207, 217, 229, 240, 252, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255,
  ],
  [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 35, 57, 79, 101, 117, 133, 147, 161, 175, 190, 205, 219, 234,
    248, 255, 255, 255, 255,
  ],
  [
    0, 61, 96, 130, 165, 192, 220, 227, 210, 181, 151, 122, 93, 64, 35, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    35, 98, 160, 223, 255,
  ],
];
function entry(name: LutPresetName, i: number): RGB {
  const t = i / 255;
  switch (name) {
    case 'viridis':
    case 'magma':
    case 'inferno': {
      const map = { viridis, magma, inferno }[name];
      return [map[3 * i]!, map[3 * i + 1]!, map[3 * i + 2]!];
    }
    case 'cyan':
      return [0, t, t];
    case 'magenta':
      return [t, 0, t];
    case 'yellow':
      return [t, t, 0];
    case 'red':
      return [t, 0, 0];
    case 'green':
      return [0, t, 0];
    case 'blue':
      return [0, 0, t];
    case 'grays':
      return [t, t, t];
    case 'grays-inverted':
      return [1 - t, 1 - t, 1 - t];
    case 'hi-lo':
      return i === 0 ? [0, 0, 1] : i === 255 ? [1, 0, 1] : [t, t, t];
    case 'fire': {
      const k = i >> 3,
        f = (i % 8) / 8;
      const sample = (c: number[]) => Math.floor((1 - f) * c[k]! + f * c[Math.min(31, k + 1)]!) / 255;
      return [sample(fire[0]!), sample(fire[1]!), sample(fire[2]!)];
    }
  }
}
const tables = Object.fromEntries(
  LUT_NAMES.map((name) => [name, Array.from({ length: 256 }, (_, i) => Object.freeze(entry(name, i)))]),
) as Record<LutPresetName, RGB[]>;

/** Normalized display intensity in, normalized sRGB out. */
export function evaluateLutRgb(name: LutPresetName, t: number): RGB {
  if (!Number.isFinite(t)) throw new RangeError('Nonfinite LUT coordinate');
  return tables[name][Math.round(clamp(t) * 255)]!;
}

// Both software and shaders index this exact table *after* windowing. The special
// HiLo preset uses gray here, so contrast clipping alone cannot paint a warning.
export const linearLuts = new Float32Array(256 * LUT_NAMES.length * 4);
LUT_NAMES.forEach((name, row) => {
  tables[name === 'hi-lo' ? 'grays' : name].forEach(([r, g, b], i) =>
    linearLuts.set([srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), 1], (row * 256 + i) * 4),
  );
});

// Viénot (1999) red/green and Brettel (1997) two-plane blue/yellow.
// Smith-Pokorny, D65 adaptation. Public-domain coefficients from
// https://github.com/DaltonLens/libDaltonLens/blob/master/libDaltonLens.c
export const cvdModes: readonly CvdMode[] = ['none', 'deuteranopia', 'protanopia', 'tritanopia'];
export const cvdRows = [
  [0.29275, 0.70725, 0],
  [0.29275, 0.70725, 0],
  [-0.02234, 0.02234, 1],
  [0.11238, 0.88762, 0],
  [0.11238, 0.88762, 0],
  [0.00401, -0.00401, 1],
  [1.01277, 0.13548, -0.14826],
  [-0.01243, 0.86812, 0.14431],
  [0.07589, 0.805, 0.11911],
  [0.93678, 0.18979, -0.12657],
  [0.06154, 0.81526, 0.1232],
  [-0.37562, 1.12767, 0.24796],
  [0.03901, -0.02788, -0.01113],
] as const;

export function simulateCvdLinearRgb(rgb: RGB, mode: CvdMode): RGB {
  if (mode === 'none') return rgb;
  const dot = (row: RGB) => row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2];
  const i = mode === 'deuteranopia' ? 0 : mode === 'protanopia' ? 3 : dot(cvdRows[12]) >= 0 ? 6 : 9;
  return [clamp(dot(cvdRows[i]!)), clamp(dot(cvdRows[i + 1]!)), clamp(dot(cvdRows[i + 2]!))];
}

export function simulateCvdSrgb([r, g, b]: RGB, mode: CvdMode): RGB {
  const c = simulateCvdLinearRgb([srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)], mode);
  return [linearToSrgb(c[0]), linearToSrgb(c[1]), linearToSrgb(c[2])];
}
