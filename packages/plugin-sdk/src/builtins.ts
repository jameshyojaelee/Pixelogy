import {
  RAW_PLANE_DTYPES,
  definePixelogyPlugin,
  type PixelogyPluginDefinition,
  type PluginOverlay,
  type RawPlaneView,
} from './schema.js';

function round6(value: number): number {
  return Number.isFinite(value) ? Math.round(value * 1e6) / 1e6 : 0;
}

function samplePixel(plane: RawPlaneView, x: number, y: number): number {
  const cx = Math.max(0, Math.min(plane.width - 1, x));
  const cy = Math.max(0, Math.min(plane.height - 1, y));
  const val = plane.data[cy * plane.width + cx];
  return val === undefined ? 0 : val;
}

function sampleBilinear(plane: RawPlaneView, x: number, y: number): number {
  const clampedX = Math.max(0, Math.min(plane.width - 1, x));
  const clampedY = Math.max(0, Math.min(plane.height - 1, y));
  const x0 = Math.floor(clampedX);
  const y0 = Math.floor(clampedY);
  const x1 = Math.min(plane.width - 1, x0 + 1);
  const y1 = Math.min(plane.height - 1, y0 + 1);
  const fx = clampedX - x0;
  const fy = clampedY - y0;

  const v00 = samplePixel(plane, x0, y0);
  const v10 = samplePixel(plane, x1, y0);
  const v01 = samplePixel(plane, x0, y1);
  const v11 = samplePixel(plane, x1, y1);

  const top = v00 * (1 - fx) + v10 * fx;
  const bottom = v01 * (1 - fx) + v11 * fx;
  return top * (1 - fy) + bottom * fy;
}

function computeIntensityWeightedCentroid(plane: RawPlaneView): { cx: number; cy: number } {
  const { width, height, data } = plane;
  let minVal = Number.POSITIVE_INFINITY;
  let maxVal = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] ?? 0;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || maxVal - minVal <= 1e-12) {
    return { cx: (width - 1) / 2, cy: (height - 1) / 2 };
  }

  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const w = (data[rowOffset + x] ?? minVal) - minVal;
      if (w > 0) {
        sumW += w;
        sumX += x * w;
        sumY += y * w;
      }
    }
  }

  if (sumW <= 1e-12) {
    return { cx: (width - 1) / 2, cy: (height - 1) / 2 };
  }

  return { cx: sumX / sumW, cy: sumY / sumW };
}

/**
 * Built-in Reference Plugin 1: Concentric Annular Radial Intensity Profile
 * Computes mean, SD, min, max, and pixel counts across concentric rings around a
 * user-specified or intensity-weighted centroid, outputting a quantitative profile
 * table and non-destructive concentric ring overlays.
 */
export const radialIntensityProfilePlugin = definePixelogyPlugin({
  manifest: {
    id: 'radial-intensity-profile',
    name: 'Radial Intensity Profile',
    version: '0.1.0',
    author: 'Pixelogy Core Team',
    spdxLicense: 'MIT',
    description:
      'Computes concentric annular radial intensity mean, standard deviation, min/max, and half-max radius around a target or intensity-weighted centroid.',
    permissions: ['read_raw_plane', 'read_metadata'],
    inputContract: {
      dtypes: [...RAW_PLANE_DTYPES],
      minWidth: 4,
      minHeight: 4,
      requiresCalibration: false,
    },
    parametersSchema: {
      centerX: {
        type: 'number',
        label: 'Center X',
        unit: 'px',
        description: 'Optional centroid X coordinate in pixels (auto-detected if omitted).',
        min: 0,
      },
      centerY: {
        type: 'number',
        label: 'Center Y',
        unit: 'px',
        description: 'Optional centroid Y coordinate in pixels (auto-detected if omitted).',
        min: 0,
      },
      maxRadiusPx: {
        type: 'number',
        label: 'Max Radius',
        unit: 'px',
        description: 'Outer radius of the concentric analysis disk in pixels.',
        min: 1,
      },
      numRings: {
        type: 'integer',
        label: 'Number of Rings',
        description: 'Number of equal-width concentric annuli.',
        default: 8,
        min: 2,
        max: 128,
      },
    },
  },
  execute(plane, params) {
    const warnings: string[] = [];
    const autoCentroid = computeIntensityWeightedCentroid(plane);

    const cx =
      typeof params.centerX === 'number'
        ? Math.max(0, Math.min(plane.width - 1, params.centerX))
        : autoCentroid.cx;
    const cy =
      typeof params.centerY === 'number'
        ? Math.max(0, Math.min(plane.height - 1, params.centerY))
        : autoCentroid.cy;

    const defaultMaxRadius = Math.max(
      1,
      Math.min(cx, cy, plane.width - 1 - cx, plane.height - 1 - cy),
    );
    const maxRadiusPx =
      typeof params.maxRadiusPx === 'number'
        ? params.maxRadiusPx
        : defaultMaxRadius >= 2
          ? defaultMaxRadius
          : Math.max(1, Math.min(plane.width, plane.height) / 2);

    const numRings = typeof params.numRings === 'number' ? params.numRings : 8;
    const ringWidthPx = maxRadiusPx / numRings;
    const pixelSizeUm = plane.pixelSizeUm ?? null;

    if (pixelSizeUm === null) {
      warnings.push('Plane has no pixelSizeUm calibration; micrometer columns are reported as null.');
    }

    // Welford online accumulators per ring for numerical stability
    const counts = new Int32Array(numRings);
    const means = new Float64Array(numRings);
    const m2s = new Float64Array(numRings);
    const mins = new Float64Array(numRings).fill(Number.POSITIVE_INFINITY);
    const maxs = new Float64Array(numRings).fill(Number.NEGATIVE_INFINITY);

    const { width, height, data } = plane;
    for (let y = 0; y < height; y++) {
      const dy = y - cy;
      const rowOffset = y * width;
      for (let x = 0; x < width; x++) {
        const dx = x - cx;
        const r = Math.hypot(dx, dy);
        if (r > maxRadiusPx) continue;
        let ringIdx = Math.floor(r / ringWidthPx);
        if (ringIdx >= numRings) ringIdx = numRings - 1;
        const val = data[rowOffset + x] ?? 0;

        const nextCount = (counts[ringIdx] ?? 0) + 1;
        counts[ringIdx] = nextCount;
        const prevMean = means[ringIdx] ?? 0;
        const delta = val - prevMean;
        const nextMean = prevMean + delta / nextCount;
        means[ringIdx] = nextMean;
        m2s[ringIdx] = (m2s[ringIdx] ?? 0) + delta * (val - nextMean);
        if (val < (mins[ringIdx] ?? Number.POSITIVE_INFINITY)) mins[ringIdx] = val;
        if (val > (maxs[ringIdx] ?? Number.NEGATIVE_INFINITY)) maxs[ringIdx] = val;
      }
    }

    const rows: Array<Record<string, number | string | boolean | null>> = [];
    const overlays: PluginOverlay[] = [
      {
        kind: 'point',
        id: 'radial-centroid',
        x: round6(cx),
        y: round6(cy),
        symbol: 'cross',
        radius: 4,
        color: '#22d3ee',
        label: `Centroid (${round6(cx).toFixed(1)}, ${round6(cy).toFixed(1)})`,
        group: 'radial-profile',
      },
    ];

    let peakRingIdx = 0;
    let peakRingMean = Number.NEGATIVE_INFINITY;
    let nonEmptyRings = 0;

    for (let i = 0; i < numRings; i++) {
      const innerPx = i * ringWidthPx;
      const outerPx = (i + 1) * ringWidthPx;
      const midPx = 0.5 * (innerPx + outerPx);
      const count = counts[i] ?? 0;
      const mean = count > 0 ? (means[i] ?? 0) : 0;
      const variance = count > 1 ? (m2s[i] ?? 0) / (count - 1) : 0;
      const sd = Math.sqrt(Math.max(0, variance));
      const minVal = count > 0 ? (mins[i] ?? 0) : 0;
      const maxVal = count > 0 ? (maxs[i] ?? 0) : 0;

      if (count > 0) {
        nonEmptyRings++;
        if (mean > peakRingMean) {
          peakRingMean = mean;
          peakRingIdx = i;
        }
      }

      rows.push({
        ringIndex: i,
        innerRadiusPx: round6(innerPx),
        outerRadiusPx: round6(outerPx),
        midRadiusPx: round6(midPx),
        midRadiusUm: pixelSizeUm !== null ? round6(midPx * pixelSizeUm) : null,
        pixelCount: count,
        meanIntensity: round6(mean),
        sdIntensity: round6(sd),
        minIntensity: round6(minVal),
        maxIntensity: round6(maxVal),
      });

      overlays.push({
        kind: 'circle',
        id: `radial-ring-${i}`,
        cx: round6(cx),
        cy: round6(cy),
        r: round6(outerPx),
        color: '#38bdf8',
        strokeWidth: 1,
        dashed: i % 2 === 1,
        label: `R${i + 1}: ${round6(outerPx).toFixed(1)} px`,
        group: 'radial-profile',
      });
    }

    // Highlight only the finalized global peak ring overlay
    if (nonEmptyRings > 0) {
      const peakOverlay = overlays[peakRingIdx + 1];
      if (peakOverlay && peakOverlay.kind === 'circle') {
        peakOverlay.color = '#f59e0b';
      }
    }

    if (nonEmptyRings < numRings) {
      warnings.push(
        `${numRings - nonEmptyRings} of ${numRings} concentric rings contained 0 pixels; consider reducing numRings or increasing maxRadiusPx.`,
      );
    }

    const innermostMean = counts[0] ? (means[0] ?? 0) : 0;
    const outermostMean = counts[numRings - 1] ? (means[numRings - 1] ?? 0) : 0;
    const peakMidPx = (peakRingIdx + 0.5) * ringWidthPx;
    const effectivePeakMean = Number.isFinite(peakRingMean) ? peakRingMean : 0;
    const radialDecayRatio =
      Math.abs(effectivePeakMean) > 1e-12 ? outermostMean / effectivePeakMean : 0;

    // Linear-interpolated half-max radius descending outward from peakRingIdx
    const halfLevel = outermostMean + 0.5 * (effectivePeakMean - outermostMean);
    let halfMaxRadiusPx: number | null = null;
    for (let i = peakRingIdx; i < numRings - 1; i++) {
      const m0 = means[i] ?? 0;
      const m1 = means[i + 1] ?? 0;
      if ((m0 >= halfLevel && m1 <= halfLevel) && Math.abs(m0 - m1) > 1e-12) {
        const frac = (m0 - halfLevel) / (m0 - m1);
        const r0 = (i + 0.5) * ringWidthPx;
        const r1 = (i + 1.5) * ringWidthPx;
        halfMaxRadiusPx = r0 + frac * (r1 - r0);
        break;
      }
    }

    return {
      metrics: {
        centerX: round6(cx),
        centerY: round6(cy),
        maxRadiusPx: round6(maxRadiusPx),
        numRings,
        innermostMean: round6(innermostMean),
        outermostMean: round6(outermostMean),
        peakRingIndex: peakRingIdx,
        peakRingRadiusPx: round6(peakMidPx),
        peakRingRadiusUm: pixelSizeUm !== null ? round6(peakMidPx * pixelSizeUm) : null,
        peakRingMean: round6(effectivePeakMean),
        radialDecayRatio: round6(radialDecayRatio),
        halfMaxRadiusPx: halfMaxRadiusPx !== null ? round6(halfMaxRadiusPx) : null,
        halfMaxRadiusUm:
          halfMaxRadiusPx !== null && pixelSizeUm !== null
            ? round6(halfMaxRadiusPx * pixelSizeUm)
            : null,
      },
      tables: [
        {
          id: 'radial_profile',
          title: 'Concentric Radial Intensity Profile',
          columns: [
            { key: 'ringIndex', label: 'Ring', dtype: 'number' },
            { key: 'innerRadiusPx', label: 'Inner Radius', unit: 'px', dtype: 'number' },
            { key: 'outerRadiusPx', label: 'Outer Radius', unit: 'px', dtype: 'number' },
            { key: 'midRadiusPx', label: 'Mid Radius', unit: 'px', dtype: 'number' },
            { key: 'midRadiusUm', label: 'Mid Radius', unit: 'um', dtype: 'number' },
            { key: 'pixelCount', label: 'Pixels', dtype: 'number' },
            { key: 'meanIntensity', label: 'Mean Intensity', unit: 'ADU', dtype: 'number' },
            { key: 'sdIntensity', label: 'SD Intensity', unit: 'ADU', dtype: 'number' },
            { key: 'minIntensity', label: 'Min Intensity', unit: 'ADU', dtype: 'number' },
            { key: 'maxIntensity', label: 'Max Intensity', unit: 'ADU', dtype: 'number' },
          ],
          rows,
        },
      ],
      overlays,
      warnings,
    };
  },
});

/**
 * Built-in Reference Plugin 2: Calibrated Line Gradient, Edge Contrast & FWHM Profile
 * Samples a bilinearly interpolated line profile and extracts peak intensity,
 * Michelson edge contrast, exact linear-interpolated FWHM, and peak directional gradient.
 */
export const lineGradientProfilePlugin = definePixelogyPlugin({
  manifest: {
    id: 'line-gradient-profile',
    name: 'Line Gradient & FWHM Profile',
    version: '0.1.0',
    author: 'Pixelogy Core Team',
    spdxLicense: 'MIT',
    description:
      'Samples a bilinearly interpolated calibrated line profile to measure edge contrast, FWHM, and peak directional intensity gradient.',
    permissions: ['read_raw_plane', 'read_metadata'],
    inputContract: {
      dtypes: [...RAW_PLANE_DTYPES],
      minWidth: 4,
      minHeight: 4,
      requiresCalibration: false,
    },
    parametersSchema: {
      x1: {
        type: 'number',
        label: 'Start X',
        unit: 'px',
        description: 'Line start X coordinate in pixels (defaults to 0).',
        min: 0,
      },
      y1: {
        type: 'number',
        label: 'Start Y',
        unit: 'px',
        description: 'Line start Y coordinate in pixels (defaults to vertical midpoint).',
        min: 0,
      },
      x2: {
        type: 'number',
        label: 'End X',
        unit: 'px',
        description: 'Line end X coordinate in pixels (defaults to width - 1).',
        min: 0,
      },
      y2: {
        type: 'number',
        label: 'End Y',
        unit: 'px',
        description: 'Line end Y coordinate in pixels (defaults to vertical midpoint).',
        min: 0,
      },
      samples: {
        type: 'integer',
        label: 'Sample Count',
        description: 'Number of equidistant bilinear samples along the line.',
        default: 64,
        min: 8,
        max: 2048,
      },
    },
  },
  execute(plane, params) {
    const warnings: string[] = [];
    const midY = (plane.height - 1) / 2;
    const x1 =
      typeof params.x1 === 'number' ? Math.max(0, Math.min(plane.width - 1, params.x1)) : 0;
    const y1 =
      typeof params.y1 === 'number' ? Math.max(0, Math.min(plane.height - 1, params.y1)) : midY;
    const x2 =
      typeof params.x2 === 'number'
        ? Math.max(0, Math.min(plane.width - 1, params.x2))
        : plane.width - 1;
    const y2 =
      typeof params.y2 === 'number' ? Math.max(0, Math.min(plane.height - 1, params.y2)) : midY;
    const samples = typeof params.samples === 'number' ? params.samples : 64;

    const totalLengthPx = Math.hypot(x2 - x1, y2 - y1);
    if (totalLengthPx <= 1e-9) {
      warnings.push('Line profile start and end coordinates coincide (zero length).');
    }
    const pixelSizeUm = plane.pixelSizeUm ?? null;
    if (pixelSizeUm === null) {
      warnings.push('Plane has no pixelSizeUm calibration; micrometer outputs are reported as null.');
    }

    const xs = new Float64Array(samples);
    const ys = new Float64Array(samples);
    const dists = new Float64Array(samples);
    const intensities = new Float64Array(samples);
    const gradients = new Float64Array(samples);

    let peakIdx = 0;
    let peakIntensity = Number.NEGATIVE_INFINITY;
    let baselineIntensity = Number.POSITIVE_INFINITY;

    for (let i = 0; i < samples; i++) {
      const t = samples > 1 ? i / (samples - 1) : 0;
      const x = x1 + t * (x2 - x1);
      const y = y1 + t * (y2 - y1);
      const val = sampleBilinear(plane, x, y);
      xs[i] = x;
      ys[i] = y;
      dists[i] = t * totalLengthPx;
      intensities[i] = val;
      if (val > peakIntensity) {
        peakIntensity = val;
        peakIdx = i;
      }
      if (val < baselineIntensity) {
        baselineIntensity = val;
      }
    }

    const stepPx = samples > 1 ? totalLengthPx / (samples - 1) : 0;
    let maxAbsGradIdx = 0;
    let maxAbsGradient = -1;

    for (let i = 0; i < samples; i++) {
      let grad = 0;
      if (stepPx > 1e-12) {
        if (i === 0) {
          grad = ((intensities[1] ?? 0) - (intensities[0] ?? 0)) / stepPx;
        } else if (i === samples - 1) {
          grad = ((intensities[samples - 1] ?? 0) - (intensities[samples - 2] ?? 0)) / stepPx;
        } else {
          grad = ((intensities[i + 1] ?? 0) - (intensities[i - 1] ?? 0)) / (2 * stepPx);
        }
      }
      gradients[i] = grad;
      const absGrad = Math.abs(grad);
      if (absGrad > maxAbsGradient) {
        maxAbsGradient = absGrad;
        maxAbsGradIdx = i;
      }
    }

    // Michelson contrast over raw intensities
    const denom = Math.abs(peakIntensity) + Math.abs(baselineIntensity);
    const edgeContrast = denom > 1e-12 ? (peakIntensity - baselineIntensity) / denom : 0;

    // Linear-interpolated FWHM around peakIdx
    const halfMax = baselineIntensity + 0.5 * (peakIntensity - baselineIntensity);
    let leftHalfDist: number | null = null;
    let leftHalfCoord: { x: number; y: number } | null = null;
    let rightHalfDist: number | null = null;
    let rightHalfCoord: { x: number; y: number } | null = null;

    if (peakIntensity - baselineIntensity > 1e-12) {
      for (let i = peakIdx; i > 0; i--) {
        const hi = intensities[i] ?? 0;
        const lo = intensities[i - 1] ?? 0;
        if (hi >= halfMax && lo <= halfMax && Math.abs(hi - lo) > 1e-12) {
          const frac = (hi - halfMax) / (hi - lo);
          const dHi = dists[i] ?? 0;
          const dLo = dists[i - 1] ?? 0;
          leftHalfDist = dHi + frac * (dLo - dHi);
          leftHalfCoord = {
            x: (xs[i] ?? 0) + frac * ((xs[i - 1] ?? 0) - (xs[i] ?? 0)),
            y: (ys[i] ?? 0) + frac * ((ys[i - 1] ?? 0) - (ys[i] ?? 0)),
          };
          break;
        }
      }

      for (let i = peakIdx; i < samples - 1; i++) {
        const hi = intensities[i] ?? 0;
        const lo = intensities[i + 1] ?? 0;
        if (hi >= halfMax && lo <= halfMax && Math.abs(hi - lo) > 1e-12) {
          const frac = (hi - halfMax) / (hi - lo);
          const dHi = dists[i] ?? 0;
          const dLo = dists[i + 1] ?? 0;
          rightHalfDist = dHi + frac * (dLo - dHi);
          rightHalfCoord = {
            x: (xs[i] ?? 0) + frac * ((xs[i + 1] ?? 0) - (xs[i] ?? 0)),
            y: (ys[i] ?? 0) + frac * ((ys[i + 1] ?? 0) - (ys[i] ?? 0)),
          };
          break;
        }
      }
    }

    const fwhmPx =
      leftHalfDist !== null && rightHalfDist !== null ? Math.max(0, rightHalfDist - leftHalfDist) : null;

    const rows: Array<Record<string, number | string | boolean | null>> = [];
    for (let i = 0; i < samples; i++) {
      const distPx = dists[i] ?? 0;
      const gradPerPx = gradients[i] ?? 0;
      rows.push({
        sampleIndex: i,
        x: round6(xs[i] ?? 0),
        y: round6(ys[i] ?? 0),
        distancePx: round6(distPx),
        distanceUm: pixelSizeUm !== null ? round6(distPx * pixelSizeUm) : null,
        intensity: round6(intensities[i] ?? 0),
        gradientPerPx: round6(gradPerPx),
        gradientPerUm: pixelSizeUm !== null ? round6(gradPerPx / pixelSizeUm) : null,
      });
    }

    const peakX = xs[peakIdx] ?? x1;
    const peakY = ys[peakIdx] ?? y1;
    const peakDistPx = dists[peakIdx] ?? 0;
    const gradX = xs[maxAbsGradIdx] ?? x1;
    const gradY = ys[maxAbsGradIdx] ?? y1;
    const gradDistPx = dists[maxAbsGradIdx] ?? 0;
    const signedPeakGrad = gradients[maxAbsGradIdx] ?? 0;

    const overlays: PluginOverlay[] = [
      {
        kind: 'line',
        id: 'line-profile-axis',
        x1: round6(x1),
        y1: round6(y1),
        x2: round6(x2),
        y2: round6(y2),
        color: '#38bdf8',
        strokeWidth: 1.5,
        label: `Line (${round6(totalLengthPx).toFixed(1)} px)`,
        group: 'line-gradient-profile',
      },
      {
        kind: 'point',
        id: 'line-profile-peak',
        x: round6(peakX),
        y: round6(peakY),
        symbol: 'diamond',
        radius: 4,
        color: '#f59e0b',
        label: `Peak ${round6(peakIntensity).toFixed(1)}`,
        group: 'line-gradient-profile',
      },
      {
        kind: 'point',
        id: 'line-profile-max-gradient',
        x: round6(gradX),
        y: round6(gradY),
        symbol: 'square',
        radius: 4,
        color: '#ec4899',
        label: `Max |dI/ds| ${round6(Math.max(0, maxAbsGradient)).toFixed(2)}/px`,
        group: 'line-gradient-profile',
      },
    ];

    if (leftHalfCoord !== null) {
      overlays.push({
        kind: 'point',
        id: 'line-profile-fwhm-left',
        x: round6(leftHalfCoord.x),
        y: round6(leftHalfCoord.y),
        symbol: 'circle',
        radius: 3,
        color: '#22c55e',
        label: 'FWHM Left',
        group: 'line-gradient-profile',
      });
    }
    if (rightHalfCoord !== null) {
      overlays.push({
        kind: 'point',
        id: 'line-profile-fwhm-right',
        x: round6(rightHalfCoord.x),
        y: round6(rightHalfCoord.y),
        symbol: 'circle',
        radius: 3,
        color: '#22c55e',
        label: 'FWHM Right',
        group: 'line-gradient-profile',
      });
    }

    return {
      metrics: {
        lineLengthPx: round6(totalLengthPx),
        lineLengthUm: pixelSizeUm !== null ? round6(totalLengthPx * pixelSizeUm) : null,
        samples,
        peakIntensity: round6(peakIntensity),
        baselineIntensity: round6(baselineIntensity),
        edgeContrast: round6(edgeContrast),
        peakDistancePx: round6(peakDistPx),
        peakDistanceUm: pixelSizeUm !== null ? round6(peakDistPx * pixelSizeUm) : null,
        fwhmPx: fwhmPx !== null ? round6(fwhmPx) : null,
        fwhmUm: fwhmPx !== null && pixelSizeUm !== null ? round6(fwhmPx * pixelSizeUm) : null,
        maxAbsGradientPerPx: round6(Math.max(0, maxAbsGradient)),
        maxAbsGradientPerUm:
          pixelSizeUm !== null ? round6(Math.max(0, maxAbsGradient) / pixelSizeUm) : null,
        peakGradientSignedPerPx: round6(signedPeakGrad),
        maxGradientDistancePx: round6(gradDistPx),
      },
      tables: [
        {
          id: 'line_profile',
          title: 'Calibrated Line Intensity & Gradient Profile',
          columns: [
            { key: 'sampleIndex', label: 'Sample', dtype: 'number' },
            { key: 'x', label: 'X', unit: 'px', dtype: 'number' },
            { key: 'y', label: 'Y', unit: 'px', dtype: 'number' },
            { key: 'distancePx', label: 'Distance', unit: 'px', dtype: 'number' },
            { key: 'distanceUm', label: 'Distance', unit: 'um', dtype: 'number' },
            { key: 'intensity', label: 'Intensity', unit: 'ADU', dtype: 'number' },
            { key: 'gradientPerPx', label: 'Gradient', unit: 'ADU/px', dtype: 'number' },
            { key: 'gradientPerUm', label: 'Gradient', unit: 'ADU/um', dtype: 'number' },
          ],
          rows,
        },
      ],
      overlays,
      warnings,
    };
  },
});

export const BUILTIN_PLUGINS: readonly PixelogyPluginDefinition[] = Object.freeze([
  radialIntensityProfilePlugin,
  lineGradientProfilePlugin,
]);

export function listBuiltinPlugins(): readonly PixelogyPluginDefinition[] {
  return BUILTIN_PLUGINS;
}

export function getBuiltinPlugin(id: string): PixelogyPluginDefinition | undefined {
  return BUILTIN_PLUGINS.find((p) => p.manifest.id === id);
}
