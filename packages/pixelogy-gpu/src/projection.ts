import type { Plane, ProjectionMode } from './types.js';

function validate(planes: readonly Plane[]): Plane {
  const first = planes[0];
  if (!first?.length || planes.some((p) => p.length !== first.length || p.constructor !== first.constructor))
    throw new RangeError('Expected a nonempty, homogeneous stack of equal-sized planes');
  return first;
}

/** Row-major Z planes. Population SD by default. Slice and MIP preserve the source type.
 * Other reductions accumulate in JS doubles and round once to the requested Float32 output.
 * Nonfinite input propagates to its output pixel. */
export function projectStack(
  planes: readonly Plane[],
  mode: ProjectionMode,
  slice = 0,
  ddof: 0 | 1 = 0,
): Plane {
  const first = validate(planes);
  if (mode === 'slice') {
    if (!Number.isInteger(slice) || !planes[slice]) throw new RangeError('Invalid Z slice');
    return planes[slice]!.slice();
  }
  const n = planes.length;
  if (mode === 'stddev' && n <= ddof) throw new RangeError('Insufficient slices for sample SD');
  const out = mode === 'mip' ? first.slice() : new Float32Array(first.length);
  for (let i = 0; i < first.length; ++i) {
    if (mode === 'mip') {
      let max = first[i]!;
      for (let z = 1; z < n; ++z) max = Math.max(max, planes[z]![i]!);
      out[i] = max;
    } else if (mode === 'stddev') {
      // Welford on deviations from the first plane to protect a large offset.
      const origin = first[i]!;
      let mean = 0,
        m2 = 0;
      for (let z = 0; z < n; ++z) {
        const x = planes[z]![i]! - origin;
        const delta = x - mean;
        mean += delta / (z + 1);
        m2 += delta * (x - mean);
      }
      out[i] = Math.sqrt(Math.max(0, m2 / (n - ddof)));
    } else {
      // Neumaier compensation also handles sign-changing float images.
      let sum = 0,
        correction = 0;
      for (let z = 0; z < n; ++z) {
        const x = planes[z]![i]!;
        const next = sum + x;
        if (Number.isFinite(next))
          correction += Math.abs(sum) >= Math.abs(x) ? sum - next + x : x - next + sum;
        sum = next;
      }
      out[i] = (sum + correction) / (mode === 'mean' ? n : 1);
    }
  }
  return out;
}

/** Each output row corresponds to one Z plane. XZ fixes Y, YZ fixes X.
 * Apply spacingZ / spacingX (or spacingY) on display only. */
export function extractOrthoSlice<T extends Plane>(
  planes: readonly T[],
  width: number,
  height: number,
  axis: 'xz' | 'yz',
  index: number,
): T {
  const first = validate(planes);
  const xz = axis === 'xz',
    stride = xz ? width : height;
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    first.length !== width * height ||
    !Number.isInteger(index) ||
    index < 0 ||
    index >= (xz ? height : width)
  )
    throw new RangeError('Invalid orthogonal section');
  const size = stride * planes.length;
  const out = first instanceof Uint16Array ? new Uint16Array(size) : new Float32Array(size);
  planes.forEach((p, z) => {
    if (xz) out.set(p.subarray(index * width, (index + 1) * width), z * width);
    else for (let y = 0; y < height; ++y) out[z * height + y] = p[y * width + index]!;
  });
  return out as T;
}
