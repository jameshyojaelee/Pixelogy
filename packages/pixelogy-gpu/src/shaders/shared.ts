import { cvdRows } from '../luts.js';

export type Format = 'r16uint' | 'r16unorm' | 'r32float';
export interface ShaderOptions {
  format: Format;
  filterFloat: boolean;
}
// R16Unorm may expose only UnfilterableFloat, even with texture-formats-tier1.
// Four recovered counts also avoid normalized filtering rounding narrow windows.
export const hardwareFilter = (o: ShaderOptions) => o.format === 'r32float' && o.filterFloat;

/** Emit dot products explicitly to avoid row-major/column-major ambiguity. */
export function cvdShader(wgsl: boolean): string {
  const vec = wgsl ? 'vec3f' : 'vec3';
  const dot = (i: number) => 'dot(rgb, ' + vec + '(' + cvdRows[i]!.map((v) => v.toFixed(5)).join(', ') + '))';
  const apply = (i: number) => 'return ' + vec + '(' + [dot(i), dot(i + 1), dot(i + 2)].join(', ') + ');';
  return [
    wgsl ? 'fn simulate(rgb: vec3f, mode: f32) -> vec3f {' : 'vec3 simulate(vec3 rgb, float mode) {',
    '  if (mode == 1.0) { ' + apply(0) + ' }',
    '  if (mode == 2.0) { ' + apply(3) + ' }',
    '  if (mode == 3.0) {',
    '    if (' + dot(12) + ' >= 0.0) { ' + apply(6) + ' }',
    '    ' + apply(9),
    '  }',
    '  return rgb;',
    '}',
  ].join('\n');
}
