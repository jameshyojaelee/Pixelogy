/// <reference types="@webgpu/types" />
/**
 * Hardware-accelerated WebGPU 3D volume and segmented-surface raymarching engine
 * with automatic WebGL2 `TEXTURE_3D` fallback, deterministic Canvas2D software fallback,
 * and exact CPU ray-pick (`pickLabelAt`) for interactive 3D instance selection.
 */

import {
  VOLUME3D_FRAGMENT_GLSL,
  VOLUME3D_FRAGMENT_WGSL,
  VOLUME3D_UNIFORM_FLOATS,
  VOLUME3D_VERTEX_GLSL,
  VOLUME3D_VERTEX_WGSL,
} from './shaders/volume3d-wgsl.js';

export type Volume3dRenderMode = 'mip' | 'alpha' | 'isosurface' | 'segmented_surface';

export interface Volume3dFrameSpec {
  readonly width: number;
  readonly height: number;
  readonly yaw: number;
  readonly pitch: number;
  readonly zoom: number;
  readonly zScale: number;
  readonly mode: Volume3dRenderMode;
  readonly clipX: readonly [number, number];
  readonly clipY: readonly [number, number];
  readonly clipZ: readonly [number, number];
  readonly alphaDensity?: number;
  readonly isoThreshold?: number;
  readonly selectedLabelId?: number | null;
  readonly labelColorMode?: 'glasbey' | 'intensity';
  readonly showLabels?: boolean;
}

export interface Volume3dChannelInput {
  readonly data: Uint8Array;
  readonly lutR: Uint8Array;
  readonly lutG: Uint8Array;
  readonly lutB: Uint8Array;
  readonly visible: boolean;
}

export interface Volume3dInputVolume {
  readonly vx: number;
  readonly vy: number;
  readonly nz: number;
  readonly channels: readonly Volume3dChannelInput[];
  readonly labels?: Uint32Array | null;
  readonly labelIntensities?: Float32Array | null;
}

export interface Volume3dRendererHandle {
  readonly backend: 'webgpu' | 'webgl2' | 'canvas2d';
  uploadVolume(vol: Volume3dInputVolume): void;
  render(spec: Volume3dFrameSpec): Uint8ClampedArray | void;
  pickLabelAt(x: number, y: number, spec: Volume3dFrameSpec): number | null;
  dispose(): void;
}

export interface Volume3dCameraBasis {
  readonly camPos: readonly [number, number, number];
  readonly right: readonly [number, number, number];
  readonly down: readonly [number, number, number];
  readonly forward: readonly [number, number, number];
  readonly focal: number;
  readonly aspect: number;
  readonly halfExtents: readonly [number, number, number];
}

const GLASBEY_16: readonly (readonly [number, number, number])[] = [
  [0.9, 0.35, 0.25],
  [0.22, 0.68, 0.88],
  [0.25, 0.78, 0.45],
  [0.95, 0.78, 0.2],
  [0.76, 0.4, 0.86],
  [0.96, 0.56, 0.16],
  [0.2, 0.82, 0.78],
  [0.92, 0.32, 0.64],
  [0.58, 0.82, 0.24],
  [0.42, 0.54, 0.96],
  [0.88, 0.58, 0.52],
  [0.45, 0.88, 0.68],
  [0.94, 0.68, 0.8],
  [0.68, 0.74, 0.94],
  [0.86, 0.74, 0.4],
  [0.54, 0.7, 0.46],
];

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function renderModeToInt(mode: Volume3dRenderMode): number {
  switch (mode) {
    case 'mip':
      return 0;
    case 'alpha':
      return 1;
    case 'isosurface':
      return 2;
    case 'segmented_surface':
      return 3;
  }
}

/**
 * Compute deterministic orbit camera basis and anisotropic volume half-extents,
 * shared identically across WebGPU, WebGL2, Canvas2D, and CPU ray-picking.
 */
export function computeVolume3dCamera(
  spec: Volume3dFrameSpec,
  vx: number,
  vy: number,
  nz: number,
): Volume3dCameraBasis {
  const zScale = Number.isFinite(spec.zScale) && spec.zScale > 0 ? spec.zScale : 1;
  const maxDim = Math.max(vx, vy, nz * zScale, 1);
  const hx = (0.5 * vx) / maxDim;
  const hy = (0.5 * vy) / maxDim;
  const hz = (0.5 * nz * zScale) / maxDim;

  const yaw = Number.isFinite(spec.yaw) ? spec.yaw : 0;
  const pitch = Number.isFinite(spec.pitch) ? spec.pitch : 0;
  const zoom = Number.isFinite(spec.zoom) && spec.zoom > 0.05 ? spec.zoom : 1;

  const sinY = Math.sin(yaw);
  const cosY = Math.cos(yaw);
  const sinP = Math.sin(pitch);
  const cosP = Math.cos(pitch);

  // Unit vector from origin toward camera
  const cx = sinY * cosP;
  const cy = sinP;
  const cz = cosY * cosP;

  const forward: readonly [number, number, number] = [-cx, -cy, -cz];
  const right: readonly [number, number, number] = [cosY, 0, -sinY];
  // screenDown = cross(right, forward) -> at yaw=0, pitch=0 gives (0, 1, 0)
  const down: readonly [number, number, number] = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];

  const dist = 1.8;
  const camPos: readonly [number, number, number] = [cx * dist, cy * dist, cz * dist];
  const focal = 1.6 * zoom;
  const aspect = Math.max(spec.width, 1) / Math.max(spec.height, 1);

  return {
    camPos,
    right,
    down,
    forward,
    focal,
    aspect,
    halfExtents: [hx, hy, hz],
  };
}

function intersectRayAabb(
  ro: readonly [number, number, number],
  rd: readonly [number, number, number],
  bmin: readonly [number, number, number],
  bmax: readonly [number, number, number],
): readonly [number, number] {
  const invX = Math.abs(rd[0]) < 1e-7 ? 1e9 : 1 / rd[0];
  const invY = Math.abs(rd[1]) < 1e-7 ? 1e9 : 1 / rd[1];
  const invZ = Math.abs(rd[2]) < 1e-7 ? 1e9 : 1 / rd[2];

  const tx0 = (bmin[0] - ro[0]) * invX;
  const tx1 = (bmax[0] - ro[0]) * invX;
  const ty0 = (bmin[1] - ro[1]) * invY;
  const ty1 = (bmax[1] - ro[1]) * invY;
  const tz0 = (bmin[2] - ro[2]) * invZ;
  const tz1 = (bmax[2] - ro[2]) * invZ;

  const tNear = Math.max(Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1), 0);
  const tFar = Math.min(Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));
  return [tNear, tFar];
}

function validateAndCompositeVolume(vol: Volume3dInputVolume): {
  readonly vx: number;
  readonly vy: number;
  readonly nz: number;
  readonly rgba: Uint8Array;
  readonly labels: Uint32Array | null;
  readonly labelIntensities: Float32Array | null;
} {
  const { vx, vy, nz } = vol;
  if (!Number.isInteger(vx) || vx <= 0 || !Number.isInteger(vy) || vy <= 0 || !Number.isInteger(nz) || nz <= 0) {
    throw new RangeError(`Invalid 3D volume dimensions (${vx}x${vy}x${nz})`);
  }
  const nVoxels = vx * vy * nz;
  const rgba = new Uint8Array(nVoxels * 4);

  for (const ch of vol.channels) {
    if (!ch.visible) continue;
    if (ch.data.length !== nVoxels) {
      throw new RangeError(`Channel voxel length (${ch.data.length}) does not match ${vx}x${vy}x${nz}`);
    }
    const lutR = ch.lutR;
    const lutG = ch.lutG;
    const lutB = ch.lutB;
    for (let i = 0; i < nVoxels; i += 1) {
      const val = ch.data[i]!;
      const r = lutR[val] ?? val;
      const g = lutG[val] ?? val;
      const b = lutB[val] ?? val;
      const base = i * 4;
      const nr = rgba[base]! + r;
      const ng = rgba[base + 1]! + g;
      const nb = rgba[base + 2]! + b;
      rgba[base] = nr > 255 ? 255 : nr;
      rgba[base + 1] = ng > 255 ? 255 : ng;
      rgba[base + 2] = nb > 255 ? 255 : nb;
      if (val > rgba[base + 3]!) {
        rgba[base + 3] = val;
      }
    }
  }

  let labels: Uint32Array | null = null;
  if (vol.labels && vol.labels.length > 0) {
    if (vol.labels.length !== nVoxels) {
      throw new RangeError(`Labels voxel length (${vol.labels.length}) does not match ${vx}x${vy}x${nz}`);
    }
    labels = new Uint32Array(vol.labels);
  }

  const labelIntensities =
    vol.labelIntensities && vol.labelIntensities.length > 0
      ? new Float32Array(vol.labelIntensities)
      : null;

  return { vx, vy, nz, rgba, labels, labelIntensities };
}

function buildLabelIntensityTextureRgba(intensities: Float32Array | null): {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;
} {
  if (!intensities || intensities.length === 0) {
    return { width: 1, height: 1, data: new Uint8Array([128, 128, 128, 255]) };
  }
  const width = 256;
  const height = Math.max(1, Math.ceil(intensities.length / width));
  let maxVal = 0;
  for (let i = 0; i < intensities.length; i += 1) {
    const v = intensities[i]!;
    if (Number.isFinite(v) && v > maxVal) maxVal = v;
  }
  const invMax = maxVal > 1e-8 ? 1 / maxVal : 1;
  const data = new Uint8Array(width * height * 4);
  for (let i = 0; i < intensities.length; i += 1) {
    const v = intensities[i]!;
    const norm = Number.isFinite(v) ? clamp01(maxVal > 1 ? v * invMax : v) : 0;
    const byte = Math.round(norm * 255);
    const off = i * 4;
    data[off] = byte;
    data[off + 1] = byte;
    data[off + 2] = byte;
    data[off + 3] = 255;
  }
  return { width, height, data };
}

function packUniforms(
  spec: Volume3dFrameSpec,
  vx: number,
  vy: number,
  nz: number,
  stepCount: number,
): ArrayBuffer {
  const cam = computeVolume3dCamera(spec, vx, vy, nz);
  const buf = new ArrayBuffer(VOLUME3D_UNIFORM_FLOATS * 4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const zScale = Number.isFinite(spec.zScale) && spec.zScale > 0 ? spec.zScale : 1;
  const clipX0 = clamp01(Math.min(spec.clipX[0], spec.clipX[1]));
  const clipX1 = clamp01(Math.max(spec.clipX[0], spec.clipX[1]));
  const clipY0 = clamp01(Math.min(spec.clipY[0], spec.clipY[1]));
  const clipY1 = clamp01(Math.max(spec.clipY[0], spec.clipY[1]));
  const clipZ0 = clamp01(Math.min(spec.clipZ[0], spec.clipZ[1]));
  const clipZ1 = clamp01(Math.max(spec.clipZ[0], spec.clipZ[1]));

  // 0: viewport
  f32[0] = Math.max(spec.width, 1);
  f32[1] = Math.max(spec.height, 1);
  f32[2] = cam.focal;
  f32[3] = zScale;

  // 1: cameraPos
  f32[4] = cam.camPos[0];
  f32[5] = cam.camPos[1];
  f32[6] = cam.camPos[2];
  f32[7] = stepCount;

  // 2: cameraRight
  f32[8] = cam.right[0];
  f32[9] = cam.right[1];
  f32[10] = cam.right[2];
  f32[11] = cam.aspect;

  // 3: cameraDown
  f32[12] = cam.down[0];
  f32[13] = cam.down[1];
  f32[14] = cam.down[2];
  f32[15] = spec.alphaDensity ?? 1.5;

  // 4: cameraForward
  f32[16] = cam.forward[0];
  f32[17] = cam.forward[1];
  f32[18] = cam.forward[2];
  f32[19] = spec.isoThreshold ?? 0.35;

  // 5: boxHalfExtents
  f32[20] = cam.halfExtents[0];
  f32[21] = cam.halfExtents[1];
  f32[22] = cam.halfExtents[2];
  f32[23] = renderModeToInt(spec.mode);

  // 6: clipMin
  f32[24] = clipX0;
  f32[25] = clipY0;
  f32[26] = clipZ0;
  f32[27] = spec.labelColorMode === 'intensity' ? 1.0 : 0.0;

  // 7: clipMax
  f32[28] = clipX1;
  f32[29] = clipY1;
  f32[30] = clipZ1;
  f32[31] = spec.showLabels ? 1.0 : 0.0;

  // 8: volDims (u32)
  u32[32] = vx >>> 0;
  u32[33] = vy >>> 0;
  u32[34] = nz >>> 0;
  u32[35] = spec.selectedLabelId && spec.selectedLabelId > 0 ? spec.selectedLabelId >>> 0 : 0;

  return buf;
}

/**
 * Deterministic CPU ray-pick helper: casts a ray from canvas pixel `(x, y)` through the
 * clipped 3D volume and returns the first positive segmented instance label ID encountered
 * (or `null` when background / clipped / no labels).
 */
export function raycastPickLabel3d(
  vol: {
    readonly vx: number;
    readonly vy: number;
    readonly nz: number;
    readonly labels: Uint32Array | null;
  },
  x: number,
  y: number,
  spec: Volume3dFrameSpec,
): number | null {
  const { vx, vy, nz, labels } = vol;
  if (!labels || labels.length !== vx * vy * nz) return null;
  if (spec.width <= 0 || spec.height <= 0) return null;
  if (x < 0 || y < 0 || x >= spec.width || y >= spec.height) return null;

  const cam = computeVolume3dCamera(spec, vx, vy, nz);
  const ndcX = ((x + 0.5) / spec.width) * 2 - 1;
  const ndcY = ((y + 0.5) / spec.height) * 2 - 1;

  const rdx = cam.forward[0] * cam.focal + cam.right[0] * (ndcX * cam.aspect) + cam.down[0] * ndcY;
  const rdy = cam.forward[1] * cam.focal + cam.right[1] * (ndcX * cam.aspect) + cam.down[1] * ndcY;
  const rdz = cam.forward[2] * cam.focal + cam.right[2] * (ndcX * cam.aspect) + cam.down[2] * ndcY;
  const rLen = Math.hypot(rdx, rdy, rdz);
  if (rLen <= 1e-8) return null;
  const rd: readonly [number, number, number] = [rdx / rLen, rdy / rLen, rdz / rLen];

  const [hx, hy, hz] = cam.halfExtents;
  const clipX0 = clamp01(Math.min(spec.clipX[0], spec.clipX[1]));
  const clipX1 = clamp01(Math.max(spec.clipX[0], spec.clipX[1]));
  const clipY0 = clamp01(Math.min(spec.clipY[0], spec.clipY[1]));
  const clipY1 = clamp01(Math.max(spec.clipY[0], spec.clipY[1]));
  const clipZ0 = clamp01(Math.min(spec.clipZ[0], spec.clipZ[1]));
  const clipZ1 = clamp01(Math.max(spec.clipZ[0], spec.clipZ[1]));

  const bmin: readonly [number, number, number] = [
    -hx + 2 * hx * clipX0,
    -hy + 2 * hy * clipY0,
    -hz + 2 * hz * clipZ0,
  ];
  const bmax: readonly [number, number, number] = [
    -hx + 2 * hx * clipX1,
    -hy + 2 * hy * clipY1,
    -hz + 2 * hz * clipZ1,
  ];

  const [tNear, tFar] = intersectRayAabb(cam.camPos, rd, bmin, bmax);
  if (tFar <= tNear) return null;

  const maxDim = Math.max(vx, vy, nz);
  const stepDist = Math.min(0.5 / maxDim, (tFar - tNear) / 64);
  const steps = Math.min(2048, Math.max(64, Math.ceil((tFar - tNear) / Math.max(stepDist, 1e-4))));
  const dt = (tFar - tNear) / steps;

  const inv2Hx = 1 / Math.max(2 * hx, 1e-6);
  const inv2Hy = 1 / Math.max(2 * hy, 1e-6);
  const inv2Hz = 1 / Math.max(2 * hz, 1e-6);
  const sliceSize = vx * vy;

  for (let i = 0; i < steps; i += 1) {
    const t = tNear + (i + 0.5) * dt;
    const px = cam.camPos[0] + rd[0] * t;
    const py = cam.camPos[1] + rd[1] * t;
    const pz = cam.camPos[2] + rd[2] * t;

    const u = px * inv2Hx + 0.5;
    const v = py * inv2Hy + 0.5;
    const w = pz * inv2Hz + 0.5;

    const ix = Math.max(0, Math.min(vx - 1, Math.floor(u * vx)));
    const iy = Math.max(0, Math.min(vy - 1, Math.floor(v * vy)));
    const iz = Math.max(0, Math.min(nz - 1, Math.floor(w * nz)));

    const id = labels[iz * sliceSize + iy * vx + ix]!;
    if (id !== 0) return id;
  }

  return null;
}

function glasbeyRgb(id: number): readonly [number, number, number] {
  const h = (Math.imul(id >>> 0, 2654435761) >>> 24) % 16;
  return GLASBEY_16[h]!;
}

function viridisRgb(tIn: number): readonly [number, number, number] {
  const t = clamp01(tIn);
  const stops: readonly (readonly [number, number, number])[] = [
    [0.267, 0.005, 0.329],
    [0.229, 0.322, 0.546],
    [0.128, 0.567, 0.551],
    [0.369, 0.789, 0.383],
    [0.993, 0.906, 0.144],
  ];
  const scaled = t * 4;
  const i0 = Math.min(3, Math.floor(scaled));
  const f = scaled - i0;
  const a = stops[i0]!;
  const b = stops[i0 + 1]!;
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

function blinnPhongCpu(
  baseRgb: readonly [number, number, number],
  nx: number,
  ny: number,
  nz: number,
  vx: number,
  vy: number,
  vz: number,
  camRight: readonly [number, number, number],
  camDown: readonly [number, number, number],
): readonly [number, number, number] {
  const nLen = Math.hypot(nx, ny, nz);
  let onx = nLen > 1e-5 ? nx / nLen : vx;
  let ony = nLen > 1e-5 ? ny / nLen : vy;
  let onz = nLen > 1e-5 ? nz / nLen : vz;
  if (onx * vx + ony * vy + onz * vz < 0) {
    onx = -onx;
    ony = -ony;
    onz = -onz;
  }

  let lx = camRight[0] * 0.45 - camDown[0] * 0.55 + vx * 0.7;
  let ly = camRight[1] * 0.45 - camDown[1] * 0.55 + vy * 0.7;
  let lz = camRight[2] * 0.45 - camDown[2] * 0.55 + vz * 0.7;
  const lLen = Math.hypot(lx, ly, lz) || 1;
  lx /= lLen;
  ly /= lLen;
  lz /= lLen;

  let hx = lx + vx;
  let hy = ly + vy;
  let hz = lz + vz;
  const hLen = Math.hypot(hx, hy, hz) || 1;
  hx /= hLen;
  hy /= hLen;
  hz /= hLen;

  const diff = Math.max(0, onx * lx + ony * ly + onz * lz);
  const spec = Math.pow(Math.max(0, onx * hx + ony * hy + onz * hz), 28);
  const rim = Math.pow(1 - Math.max(0, onx * vx + ony * vy + onz * vz), 2.5);
  const shade = 0.24 + 0.74 * diff;
  const add = 0.26 * spec + 0.12 * rim;
  return [
    clamp01(baseRgb[0] * shade + add),
    clamp01(baseRgb[1] * shade + add),
    clamp01(baseRgb[2] * shade + add),
  ];
}

/**
 * Deterministic CPU software 3D raymarcher matching the WebGPU/WebGL2 shaders across
 * all 4 render modes (`mip`, `alpha`, `isosurface`, `segmented_surface`).
 */
export function renderVolume3dSoftware(
  vol: {
    readonly vx: number;
    readonly vy: number;
    readonly nz: number;
    readonly rgba: Uint8Array;
    readonly labels: Uint32Array | null;
    readonly labelIntensities: Float32Array | null;
  },
  spec: Volume3dFrameSpec,
): Uint8ClampedArray {
  const width = Math.max(1, Math.floor(spec.width));
  const height = Math.max(1, Math.floor(spec.height));
  const out = new Uint8ClampedArray(width * height * 4);

  const { vx, vy, nz, rgba, labels, labelIntensities } = vol;
  const cam = computeVolume3dCamera(spec, vx, vy, nz);
  const [hx, hy, hz] = cam.halfExtents;
  const clipX0 = clamp01(Math.min(spec.clipX[0], spec.clipX[1]));
  const clipX1 = clamp01(Math.max(spec.clipX[0], spec.clipX[1]));
  const clipY0 = clamp01(Math.min(spec.clipY[0], spec.clipY[1]));
  const clipY1 = clamp01(Math.max(spec.clipY[0], spec.clipY[1]));
  const clipZ0 = clamp01(Math.min(spec.clipZ[0], spec.clipZ[1]));
  const clipZ1 = clamp01(Math.max(spec.clipZ[0], spec.clipZ[1]));

  const bmin: readonly [number, number, number] = [
    -hx + 2 * hx * clipX0,
    -hy + 2 * hy * clipY0,
    -hz + 2 * hz * clipZ0,
  ];
  const bmax: readonly [number, number, number] = [
    -hx + 2 * hx * clipX1,
    -hy + 2 * hy * clipY1,
    -hz + 2 * hz * clipZ1,
  ];

  const inv2Hx = 1 / Math.max(2 * hx, 1e-6);
  const inv2Hy = 1 / Math.max(2 * hy, 1e-6);
  const inv2Hz = 1 / Math.max(2 * hz, 1e-6);
  const sliceSize = vx * vy;
  const zScale = Number.isFinite(spec.zScale) && spec.zScale > 0 ? spec.zScale : 1;
  const steps = Math.max(32, Math.min(192, Math.ceil(Math.max(vx, vy, nz) * 1.5)));
  const density = Math.max(spec.alphaDensity ?? 1.5, 0.1);
  const isoThresh = clamp01(spec.isoThreshold ?? 0.35);
  const selectedId = spec.selectedLabelId && spec.selectedLabelId > 0 ? spec.selectedLabelId >>> 0 : 0;
  const useIntensity = spec.labelColorMode === 'intensity';
  const showLabels = Boolean(spec.showLabels);

  let maxLabelInt = 1;
  if (labelIntensities && labelIntensities.length > 0) {
    let m = 0;
    for (let i = 0; i < labelIntensities.length; i += 1) {
      if (labelIntensities[i]! > m) m = labelIntensities[i]!;
    }
    if (m > 1) maxLabelInt = m;
  }

  const labelColor = (id: number): readonly [number, number, number] => {
    if (useIntensity && labelIntensities && id < labelIntensities.length) {
      return viridisRgb(labelIntensities[id]! / maxLabelInt);
    }
    return glasbeyRgb(id);
  };

  const labelAt = (ix: number, iy: number, iz: number): number => {
    if (!labels || ix < 0 || iy < 0 || iz < 0 || ix >= vx || iy >= vy || iz >= nz) return 0;
    return labels[iz * sliceSize + iy * vx + ix]!;
  };

  const alphaAt = (ix: number, iy: number, iz: number): number => {
    const cx = ix < 0 ? 0 : ix >= vx ? vx - 1 : ix;
    const cy = iy < 0 ? 0 : iy >= vy ? vy - 1 : iy;
    const cz = iz < 0 ? 0 : iz >= nz ? nz - 1 : iz;
    return rgba[(cz * sliceSize + cy * vx + cx) * 4 + 3]! / 255;
  };

  for (let py = 0; py < height; py += 1) {
    const ndcY = ((py + 0.5) / height) * 2 - 1;
    for (let px = 0; px < width; px += 1) {
      const ndcX = ((px + 0.5) / width) * 2 - 1;
      const rdx = cam.forward[0] * cam.focal + cam.right[0] * (ndcX * cam.aspect) + cam.down[0] * ndcY;
      const rdy = cam.forward[1] * cam.focal + cam.right[1] * (ndcX * cam.aspect) + cam.down[1] * ndcY;
      const rdz = cam.forward[2] * cam.focal + cam.right[2] * (ndcX * cam.aspect) + cam.down[2] * ndcY;
      const rLen = Math.hypot(rdx, rdy, rdz) || 1;
      const rd: readonly [number, number, number] = [rdx / rLen, rdy / rLen, rdz / rLen];

      const [tNear, tFar] = intersectRayAabb(cam.camPos, rd, bmin, bmax);
      const outIdx = (py * width + px) * 4;

      if (tFar <= tNear) {
        out[outIdx] = 8;
        out[outIdx + 1] = 10;
        out[outIdx + 2] = 15;
        out[outIdx + 3] = 255;
        continue;
      }

      const dt = (tFar - tNear) / steps;
      const viewX = -rd[0];
      const viewY = -rd[1];
      const viewZ = -rd[2];
      let fr = 0.03;
      let fg = 0.04;
      let fb = 0.06;

      if (spec.mode === 'segmented_surface') {
        for (let i = 0; i < steps; i += 1) {
          const t = tNear + (i + 0.5) * dt;
          const u = (cam.camPos[0] + rd[0] * t) * inv2Hx + 0.5;
          const v = (cam.camPos[1] + rd[1] * t) * inv2Hy + 0.5;
          const w = (cam.camPos[2] + rd[2] * t) * inv2Hz + 0.5;
          const ix = Math.max(0, Math.min(vx - 1, Math.floor(u * vx)));
          const iy = Math.max(0, Math.min(vy - 1, Math.floor(v * vy)));
          const iz = Math.max(0, Math.min(nz - 1, Math.floor(w * nz)));
          const id = labelAt(ix, iy, iz);
          if (id !== 0) {
            const gx = (labelAt(ix + 1, iy, iz) === id ? 1 : 0) - (labelAt(ix - 1, iy, iz) === id ? 1 : 0);
            const gy = (labelAt(ix, iy + 1, iz) === id ? 1 : 0) - (labelAt(ix, iy - 1, iz) === id ? 1 : 0);
            const gz = (labelAt(ix, iy, iz + 1) === id ? 1 : 0) - (labelAt(ix, iy, iz - 1) === id ? 1 : 0);
            const shaded = blinnPhongCpu(
              labelColor(id),
              -gx,
              -gy,
              -gz / Math.max(zScale, 0.05),
              viewX,
              viewY,
              viewZ,
              cam.right,
              cam.down,
            );
            fr = shaded[0];
            fg = shaded[1];
            fb = shaded[2];
            if (selectedId !== 0 && id === selectedId) {
              fr = clamp01(fr * 0.45 + 1.0 * 0.55);
              fg = clamp01(fg * 0.45 + 0.92 * 0.55);
              fb = clamp01(fb * 0.45 + 0.3 * 0.55);
            }
            break;
          }
        }
      } else if (spec.mode === 'isosurface') {
        for (let i = 0; i < steps; i += 1) {
          const t = tNear + (i + 0.5) * dt;
          const u = (cam.camPos[0] + rd[0] * t) * inv2Hx + 0.5;
          const v = (cam.camPos[1] + rd[1] * t) * inv2Hy + 0.5;
          const w = (cam.camPos[2] + rd[2] * t) * inv2Hz + 0.5;
          const ix = Math.max(0, Math.min(vx - 1, Math.floor(u * vx)));
          const iy = Math.max(0, Math.min(vy - 1, Math.floor(v * vy)));
          const iz = Math.max(0, Math.min(nz - 1, Math.floor(w * nz)));
          const vOff = (iz * sliceSize + iy * vx + ix) * 4;
          if (rgba[vOff + 3]! / 255 >= isoThresh) {
            const gx = alphaAt(ix + 1, iy, iz) - alphaAt(ix - 1, iy, iz);
            const gy = alphaAt(ix, iy + 1, iz) - alphaAt(ix, iy - 1, iz);
            const gz = alphaAt(ix, iy, iz + 1) - alphaAt(ix, iy, iz - 1);
            const br = rgba[vOff]! / 255;
            const bg = rgba[vOff + 1]! / 255;
            const bb = rgba[vOff + 2]! / 255;
            const baseRgb: readonly [number, number, number] =
              br * br + bg * bg + bb * bb < 1e-4 ? [0.85, 0.9, 0.96] : [br, bg, bb];
            const shaded = blinnPhongCpu(
              baseRgb,
              -gx,
              -gy,
              -gz / Math.max(zScale, 0.05),
              viewX,
              viewY,
              viewZ,
              cam.right,
              cam.down,
            );
            fr = shaded[0];
            fg = shaded[1];
            fb = shaded[2];
            break;
          }
        }
      } else if (spec.mode === 'alpha') {
        let accR = 0;
        let accG = 0;
        let accB = 0;
        let accA = 0;
        for (let i = 0; i < steps; i += 1) {
          const t = tNear + (i + 0.5) * dt;
          const u = (cam.camPos[0] + rd[0] * t) * inv2Hx + 0.5;
          const v = (cam.camPos[1] + rd[1] * t) * inv2Hy + 0.5;
          const w = (cam.camPos[2] + rd[2] * t) * inv2Hz + 0.5;
          const ix = Math.max(0, Math.min(vx - 1, Math.floor(u * vx)));
          const iy = Math.max(0, Math.min(vy - 1, Math.floor(v * vy)));
          const iz = Math.max(0, Math.min(nz - 1, Math.floor(w * nz)));
          const vOff = (iz * sliceSize + iy * vx + ix) * 4;
          let sr = rgba[vOff]! / 255;
          let sg = rgba[vOff + 1]! / 255;
          let sb = rgba[vOff + 2]! / 255;
          let sigma = rgba[vOff + 3]! / 255;
          if (showLabels) {
            const id = labelAt(ix, iy, iz);
            if (id !== 0) {
              const lc = selectedId !== 0 && id === selectedId ? ([1, 0.92, 0.3] as const) : labelColor(id);
              sr = sr * 0.55 + lc[0] * 0.45;
              sg = sg * 0.55 + lc[1] * 0.45;
              sb = sb * 0.55 + lc[2] * 0.45;
              if (sigma < 0.35) sigma = 0.35;
            }
          }
          const a = 1 - Math.exp(-sigma * density * dt * 8);
          accR += (1 - accA) * a * sr;
          accG += (1 - accA) * a * sg;
          accB += (1 - accA) * a * sb;
          accA += (1 - accA) * a;
          if (accA >= 0.985) break;
        }
        fr = clamp01(accR + (1 - accA) * 0.03);
        fg = clamp01(accG + (1 - accA) * 0.04);
        fb = clamp01(accB + (1 - accA) * 0.06);
      } else {
        // mip
        let maxR = 0;
        let maxG = 0;
        let maxB = 0;
        let hitLabel = 0;
        for (let i = 0; i < steps; i += 1) {
          const t = tNear + (i + 0.5) * dt;
          const u = (cam.camPos[0] + rd[0] * t) * inv2Hx + 0.5;
          const v = (cam.camPos[1] + rd[1] * t) * inv2Hy + 0.5;
          const w = (cam.camPos[2] + rd[2] * t) * inv2Hz + 0.5;
          const ix = Math.max(0, Math.min(vx - 1, Math.floor(u * vx)));
          const iy = Math.max(0, Math.min(vy - 1, Math.floor(v * vy)));
          const iz = Math.max(0, Math.min(nz - 1, Math.floor(w * nz)));
          const vOff = (iz * sliceSize + iy * vx + ix) * 4;
          const sr = rgba[vOff]! / 255;
          const sg = rgba[vOff + 1]! / 255;
          const sb = rgba[vOff + 2]! / 255;
          if (sr > maxR) maxR = sr;
          if (sg > maxG) maxG = sg;
          if (sb > maxB) maxB = sb;
          if (showLabels && hitLabel === 0) {
            hitLabel = labelAt(ix, iy, iz);
          }
        }
        if (showLabels && hitLabel !== 0) {
          const lc =
            selectedId !== 0 && hitLabel === selectedId ? ([1, 0.92, 0.3] as const) : labelColor(hitLabel);
          maxR = maxR * 0.65 + lc[0] * 0.35;
          maxG = maxG * 0.65 + lc[1] * 0.35;
          maxB = maxB * 0.65 + lc[2] * 0.35;
        }
        fr = clamp01(maxR);
        fg = clamp01(maxG);
        fb = clamp01(maxB);
      }

      out[outIdx] = Math.round(fr * 255);
      out[outIdx + 1] = Math.round(fg * 255);
      out[outIdx + 2] = Math.round(fb * 255);
      out[outIdx + 3] = 255;
    }
  }

  return out;
}

function writeTexture3dAligned(
  device: GPUDevice,
  texture: GPUTexture,
  data: Uint8Array,
  vx: number,
  vy: number,
  nz: number,
  bytesPerPixel: number,
): void {
  const unalignedRow = vx * bytesPerPixel;
  const alignedRow = Math.ceil(unalignedRow / 256) * 256;
  if (alignedRow === unalignedRow) {
    device.queue.writeTexture(
      { texture },
      data.buffer as ArrayBuffer,
      { offset: data.byteOffset, bytesPerRow: alignedRow, rowsPerImage: vy },
      [vx, vy, nz],
    );
    return;
  }
  const padded = new Uint8Array(alignedRow * vy * nz);
  for (let z = 0; z < nz; z += 1) {
    for (let y = 0; y < vy; y += 1) {
      const srcOff = (z * vy + y) * unalignedRow;
      const dstOff = (z * vy + y) * alignedRow;
      padded.set(data.subarray(srcOff, srcOff + unalignedRow), dstOff);
    }
  }
  device.queue.writeTexture(
    { texture },
    padded,
    { bytesPerRow: alignedRow, rowsPerImage: vy },
    [vx, vy, nz],
  );
}

function writeTexture2dAligned(
  device: GPUDevice,
  texture: GPUTexture,
  data: Uint8Array,
  width: number,
  height: number,
  bytesPerPixel: number,
): void {
  const unalignedRow = width * bytesPerPixel;
  const alignedRow = Math.ceil(unalignedRow / 256) * 256;
  if (alignedRow === unalignedRow) {
    device.queue.writeTexture(
      { texture },
      data.buffer as ArrayBuffer,
      { offset: data.byteOffset, bytesPerRow: alignedRow, rowsPerImage: height },
      [width, height, 1],
    );
    return;
  }
  const padded = new Uint8Array(alignedRow * height);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * unalignedRow;
    const dstOff = y * alignedRow;
    padded.set(data.subarray(srcOff, srcOff + unalignedRow), dstOff);
  }
  device.queue.writeTexture(
    { texture },
    padded,
    { bytesPerRow: alignedRow, rowsPerImage: height },
    [width, height, 1],
  );
}

async function tryCreateWebGpuVolume3d(canvas: HTMLCanvasElement): Promise<Volume3dRendererHandle | null> {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu || typeof gpu.requestAdapter !== 'function') return null;

  const adapter = await gpu.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu') as GPUCanvasContext | null;
  if (!context) {
    device.destroy();
    return null;
  }

  const targetFormat = gpu.getPreferredCanvasFormat();
  context.configure({ device, format: targetFormat, alphaMode: 'opaque' });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '3d' },
      },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      {
        binding: 3,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'uint', viewDimension: '3d' },
      },
      {
        binding: 4,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
    ],
  });

  const pipeline = await device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    vertex: {
      module: device.createShaderModule({ code: VOLUME3D_VERTEX_WGSL }),
      entryPoint: 'vertex',
    },
    fragment: {
      module: device.createShaderModule({ code: VOLUME3D_FRAGMENT_WGSL }),
      entryPoint: 'fragment',
      targets: [{ format: targetFormat }],
    },
  });

  const uniformBuffer = device.createBuffer({
    size: VOLUME3D_UNIFORM_FLOATS * 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const sampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });

  let volumeTex: GPUTexture | null = null;
  let labelTex: GPUTexture | null = null;
  let intensityTex: GPUTexture | null = null;
  let bindGroup: GPUBindGroup | null = null;
  let cachedVol: ReturnType<typeof validateAndCompositeVolume> | null = null;
  let configuredW = canvas.width;
  let configuredH = canvas.height;

  const destroyTextures = () => {
    volumeTex?.destroy();
    labelTex?.destroy();
    intensityTex?.destroy();
    volumeTex = null;
    labelTex = null;
    intensityTex = null;
    bindGroup = null;
  };

  return {
    backend: 'webgpu',
    uploadVolume(vol) {
      const processed = validateAndCompositeVolume(vol);
      cachedVol = processed;
      destroyTextures();

      const { vx, vy, nz, rgba, labels, labelIntensities } = processed;
      volumeTex = device.createTexture({
        size: [vx, vy, nz],
        dimension: '3d',
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      writeTexture3dAligned(device, volumeTex, rgba, vx, vy, nz, 4);

      const labelDims: [number, number, number] = labels ? [vx, vy, nz] : [1, 1, 1];
      labelTex = device.createTexture({
        size: labelDims,
        dimension: '3d',
        format: 'r32uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const labelBytes = labels
        ? new Uint8Array(labels.buffer, labels.byteOffset, labels.byteLength)
        : new Uint8Array(4);
      writeTexture3dAligned(device, labelTex, labelBytes, labelDims[0], labelDims[1], labelDims[2], 4);

      const lut = buildLabelIntensityTextureRgba(labelIntensities);
      intensityTex = device.createTexture({
        size: [lut.width, lut.height, 1],
        dimension: '2d',
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      writeTexture2dAligned(device, intensityTex, lut.data, lut.width, lut.height, 4);

      bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: volumeTex.createView({ dimension: '3d' }) },
          { binding: 2, resource: sampler },
          { binding: 3, resource: labelTex.createView({ dimension: '3d' }) },
          { binding: 4, resource: intensityTex.createView({ dimension: '2d' }) },
        ],
      });
    },
    render(spec) {
      if (!cachedVol || !bindGroup) return;
      const w = Math.max(1, Math.floor(spec.width));
      const h = Math.max(1, Math.floor(spec.height));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      if (configuredW !== w || configuredH !== h) {
        configuredW = w;
        configuredH = h;
        context.configure({ device, format: targetFormat, alphaMode: 'opaque' });
      }
      const steps = Math.max(64, Math.min(256, Math.ceil(Math.max(cachedVol.vx, cachedVol.vy, cachedVol.nz) * 2)));
      const uniformData = packUniforms(spec, cachedVol.vx, cachedVol.vy, cachedVol.nz, steps);
      device.queue.writeBuffer(uniformBuffer, 0, uniformData);

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: context.getCurrentTexture().createView(),
            loadOp: 'clear',
            clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
            storeOp: 'store',
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    pickLabelAt(x, y, spec) {
      if (!cachedVol) return null;
      return raycastPickLabel3d(cachedVol, x, y, spec);
    },
    dispose() {
      destroyTextures();
      uniformBuffer.destroy();
      context.unconfigure();
      device.destroy();
      cachedVol = null;
    },
  };
}

function tryCreateWebGl2Volume3d(canvas: HTMLCanvasElement): Volume3dRendererHandle | null {
  const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
  if (!gl) return null;

  const compile = (type: number, source: string): WebGLShader => {
    const shader = gl.createShader(type);
    if (!shader) throw new Error('WebGL2 createShader failed');
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) ?? 'unknown shader error';
      gl.deleteShader(shader);
      throw new Error(`WebGL2 3D volume shader compile error: ${log}`);
    }
    return shader;
  };

  let vs: WebGLShader | null = null;
  let fs: WebGLShader | null = null;
  let program: WebGLProgram | null = null;
  try {
    vs = compile(gl.VERTEX_SHADER, VOLUME3D_VERTEX_GLSL);
    fs = compile(gl.FRAGMENT_SHADER, VOLUME3D_FRAGMENT_GLSL);
    program = gl.createProgram();
    if (!program) throw new Error('WebGL2 createProgram failed');
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) ?? 'unknown link error';
      throw new Error(`WebGL2 3D volume program link error: ${log}`);
    }
  } catch {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    if (program) gl.deleteProgram(program);
    return null;
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);

  const vao = gl.createVertexArray();
  let volumeTex: WebGLTexture | null = null;
  let labelTex: WebGLTexture | null = null;
  let intensityTex: WebGLTexture | null = null;
  let cachedVol: ReturnType<typeof validateAndCompositeVolume> | null = null;

  const locs = {
    viewport: gl.getUniformLocation(program, 'uViewport'),
    cameraPos: gl.getUniformLocation(program, 'uCameraPos'),
    cameraRight: gl.getUniformLocation(program, 'uCameraRight'),
    cameraDown: gl.getUniformLocation(program, 'uCameraDown'),
    cameraForward: gl.getUniformLocation(program, 'uCameraForward'),
    boxHalfExtents: gl.getUniformLocation(program, 'uBoxHalfExtents'),
    clipMin: gl.getUniformLocation(program, 'uClipMin'),
    clipMax: gl.getUniformLocation(program, 'uClipMax'),
    volDims: gl.getUniformLocation(program, 'uVolDims'),
    volumeTex: gl.getUniformLocation(program, 'uVolumeTex'),
    labelTex: gl.getUniformLocation(program, 'uLabelTex'),
    labelIntensityTex: gl.getUniformLocation(program, 'uLabelIntensityTex'),
  };

  const destroyTextures = () => {
    if (volumeTex) gl.deleteTexture(volumeTex);
    if (labelTex) gl.deleteTexture(labelTex);
    if (intensityTex) gl.deleteTexture(intensityTex);
    volumeTex = null;
    labelTex = null;
    intensityTex = null;
  };

  return {
    backend: 'webgl2',
    uploadVolume(vol) {
      const processed = validateAndCompositeVolume(vol);
      cachedVol = processed;
      destroyTextures();
      const { vx, vy, nz, rgba, labels, labelIntensities } = processed;

      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

      volumeTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, volumeTex);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, vx, vy, nz, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

      labelTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, labelTex);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      const lDims: [number, number, number] = labels ? [vx, vy, nz] : [1, 1, 1];
      gl.texImage3D(
        gl.TEXTURE_3D,
        0,
        gl.R32UI,
        lDims[0],
        lDims[1],
        lDims[2],
        0,
        gl.RED_INTEGER,
        gl.UNSIGNED_INT,
        labels ?? new Uint32Array(1),
      );

      const lut = buildLabelIntensityTextureRgba(labelIntensities);
      intensityTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, intensityTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, lut.width, lut.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, lut.data);
    },
    render(spec) {
      if (!cachedVol || !volumeTex || !labelTex || !intensityTex) return;
      const w = Math.max(1, Math.floor(spec.width));
      const h = Math.max(1, Math.floor(spec.height));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;

      const steps = Math.max(64, Math.min(256, Math.ceil(Math.max(cachedVol.vx, cachedVol.vy, cachedVol.nz) * 2)));
      const buf = packUniforms(spec, cachedVol.vx, cachedVol.vy, cachedVol.nz, steps);
      const f32 = new Float32Array(buf);
      const u32 = new Uint32Array(buf);

      gl.viewport(0, 0, w, h);
      gl.useProgram(program);
      gl.bindVertexArray(vao);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, volumeTex);
      gl.uniform1i(locs.volumeTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, labelTex);
      gl.uniform1i(locs.labelTex, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, intensityTex);
      gl.uniform1i(locs.labelIntensityTex, 2);

      gl.uniform4fv(locs.viewport, f32.subarray(0, 4));
      gl.uniform4fv(locs.cameraPos, f32.subarray(4, 8));
      gl.uniform4fv(locs.cameraRight, f32.subarray(8, 12));
      gl.uniform4fv(locs.cameraDown, f32.subarray(12, 16));
      gl.uniform4fv(locs.cameraForward, f32.subarray(16, 20));
      gl.uniform4fv(locs.boxHalfExtents, f32.subarray(20, 24));
      gl.uniform4fv(locs.clipMin, f32.subarray(24, 28));
      gl.uniform4fv(locs.clipMax, f32.subarray(28, 32));
      gl.uniform4uiv(locs.volDims, u32.subarray(32, 36));

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    },
    pickLabelAt(x, y, spec) {
      if (!cachedVol) return null;
      return raycastPickLabel3d(cachedVol, x, y, spec);
    },
    dispose() {
      destroyTextures();
      if (vao) gl.deleteVertexArray(vao);
      if (program) gl.deleteProgram(program);
      cachedVol = null;
    },
  };
}

function createCanvas2dVolume3d(canvas: HTMLCanvasElement | null | undefined): Volume3dRendererHandle {
  let cachedVol: ReturnType<typeof validateAndCompositeVolume> | null = null;
  let ctx: CanvasRenderingContext2D | null = null;

  return {
    backend: 'canvas2d',
    uploadVolume(vol) {
      cachedVol = validateAndCompositeVolume(vol);
    },
    render(spec) {
      if (!cachedVol) return new Uint8ClampedArray(0);
      const w = Math.max(1, Math.floor(spec.width));
      const h = Math.max(1, Math.floor(spec.height));
      const pixels = renderVolume3dSoftware(cachedVol, spec);

      if (canvas) {
        if (canvas.width !== w) canvas.width = w;
        if (canvas.height !== h) canvas.height = h;
        ctx ??= typeof canvas.getContext === 'function' ? canvas.getContext('2d') : null;
        if (ctx && typeof ctx.createImageData === 'function' && typeof ctx.putImageData === 'function') {
          const img = ctx.createImageData(w, h);
          img.data.set(pixels);
          ctx.putImageData(img, 0, 0);
        }
      }
      return pixels;
    },
    pickLabelAt(x, y, spec) {
      if (!cachedVol) return null;
      return raycastPickLabel3d(cachedVol, x, y, spec);
    },
    dispose() {
      cachedVol = null;
      ctx = null;
    },
  };
}

/**
 * Create a 3D hardware volume & segmented-surface renderer with automatic
 * WebGPU -> WebGL2 `TEXTURE_3D` -> deterministic Canvas2D fallback.
 */
export async function createVolume3dRenderer(
  canvas: HTMLCanvasElement,
): Promise<Volume3dRendererHandle> {
  if (canvas && typeof canvas.getContext === 'function') {
    try {
      const gpu = await tryCreateWebGpuVolume3d(canvas);
      if (gpu) return gpu;
    } catch {
      // Fall through cleanly to WebGL2
    }
    try {
      const gl2 = tryCreateWebGl2Volume3d(canvas);
      if (gl2) return gl2;
    } catch {
      // Fall through cleanly to Canvas2D
    }
  }
  return createCanvas2dVolume3d(canvas);
}
