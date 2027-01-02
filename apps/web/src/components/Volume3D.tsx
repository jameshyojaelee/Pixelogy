import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointer,
} from 'react'
import {
  buildOctreeLevelSpecs,
  evaluateLutRgb,
  LUT_NAMES,
  ObliqueMprPlane,
  Octree3dBrickCache,
  sampleObliqueSliceCpu,
  simulateCvdSrgb,
  type CanonicalMprOrientation,
  type LutPresetName,
  type ObliqueSlabMode,
  type ObliqueSliceResult,
  type Octree3dBrickCacheStats,
  type OctreeLevelSpec,
} from '@pixelogy/gpu'
import {
  Compass,
  Film,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Scissors,
  SlidersHorizontal,
} from 'lucide-react'
import { clamp, download, effectivePixelSize, type Dataset, type Stage } from '../lib/model'

export type VolumeRenderMode = 'mip' | 'alpha' | 'isosurface' | 'nuclei3d'
export type Nuclei3dColorMode = 'glasbey' | 'marker'
export type VolumeBackendKind = 'webgpu' | 'webgl2' | 'canvas2d'

export interface VolumeClipBounds {
  xMin: number
  xMax: number
  yMin: number
  yMax: number
  zMin: number
  zMax: number
}

export interface Volume3DProps {
  d: Dataset
  s: Stage
  onClose?: () => void
  labels3d?: Uint32Array | null
  selectedId?: number | null
  onSelectId?: (id: number | null) => void
}

const LUT_SET = new Set<string>(LUT_NAMES)

function resolveLutName(name: string): LutPresetName {
  const k = name.toLowerCase()
  return LUT_SET.has(k) ? (k as LutPresetName) : 'grays'
}

export function buildVolumeLut(name: string): {
  lutR: Uint8Array
  lutG: Uint8Array
  lutB: Uint8Array
  nonZeroFloor: boolean
} {
  const preset = resolveLutName(name)
  const lutR = new Uint8Array(256)
  const lutG = new Uint8Array(256)
  const lutB = new Uint8Array(256)
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = evaluateLutRgb(preset, i / 255)
    lutR[i] = Math.round(clamp(r, 0, 1) * 255)
    lutG[i] = Math.round(clamp(g, 0, 1) * 255)
    lutB[i] = Math.round(clamp(b, 0, 1) * 255)
  }
  const nonZeroFloor = lutR[0]! !== 0 || lutG[0]! !== 0 || lutB[0]! !== 0
  return { lutR, lutG, lutB, nonZeroFloor }
}

export function mapVoxelIndex(u: number, n: number): number {
  return Math.min(n - 1, Math.max(0, Math.floor(u * n)))
}

export function applyDisplayGamma(norm: number, gamma: number): number {
  const g = Math.max(0.05, gamma)
  return g === 1 ? norm : Math.pow(norm, g)
}

// High-contrast perceptual Glasbey palette for distinct 3D nuclear instances
const GLASBEY_PALETTE: ReadonlyArray<[number, number, number]> = [
  [31, 120, 180],
  [255, 127, 0],
  [51, 160, 44],
  [227, 26, 28],
  [106, 61, 154],
  [177, 89, 40],
  [166, 206, 227],
  [253, 191, 111],
  [178, 223, 138],
  [251, 154, 153],
  [202, 178, 214],
  [255, 255, 153],
  [0, 188, 212],
  [233, 30, 99],
  [139, 195, 74],
  [255, 193, 7],
  [156, 39, 176],
  [3, 169, 244],
  [255, 87, 34],
  [0, 150, 136],
  [103, 58, 183],
  [205, 220, 57],
  [244, 67, 54],
  [63, 81, 181],
]

export function glasbeyColorRgb(id: number): [number, number, number] {
  if (id <= 0) return [0, 0, 0]
  return GLASBEY_PALETTE[(id - 1) % GLASBEY_PALETTE.length]!
}

export function computePhysicalDzDx(
  d: Dataset,
  s: Stage,
): { dzUm: number | null; dxUm: number | null; ratio: number; calibrated: boolean } {
  const dx = effectivePixelSize(d, s)
  const dz = typeof d.pixelSizeZ === 'number' && Number.isFinite(d.pixelSizeZ) && d.pixelSizeZ > 0 ? d.pixelSizeZ : null
  if (dx && dz) {
    return {
      dzUm: dz,
      dxUm: dx,
      ratio: clamp(dz / dx, 0.25, 12),
      calibrated: true,
    }
  }
  return { dzUm: dz, dxUm: dx ?? null, ratio: 2.2, calibrated: false }
}

/**
 * Synthesize deterministic 3D connected-component nuclear labels from the primary intensity
 * volume when no external 3D segmentation label array is provided.
 */
function buildAutoLabels3D(intensity: Uint8Array, vx: number, vy: number, nz: number): Uint32Array {
  const total = vx * vy * nz
  const labels = new Uint32Array(total)
  if (total === 0) return labels

  // Otsu threshold on 8-bit intensity histogram
  const hist = new Uint32Array(256)
  for (let i = 0; i < total; i++) hist[intensity[i]!]!++
  let sumAll = 0
  for (let b = 0; b < 256; b++) sumAll += b * hist[b]!
  let sumBg = 0
  let wBg = 0
  let bestVar = -1
  let thresh = 96
  for (let t = 1; t < 255; t++) {
    wBg += hist[t]!
    if (wBg === 0) continue
    const wFg = total - wBg
    if (wFg === 0) break
    sumBg += t * hist[t]!
    const mBg = sumBg / wBg
    const mFg = (sumAll - sumBg) / wFg
    const between = wBg * wFg * (mBg - mFg) * (mBg - mFg)
    if (between > bestVar) {
      bestVar = between
      thresh = t
    }
  }
  const cut = Math.max(42, thresh)
  const xyStride = vx * vy
  const queue = new Int32Array(Math.min(total, 262144))
  let nextId = 1

  for (let i = 0; i < total; i++) {
    if (intensity[i]! < cut || labels[i]! !== 0) continue
    const curId = nextId
    let head = 0
    let tail = 0
    queue[tail++] = i
    labels[i] = curId
    const compIndices: number[] = [i]

    while (head < tail) {
      const cur = queue[head++]!
      const z = Math.floor(cur / xyStride)
      const rem = cur - z * xyStride
      const y = Math.floor(rem / vx)
      const x = rem - y * vx
      const neighbors = [
        x > 0 ? cur - 1 : -1,
        x + 1 < vx ? cur + 1 : -1,
        y > 0 ? cur - vx : -1,
        y + 1 < vy ? cur + vx : -1,
        z > 0 ? cur - xyStride : -1,
        z + 1 < nz ? cur + xyStride : -1,
      ]
      for (const ni of neighbors) {
        if (ni < 0 || labels[ni]! !== 0 || intensity[ni]! < cut) continue
        labels[ni] = curId
        compIndices.push(ni)
        if (tail < queue.length) queue[tail++] = ni
      }
    }
    if (compIndices.length < 10) {
      for (const idx of compIndices) labels[idx] = 0
    } else {
      nextId++
    }
  }
  return labels
}

/**
 * Exact ray-casting picker for clicking a 3D segmented nucleus directly on the volume canvas.
 */
export function pick3DNucleusAlongRay(params: {
  px: number
  py: number
  cw: number
  ch: number
  vx: number
  vy: number
  nz: number
  labels3d: Uint32Array
  yaw: number
  pitch: number
  zoom: number
  zScale: number
  clip: VolumeClipBounds
}): number | null {
  const { px, py, cw, ch, vx, vy, nz, labels3d, yaw, pitch, zoom, zScale, clip } = params
  if (labels3d.length !== vx * vy * nz || cw <= 0 || ch <= 0) return null

  const maxXY = Math.max(vx, vy)
  const hx = (vx / maxXY) * 0.5
  const hy = (vy / maxXY) * 0.5
  const hz = Math.min(0.6, Math.max(0.08, (nz / maxXY) * zScale * 0.5))

  const cy = Math.cos(yaw),
    sy = Math.sin(yaw)
  const cp = Math.cos(pitch),
    sp = Math.sin(pitch)
  const rx = cy,
    ry = 0,
    rz = -sy
  const ux = sy * sp,
    uy = cp,
    uz = cy * sp
  const fx = sy * cp,
    fy = -sp,
    fz = cy * cp

  const invScale = 1.45 / (Math.min(cw, ch) * zoom)
  const nx = (px - cw * 0.5) * invScale
  const ny = (py - ch * 0.5) * invScale
  const ox = nx * rx + ny * ux - fx
  const oy = nx * ry + ny * uy - fy
  const oz = nx * rz + ny * uz - fz

  let tMin = 0
  let tMax = 2.0
  const slab = (o: number, dir: number, lo: number, hi: number) => {
    if (Math.abs(dir) < 1e-6) return o >= lo && o <= hi
    let t0 = (lo - o) / dir
    let t1 = (hi - o) / dir
    if (t0 > t1) {
      const tmp = t0
      t0 = t1
      t1 = tmp
    }
    if (t0 > tMin) tMin = t0
    if (t1 < tMax) tMax = t1
    return tMin <= tMax
  }

  const xLo = -hx + 2 * hx * clip.xMin
  const xHi = -hx + 2 * hx * clip.xMax
  const yLo = -hy + 2 * hy * clip.yMin
  const yHi = -hy + 2 * hy * clip.yMax
  const zLo = -hz + 2 * hz * clip.zMin
  const zHi = -hz + 2 * hz * clip.zMax

  if (!slab(ox, fx, xLo, xHi) || !slab(oy, fy, yLo, yHi) || !slab(oz, fz, zLo, zHi)) return null

  const steps = Math.min(256, Math.max(96, Math.ceil(Math.max(vx, vy, nz) * 1.5)))
  const span = tMax - tMin
  const xyStride = vx * vy
  for (let i = 0; i < steps; i++) {
    const t = tMin + ((i + 0.5) / steps) * span
    const uCoord = (ox + t * fx + hx) / (2 * hx)
    const vCoord = (oy + t * fy + hy) / (2 * hy)
    const wCoord = (oz + t * fz + hz) / (2 * hz)
    if (uCoord < clip.xMin || uCoord > clip.xMax || vCoord < clip.yMin || vCoord > clip.yMax || wCoord < clip.zMin || wCoord > clip.zMax)
      continue
    const ix = mapVoxelIndex(uCoord, vx)
    const iy = mapVoxelIndex(vCoord, vy)
    const iz = mapVoxelIndex(wCoord, nz)
    const id = labels3d[iz * xyStride + iy * vx + ix]!
    if (id > 0) return id
  }
  return null
}

// ---------------------------------------------------------------------------
// Hardware WebGL2 3D Texture Raymarcher (sampler3D, 4 modes, clip planes, Blinn-Phong)
// ---------------------------------------------------------------------------

const GLSL_VERT = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`

const GLSL_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 vUv;
out vec4 fragColor;

uniform sampler3D uColorVol;   // RGB = composited channel color, A = scalar intensity
uniform sampler3D uLabelVol;   // RG = 16-bit instance ID, B = marker intensity, A = mask flag
uniform vec2 uRes;
uniform vec3 uHalfExt;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec3 uForward;
uniform float uInvScale;
uniform int uMode;             // 0=MIP, 1=Alpha, 2=Iso, 3=Nuclei3D
uniform int uNucleiColorMode;  // 0=Glasbey, 1=Marker
uniform float uAlphaDensity;
uniform float uIsoThresh;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
uniform int uSteps;
uniform int uSelectedId;

vec3 glasbey(int id) {
  int k = (id - 1) % 12;
  if (k == 0) return vec3(0.122, 0.471, 0.706);
  if (k == 1) return vec3(1.000, 0.498, 0.000);
  if (k == 2) return vec3(0.200, 0.627, 0.173);
  if (k == 3) return vec3(0.890, 0.102, 0.110);
  if (k == 4) return vec3(0.416, 0.239, 0.604);
  if (k == 5) return vec3(0.000, 0.737, 0.831);
  if (k == 6) return vec3(0.914, 0.118, 0.388);
  if (k == 7) return vec3(0.545, 0.765, 0.290);
  if (k == 8) return vec3(1.000, 0.757, 0.027);
  if (k == 9) return vec3(0.612, 0.153, 0.690);
  if (k == 10) return vec3(0.012, 0.663, 0.957);
  return vec3(0.000, 0.588, 0.533);
}

vec3 viridisApprox(float t) {
  float u = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.267, 0.005, 0.329);
  vec3 c1 = vec3(0.128, 0.567, 0.551);
  vec3 c2 = vec3(0.993, 0.906, 0.144);
  return u < 0.5 ? mix(c0, c1, u * 2.0) : mix(c1, c2, (u - 0.5) * 2.0);
}

int decodeId(vec4 lbl) {
  int lo = int(floor(lbl.r * 255.0 + 0.5));
  int hi = int(floor(lbl.g * 255.0 + 0.5));
  return lo + hi * 256;
}

vec3 sampleNormalScalar(vec3 uvw) {
  vec3 e = vec3(1.0 / 96.0);
  float gx = texture(uColorVol, uvw + vec3(e.x, 0.0, 0.0)).a - texture(uColorVol, uvw - vec3(e.x, 0.0, 0.0)).a;
  float gy = texture(uColorVol, uvw + vec3(0.0, e.y, 0.0)).a - texture(uColorVol, uvw - vec3(0.0, e.y, 0.0)).a;
  float gz = texture(uColorVol, uvw + vec3(0.0, 0.0, e.z)).a - texture(uColorVol, uvw - vec3(0.0, 0.0, e.z)).a;
  vec3 n = vec3(gx, gy, gz);
  float l = length(n);
  return l > 1e-4 ? -n / l : vec3(0.0, 0.0, 1.0);
}

vec3 sampleNormalLabel(vec3 uvw) {
  vec3 e = vec3(1.0 / 96.0);
  float gx = texture(uLabelVol, uvw + vec3(e.x, 0.0, 0.0)).a - texture(uLabelVol, uvw - vec3(e.x, 0.0, 0.0)).a;
  float gy = texture(uLabelVol, uvw + vec3(0.0, e.y, 0.0)).a - texture(uLabelVol, uvw - vec3(0.0, e.y, 0.0)).a;
  float gz = texture(uLabelVol, uvw + vec3(0.0, 0.0, e.z)).a - texture(uLabelVol, uvw - vec3(0.0, 0.0, e.z)).a;
  vec3 n = vec3(gx, gy, gz);
  float l = length(n);
  return l > 1e-4 ? -n / l : vec3(0.0, 0.0, 1.0);
}

vec3 blinnPhong(vec3 baseColor, vec3 N, vec3 V) {
  vec3 L = normalize(vec3(0.45, -0.55, 0.70));
  vec3 H = normalize(L + V);
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.38;
  return clamp(baseColor * (0.28 + 0.78 * diff) + vec3(spec), 0.0, 1.0);
}

void main() {
  vec2 pix = vec2(vUv.x * uRes.x, (1.0 - vUv.y) * uRes.y);
  float nx = (pix.x - uRes.x * 0.5) * uInvScale;
  float ny = (pix.y - uRes.y * 0.5) * uInvScale;

  vec3 ro = nx * uRight + ny * uUp - uForward;
  vec3 rd = uForward;

  vec3 boxMin = mix(-uHalfExt, uHalfExt, uClipMin);
  vec3 boxMax = mix(-uHalfExt, uHalfExt, uClipMax);

  vec3 invDir = 1.0 / (rd + vec3(lessThan(abs(rd), vec3(1e-6))) * 1e-6);
  vec3 t0s = (boxMin - ro) * invDir;
  vec3 t1s = (boxMax - ro) * invDir;
  vec3 tSmall = min(t0s, t1s);
  vec3 tBig = max(t0s, t1s);
  float tMin = max(0.0, max(tSmall.x, max(tSmall.y, tSmall.z)));
  float tMax = min(2.2, min(tBig.x, min(tBig.y, tBig.z)));

  vec3 bg = vec3(11.0 / 255.0, 12.0 / 255.0, 15.0 / 255.0);
  if (tMin > tMax) {
    fragColor = vec4(bg, 1.0);
    return;
  }

  float span = tMax - tMin;
  vec3 inv2H = 1.0 / (2.0 * uHalfExt);
  vec3 outRgb = bg;

  if (uMode == 0) {
    // MIP
    vec3 maxCol = vec3(0.0);
    for (int i = 0; i < 256; i++) {
      if (i >= uSteps) break;
      float t = tMin + ((float(i) + 0.5) / float(uSteps)) * span;
      vec3 uvw = (ro + t * rd + uHalfExt) * inv2H;
      vec4 samp = texture(uColorVol, uvw);
      maxCol = max(maxCol, samp.rgb);
    }
    outRgb = clamp(bg + maxCol, 0.0, 1.0);
  } else if (uMode == 1) {
    // Alpha Volume (front-to-back compositing with transfer function)
    vec3 accum = vec3(0.0);
    float trans = 1.0;
    float stepFactor = (span / float(uSteps)) * 8.0 * uAlphaDensity;
    for (int i = 0; i < 256; i++) {
      if (i >= uSteps || trans < 0.02) break;
      float t = tMin + ((float(i) + 0.5) / float(uSteps)) * span;
      vec3 uvw = (ro + t * rd + uHalfExt) * inv2H;
      vec4 samp = texture(uColorVol, uvw);
      float a = clamp(pow(samp.a, 1.25) * stepFactor, 0.0, 0.95);
      accum += trans * samp.rgb * a;
      trans *= (1.0 - a);
    }
    outRgb = clamp(accum + trans * bg, 0.0, 1.0);
  } else if (uMode == 2) {
    // Iso-Surface with Blinn-Phong shading
    vec3 V = normalize(-rd);
    for (int i = 0; i < 256; i++) {
      if (i >= uSteps) break;
      float t = tMin + ((float(i) + 0.5) / float(uSteps)) * span;
      vec3 uvw = (ro + t * rd + uHalfExt) * inv2H;
      vec4 samp = texture(uColorVol, uvw);
      if (samp.a >= uIsoThresh) {
        vec3 N = sampleNormalScalar(uvw);
        vec3 base = max(samp.rgb, vec3(0.2, 0.65, 0.85));
        outRgb = blinnPhong(base, N, V);
        break;
      }
    }
  } else {
    // 3D Segmented Nuclei (Glasbey ID or continuous marker + selectedId highlight)
    vec3 V = normalize(-rd);
    for (int i = 0; i < 256; i++) {
      if (i >= uSteps) break;
      float t = tMin + ((float(i) + 0.5) / float(uSteps)) * span;
      vec3 uvw = (ro + t * rd + uHalfExt) * inv2H;
      vec4 lbl = texture(uLabelVol, uvw);
      int id = decodeId(lbl);
      if (id > 0) {
        vec3 N = sampleNormalLabel(uvw);
        vec3 base = uNucleiColorMode == 0 ? glasbey(id) : viridisApprox(lbl.b);
        vec3 shaded = blinnPhong(base, N, V);
        if (uSelectedId > 0 && id == uSelectedId) {
          float rim = pow(1.0 - max(dot(N, V), 0.0), 2.0);
          shaded = mix(shaded, vec3(1.0, 1.0, 1.0), 0.38 + 0.55 * rim);
        }
        outRgb = shaded;
        break;
      }
    }
  }

  fragColor = vec4(outRgb, 1.0);
}
`

interface VolumeGpuRaymarcher {
  readonly kind: 'webgpu' | 'webgl2'
  canvas: HTMLCanvasElement
  uploadVolumes: (
    vx: number,
    vy: number,
    nz: number,
    colorRgba: Uint8Array,
    labelRgba: Uint8Array,
  ) => void
  render: (params: {
    cw: number
    ch: number
    hx: number
    hy: number
    hz: number
    rx: number
    ry: number
    rz: number
    ux: number
    uy: number
    uz: number
    fx: number
    fy: number
    fz: number
    invScale: number
    mode: VolumeRenderMode
    nucleiColorMode: Nuclei3dColorMode
    alphaDensity: number
    isoThresh: number
    clip: VolumeClipBounds
    steps: number
    selectedId: number
  }) => void
  dispose: () => void
}

const WGSL_RAYMARCH = `
struct Uniforms {
  res_invScale_mode : vec4<f32>,
  halfExt_alpha     : vec4<f32>,
  right_iso         : vec4<f32>,
  up_steps          : vec4<f32>,
  fwd_selId         : vec4<f32>,
  clipMin_ncMode    : vec4<f32>,
  clipMax_pad       : vec4<f32>,
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var sampLin : sampler;
@group(0) @binding(2) var sampNear : sampler;
@group(0) @binding(3) var colorVol : texture_3d<f32>;
@group(0) @binding(4) var labelVol : texture_3d<f32>;

struct VsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = positions[vid];
  var out : VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
  return out;
}

fn glasbey(id : i32) -> vec3<f32> {
  let k = (id - 1) % 12;
  switch (k) {
    case 0: { return vec3<f32>(0.122, 0.471, 0.706); }
    case 1: { return vec3<f32>(1.000, 0.498, 0.000); }
    case 2: { return vec3<f32>(0.200, 0.627, 0.173); }
    case 3: { return vec3<f32>(0.890, 0.102, 0.110); }
    case 4: { return vec3<f32>(0.416, 0.239, 0.604); }
    case 5: { return vec3<f32>(0.000, 0.737, 0.831); }
    case 6: { return vec3<f32>(0.914, 0.118, 0.388); }
    case 7: { return vec3<f32>(0.545, 0.765, 0.290); }
    case 8: { return vec3<f32>(1.000, 0.757, 0.027); }
    case 9: { return vec3<f32>(0.612, 0.153, 0.690); }
    case 10: { return vec3<f32>(0.012, 0.663, 0.957); }
    default: { return vec3<f32>(0.000, 0.588, 0.533); }
  }
}

fn viridisApprox(t : f32) -> vec3<f32> {
  let s = clamp(t, 0.0, 1.0);
  let c0 = vec3<f32>(0.267, 0.005, 0.329);
  let c1 = vec3<f32>(0.128, 0.567, 0.551);
  let c2 = vec3<f32>(0.993, 0.906, 0.144);
  if (s < 0.5) { return mix(c0, c1, s * 2.0); }
  return mix(c1, c2, (s - 0.5) * 2.0);
}

fn blinnPhong(baseColor : vec3<f32>, N : vec3<f32>, V : vec3<f32>) -> vec3<f32> {
  let L = normalize(vec3<f32>(0.45, -0.55, 0.70));
  let H = normalize(L + V);
  let diff = max(dot(N, L), 0.0);
  let spec = pow(max(dot(N, H), 0.0), 28.0) * 0.38;
  return clamp(baseColor * (0.28 + 0.78 * diff) + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in : VsOut) -> @location(0) vec4<f32> {
  let res = u.res_invScale_mode.xy;
  let invScale = u.res_invScale_mode.z;
  let mode = i32(u.res_invScale_mode.w + 0.5);
  let halfExt = u.halfExt_alpha.xyz;
  let alphaDensity = u.halfExt_alpha.w;
  let rightV = u.right_iso.xyz;
  let isoThresh = u.right_iso.w;
  let upV = u.up_steps.xyz;
  let steps = i32(u.up_steps.w + 0.5);
  let fwdV = u.fwd_selId.xyz;
  let selId = i32(u.fwd_selId.w + 0.5);
  let clipMin = u.clipMin_ncMode.xyz;
  let ncMode = i32(u.clipMin_ncMode.w + 0.5);
  let clipMax = u.clipMax_pad.xyz;

  let pix = vec2<f32>(in.uv.x * res.x, (1.0 - in.uv.y) * res.y);
  let nx = (pix.x - res.x * 0.5) * invScale;
  let ny = (pix.y - res.y * 0.5) * invScale;
  let ro = nx * rightV + ny * upV - fwdV;
  let rd = fwdV;

  let boxMin = mix(-halfExt, halfExt, clipMin);
  let boxMax = mix(-halfExt, halfExt, clipMax);
  let safeRd = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
  let invDir = 1.0 / safeRd;
  let t0s = (boxMin - ro) * invDir;
  let t1s = (boxMax - ro) * invDir;
  let tSmall = min(t0s, t1s);
  let tBig = max(t0s, t1s);
  let tMin = max(0.0, max(tSmall.x, max(tSmall.y, tSmall.z)));
  let tMax = min(2.2, min(tBig.x, min(tBig.y, tBig.z)));

  let bg = vec3<f32>(11.0 / 255.0, 12.0 / 255.0, 15.0 / 255.0);
  if (tMin > tMax) { return vec4<f32>(bg, 1.0); }

  let span = tMax - tMin;
  let inv2H = 1.0 / (2.0 * halfExt);
  var outRgb = bg;
  let eps = 1.0 / 96.0;

  if (mode == 0) {
    var maxCol = vec3<f32>(0.0);
    for (var i : i32 = 0; i < 256; i = i + 1) {
      if (i >= steps) { break; }
      let t = tMin + ((f32(i) + 0.5) / f32(steps)) * span;
      let uvw = (ro + t * rd + halfExt) * inv2H;
      let samp = textureSampleLevel(colorVol, sampLin, uvw, 0.0);
      maxCol = max(maxCol, samp.rgb);
    }
    outRgb = clamp(bg + maxCol, vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (mode == 1) {
    var accum = vec3<f32>(0.0);
    var trans = 1.0;
    let stepFactor = (span / f32(steps)) * 8.0 * alphaDensity;
    for (var i : i32 = 0; i < 256; i = i + 1) {
      if (i >= steps || trans < 0.02) { break; }
      let t = tMin + ((f32(i) + 0.5) / f32(steps)) * span;
      let uvw = (ro + t * rd + halfExt) * inv2H;
      let samp = textureSampleLevel(colorVol, sampLin, uvw, 0.0);
      let a = clamp(pow(samp.a, 1.25) * stepFactor, 0.0, 0.95);
      accum = accum + trans * samp.rgb * a;
      trans = trans * (1.0 - a);
    }
    outRgb = clamp(accum + trans * bg, vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (mode == 2) {
    let V = normalize(-rd);
    for (var i : i32 = 0; i < 256; i = i + 1) {
      if (i >= steps) { break; }
      let t = tMin + ((f32(i) + 0.5) / f32(steps)) * span;
      let uvw = (ro + t * rd + halfExt) * inv2H;
      let samp = textureSampleLevel(colorVol, sampLin, uvw, 0.0);
      if (samp.a >= isoThresh) {
        let gx = textureSampleLevel(colorVol, sampLin, uvw + vec3<f32>(eps, 0.0, 0.0), 0.0).a -
                 textureSampleLevel(colorVol, sampLin, uvw - vec3<f32>(eps, 0.0, 0.0), 0.0).a;
        let gy = textureSampleLevel(colorVol, sampLin, uvw + vec3<f32>(0.0, eps, 0.0), 0.0).a -
                 textureSampleLevel(colorVol, sampLin, uvw - vec3<f32>(0.0, eps, 0.0), 0.0).a;
        let gz = textureSampleLevel(colorVol, sampLin, uvw + vec3<f32>(0.0, 0.0, eps), 0.0).a -
                 textureSampleLevel(colorVol, sampLin, uvw - vec3<f32>(0.0, 0.0, eps), 0.0).a;
        let grad = vec3<f32>(gx, gy, gz);
        let N = select(vec3<f32>(0.0, 0.0, 1.0), -normalize(grad), length(grad) > 1e-4);
        let base = max(samp.rgb, vec3<f32>(0.2, 0.65, 0.85));
        outRgb = blinnPhong(base, N, V);
        break;
      }
    }
  } else {
    let V = normalize(-rd);
    for (var i : i32 = 0; i < 256; i = i + 1) {
      if (i >= steps) { break; }
      let t = tMin + ((f32(i) + 0.5) / f32(steps)) * span;
      let uvw = (ro + t * rd + halfExt) * inv2H;
      let lbl = textureSampleLevel(labelVol, sampNear, uvw, 0.0);
      let id = i32(floor(lbl.r * 255.0 + 0.5)) + i32(floor(lbl.g * 255.0 + 0.5)) * 256;
      if (id > 0) {
        let gx = textureSampleLevel(labelVol, sampNear, uvw + vec3<f32>(eps, 0.0, 0.0), 0.0).a -
                 textureSampleLevel(labelVol, sampNear, uvw - vec3<f32>(eps, 0.0, 0.0), 0.0).a;
        let gy = textureSampleLevel(labelVol, sampNear, uvw + vec3<f32>(0.0, eps, 0.0), 0.0).a -
                 textureSampleLevel(labelVol, sampNear, uvw - vec3<f32>(0.0, eps, 0.0), 0.0).a;
        let gz = textureSampleLevel(labelVol, sampNear, uvw + vec3<f32>(0.0, 0.0, eps), 0.0).a -
                 textureSampleLevel(labelVol, sampNear, uvw - vec3<f32>(0.0, 0.0, eps), 0.0).a;
        let grad = vec3<f32>(gx, gy, gz);
        let N = select(vec3<f32>(0.0, 0.0, 1.0), -normalize(grad), length(grad) > 1e-4);
        let base = select(viridisApprox(lbl.b), glasbey(id), ncMode == 0);
        var shaded = blinnPhong(base, N, V);
        if (selId > 0 && id == selId) {
          let rim = pow(1.0 - max(dot(N, V), 0.0), 2.0);
          shaded = mix(shaded, vec3<f32>(1.0), 0.38 + 0.55 * rim);
        }
        outRgb = shaded;
        break;
      }
    }
  }
  return vec4<f32>(outRgb, 1.0);
}
`

async function createWebGpuRaymarcher(): Promise<VolumeGpuRaymarcher | null> {
  if (typeof document === 'undefined' || typeof navigator === 'undefined') return null
  const gpuApi = navigator.gpu
  if (!gpuApi?.requestAdapter) return null
  try {
    const adapter = await gpuApi.requestAdapter()
    if (!adapter) return null
    const device = await adapter.requestDevice()
    const canvas = document.createElement('canvas')
    canvas.width = 256
    canvas.height = 256
    const ctx = canvas.getContext('webgpu')
    if (!ctx) {
      device.destroy()
      return null
    }
    const format: GPUTextureFormat = gpuApi.getPreferredCanvasFormat?.() ?? 'bgra8unorm'
    ctx.configure({ device, format, alphaMode: 'opaque' })

    const module = device.createShaderModule({ code: WGSL_RAYMARCH })
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    })
    // 7 vec4<f32> = 112 bytes (UNIFORM | COPY_DST = 0x40 | 0x08 = 0x48)
    const uniformBuf = device.createBuffer({ size: 112, usage: 0x48 })
    const sampLin = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })
    const sampNear = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' })

    let colorTex: GPUTexture | null = null
    let labelTex: GPUTexture | null = null
    let bindGroup: GPUBindGroup | null = null
    const uniformData = new Float32Array(28)

    const rebuildTextures = (vx: number, vy: number, nz: number, colorRgba: Uint8Array, labelRgba: Uint8Array) => {
      colorTex?.destroy()
      labelTex?.destroy()
      // TEXTURE_BINDING | COPY_DST = 0x04 | 0x02 = 0x06
      colorTex = device.createTexture({
        size: [vx, vy, nz],
        dimension: '3d',
        format: 'rgba8unorm',
        usage: 0x06,
      })
      labelTex = device.createTexture({
        size: [vx, vy, nz],
        dimension: '3d',
        format: 'rgba8unorm',
        usage: 0x06,
      })
      device.queue.writeTexture(
        { texture: colorTex },
        colorRgba as unknown as GPUAllowSharedBufferSource,
        { bytesPerRow: vx * 4, rowsPerImage: vy },
        [vx, vy, nz],
      )
      device.queue.writeTexture(
        { texture: labelTex },
        labelRgba as unknown as GPUAllowSharedBufferSource,
        { bytesPerRow: vx * 4, rowsPerImage: vy },
        [vx, vy, nz],
      )
      bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: sampLin },
          { binding: 2, resource: sampNear },
          { binding: 3, resource: colorTex.createView() },
          { binding: 4, resource: labelTex.createView() },
        ],
      })
    }

    return {
      kind: 'webgpu',
      canvas,
      uploadVolumes: rebuildTextures,
      render(p) {
        if (!bindGroup) return
        if (canvas.width !== p.cw || canvas.height !== p.ch) {
          canvas.width = p.cw
          canvas.height = p.ch
          ctx.configure({ device, format, alphaMode: 'opaque' })
        }
        const modeIdx = p.mode === 'mip' ? 0 : p.mode === 'alpha' ? 1 : p.mode === 'isosurface' ? 2 : 3
        uniformData[0] = p.cw
        uniformData[1] = p.ch
        uniformData[2] = p.invScale
        uniformData[3] = modeIdx
        uniformData[4] = p.hx
        uniformData[5] = p.hy
        uniformData[6] = p.hz
        uniformData[7] = p.alphaDensity
        uniformData[8] = p.rx
        uniformData[9] = p.ry
        uniformData[10] = p.rz
        uniformData[11] = p.isoThresh
        uniformData[12] = p.ux
        uniformData[13] = p.uy
        uniformData[14] = p.uz
        uniformData[15] = p.steps
        uniformData[16] = p.fx
        uniformData[17] = p.fy
        uniformData[18] = p.fz
        uniformData[19] = p.selectedId
        uniformData[20] = p.clip.xMin
        uniformData[21] = p.clip.yMin
        uniformData[22] = p.clip.zMin
        uniformData[23] = p.nucleiColorMode === 'glasbey' ? 0 : 1
        uniformData[24] = p.clip.xMax
        uniformData[25] = p.clip.yMax
        uniformData[26] = p.clip.zMax
        uniformData[27] = 0
        device.queue.writeBuffer(uniformBuf, 0, uniformData)
        const enc = device.createCommandEncoder()
        const pass = enc.beginRenderPass({
          colorAttachments: [
            {
              view: ctx.getCurrentTexture().createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 11 / 255, g: 12 / 255, b: 15 / 255, a: 1 },
            },
          ],
        })
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, bindGroup)
        pass.draw(3)
        pass.end()
        device.queue.submit([enc.finish()])
      },
      dispose() {
        colorTex?.destroy()
        labelTex?.destroy()
        uniformBuf.destroy()
        device.destroy()
      },
    }
  } catch {
    return null
  }
}

function createWebGl2Raymarcher(): VolumeGpuRaymarcher | null {
  if (typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 256
  let gl: WebGL2RenderingContext | null = null
  try {
    gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true })
  } catch {
    return null
  }
  if (!gl) return null

  const compile = (type: number, src: string) => {
    const sh = gl!.createShader(type)
    if (!sh) return null
    gl!.shaderSource(sh, src)
    gl!.compileShader(sh)
    if (!gl!.getShaderParameter(sh, gl!.COMPILE_STATUS)) {
      gl!.deleteShader(sh)
      return null
    }
    return sh
  }

  const vs = compile(gl.VERTEX_SHADER, GLSL_VERT)
  const fs = compile(gl.FRAGMENT_SHADER, GLSL_FRAG)
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs)
    if (fs) gl.deleteShader(fs)
    return null
  }
  const prog = gl.createProgram()
  if (!prog) return null
  gl.attachShader(prog, vs)
  gl.attachShader(prog, fs)
  gl.linkProgram(prog)
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog)
    return null
  }

  const vao = gl.createVertexArray()
  const colorTex = gl.createTexture()
  const labelTex = gl.createTexture()
  if (!vao || !colorTex || !labelTex) {
    gl.deleteProgram(prog)
    return null
  }

  const loc = (name: string) => gl!.getUniformLocation(prog, name)
  const uniforms = {
    uColorVol: loc('uColorVol'),
    uLabelVol: loc('uLabelVol'),
    uRes: loc('uRes'),
    uHalfExt: loc('uHalfExt'),
    uRight: loc('uRight'),
    uUp: loc('uUp'),
    uForward: loc('uForward'),
    uInvScale: loc('uInvScale'),
    uMode: loc('uMode'),
    uNucleiColorMode: loc('uNucleiColorMode'),
    uAlphaDensity: loc('uAlphaDensity'),
    uIsoThresh: loc('uIsoThresh'),
    uClipMin: loc('uClipMin'),
    uClipMax: loc('uClipMax'),
    uSteps: loc('uSteps'),
    uSelectedId: loc('uSelectedId'),
  }

  return {
    kind: 'webgl2',
    canvas,
    uploadVolumes(vx, vy, nz, colorRgba, labelRgba) {
      gl!.pixelStorei(gl!.UNPACK_ALIGNMENT, 1)

      gl!.activeTexture(gl!.TEXTURE0)
      gl!.bindTexture(gl!.TEXTURE_3D, colorTex)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MIN_FILTER, gl!.LINEAR)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MAG_FILTER, gl!.LINEAR)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_R, gl!.CLAMP_TO_EDGE)
      gl!.texImage3D(gl!.TEXTURE_3D, 0, gl!.RGBA8, vx, vy, nz, 0, gl!.RGBA, gl!.UNSIGNED_BYTE, colorRgba)

      gl!.activeTexture(gl!.TEXTURE1)
      gl!.bindTexture(gl!.TEXTURE_3D, labelTex)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MIN_FILTER, gl!.NEAREST)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MAG_FILTER, gl!.NEAREST)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE)
      gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_R, gl!.CLAMP_TO_EDGE)
      gl!.texImage3D(gl!.TEXTURE_3D, 0, gl!.RGBA8, vx, vy, nz, 0, gl!.RGBA, gl!.UNSIGNED_BYTE, labelRgba)
    },
    render(p) {
      if (canvas.width !== p.cw) canvas.width = p.cw
      if (canvas.height !== p.ch) canvas.height = p.ch
      gl!.viewport(0, 0, p.cw, p.ch)
      gl!.useProgram(prog)
      gl!.bindVertexArray(vao)
      gl!.activeTexture(gl!.TEXTURE0)
      gl!.bindTexture(gl!.TEXTURE_3D, colorTex)
      gl!.uniform1i(uniforms.uColorVol, 0)
      gl!.activeTexture(gl!.TEXTURE1)
      gl!.bindTexture(gl!.TEXTURE_3D, labelTex)
      gl!.uniform1i(uniforms.uLabelVol, 1)

      const modeIdx = p.mode === 'mip' ? 0 : p.mode === 'alpha' ? 1 : p.mode === 'isosurface' ? 2 : 3
      gl!.uniform2f(uniforms.uRes, p.cw, p.ch)
      gl!.uniform3f(uniforms.uHalfExt, p.hx, p.hy, p.hz)
      gl!.uniform3f(uniforms.uRight, p.rx, p.ry, p.rz)
      gl!.uniform3f(uniforms.uUp, p.ux, p.uy, p.uz)
      gl!.uniform3f(uniforms.uForward, p.fx, p.fy, p.fz)
      gl!.uniform1f(uniforms.uInvScale, p.invScale)
      gl!.uniform1i(uniforms.uMode, modeIdx)
      gl!.uniform1i(uniforms.uNucleiColorMode, p.nucleiColorMode === 'glasbey' ? 0 : 1)
      gl!.uniform1f(uniforms.uAlphaDensity, p.alphaDensity)
      gl!.uniform1f(uniforms.uIsoThresh, p.isoThresh)
      gl!.uniform3f(uniforms.uClipMin, p.clip.xMin, p.clip.yMin, p.clip.zMin)
      gl!.uniform3f(uniforms.uClipMax, p.clip.xMax, p.clip.yMax, p.clip.zMax)
      gl!.uniform1i(uniforms.uSteps, p.steps)
      gl!.uniform1i(uniforms.uSelectedId, p.selectedId)
      gl!.drawArrays(gl!.TRIANGLES, 0, 3)
    },
    dispose() {
      gl!.deleteTexture(colorTex)
      gl!.deleteTexture(labelTex)
      gl!.deleteVertexArray(vao)
      gl!.deleteProgram(prog)
    },
  }
}

// ---------------------------------------------------------------------------
// Volume3D Component
// ---------------------------------------------------------------------------

/**
 * Hardware-accelerated WebGPU / WebGL2 3D Volume Raymarcher with deterministic Canvas2D fallback.
 * Supports MIP, Alpha Volume, Blinn-Phong Iso-Surface, and 3D Segmented Nuclei (Glasbey / Marker),
 * live X/Y/Z clipping planes, physical dz/dx aspect ratio readout, click-to-select 3D nuclei,
 * and 1-click 360° turntable movie export.
 */
export interface Volume3dOctreeState {
  readonly cache: Octree3dBrickCache
  readonly levels: readonly OctreeLevelSpec[]
  readonly voxelUm: readonly [number, number, number]
  readonly stats: Octree3dBrickCacheStats
  readonly backendMode: 'webgpu-octree' | 'cpu-fallback'
}

export interface ObliqueMprControlState {
  orientation: CanonicalMprOrientation
  tiltDeg: number
  rollDeg: number
  offsetFrac: number
  slabThicknessUm: number
  slabMode: ObliqueSlabMode
}

/**
 * Populate a bounded-VRAM `Octree3dBrickCache` from resampled 3D volume scalar voxels
 * with automatic empty-space skipping and graceful CPU mirror fallback when `navigator.gpu` is absent.
 */
export function createVolume3dOctreeController(params: {
  vx: number
  vy: number
  nz: number
  scalar: Uint8Array | Float32Array
  voxelUm: readonly [number, number, number]
  maxVramBytes?: number
}): Volume3dOctreeState {
  const { vx, vy, nz, scalar, voxelUm } = params
  const maxDim = Math.max(vx, vy, nz)
  const brickSize = maxDim <= 64 ? 16 : maxDim <= 256 ? 32 : 64
  const levels = buildOctreeLevelSpecs({
    dims: [Math.max(1, vx), Math.max(1, vy), Math.max(1, nz)],
    voxelUm,
    brickSize,
  })
  const cache = new Octree3dBrickCache({
    brickSize,
    dtype: 'f32',
    maxVramBytes: params.maxVramBytes ?? 64 * 1024 * 1024,
    keepCpuMirror: true,
    skipEmptyBricks: true,
    emptyThreshold: 0.001,
  })

  const level0 = levels[0]!
  const [gx, gy, gz] = level0.brickGrid
  const bVoxels = brickSize * brickSize * brickSize
  const xyStride = vx * vy
  const isU8 = scalar instanceof Uint8Array

  for (let bz = 0; bz < gz; bz++) {
    for (let by = 0; by < gy; by++) {
      for (let bx = 0; bx < gx; bx++) {
        const brick = new Float32Array(bVoxels)
        const z0 = bz * brickSize
        const y0 = by * brickSize
        const x0 = bx * brickSize
        const zEnd = Math.min(nz, z0 + brickSize)
        const yEnd = Math.min(vy, y0 + brickSize)
        const xEnd = Math.min(vx, x0 + brickSize)
        for (let z = z0; z < zEnd; z++) {
          const lz = z - z0
          const srcZ = z * xyStride
          const dstZ = lz * brickSize * brickSize
          for (let y = y0; y < yEnd; y++) {
            const ly = y - y0
            const srcRow = srcZ + y * vx
            const dstRow = dstZ + ly * brickSize
            for (let x = x0; x < xEnd; x++) {
              const raw = scalar[srcRow + x]!
              brick[dstRow + (x - x0)] = isU8 ? raw / 255 : raw
            }
          }
        }
        cache.put({ level: 0, channel: 0, bx, by, bz }, brick, { pinned: gx * gy * gz <= 8 })
      }
    }
  }

  const hasWebGpu = typeof navigator !== 'undefined' && Boolean((navigator as { gpu?: unknown }).gpu)
  return {
    cache,
    levels,
    voxelUm,
    stats: cache.getStats(),
    backendMode: hasWebGpu ? 'webgpu-octree' : 'cpu-fallback',
  }
}

/**
 * Construct an `ObliqueMprPlane` and sample an arbitrary oblique slice (or thick MIP/MinIP/Mean slab)
 * directly from the `Octree3dBrickCache` — works identically in headless / non-WebGPU environments.
 */
export function sampleVolume3dObliqueSlice(
  octree: Volume3dOctreeState,
  ctrl: ObliqueMprControlState,
  sliceWidth = 144,
  sliceHeight = 144,
): { plane: ObliqueMprPlane; slice: ObliqueSliceResult } {
  const level0 = octree.levels[0]!
  const [vx, vy, nz] = level0.dims
  const [dx, dy, dz] = octree.voxelUm
  const physX = vx * dx
  const physY = vy * dy
  const physZ = nz * dz
  const baseOrigin: [number, number, number] = [physX * 0.5, physY * 0.5, physZ * 0.5]
  const pixelSpacingUm = Math.max(dx, dy, dz) * Math.max(vx, vy, nz) / Math.max(32, Math.min(sliceWidth, sliceHeight))

  const basePlane = ObliqueMprPlane.preset(ctrl.orientation, baseOrigin, octree.voxelUm, {
    pixelSpacingUm,
    slabThicknessUm: Math.max(0, ctrl.slabThicknessUm),
    slabMode: ctrl.slabMode,
  })

  // Apply arbitrary oblique tilt (around plane U axis) and roll (around plane V axis)
  const tiltRad = (ctrl.tiltDeg * Math.PI) / 180
  const rollRad = (ctrl.rollDeg * Math.PI) / 180
  const n0 = basePlane.normal
  const u0 = basePlane.axisU
  const v0 = basePlane.axisV

  const ct = Math.cos(tiltRad),
    st = Math.sin(tiltRad)
  const n1: [number, number, number] = [
    n0[0] * ct + v0[0] * st,
    n0[1] * ct + v0[1] * st,
    n0[2] * ct + v0[2] * st,
  ]
  const cr = Math.cos(rollRad),
    sr = Math.sin(rollRad)
  const n2: [number, number, number] = [
    n1[0] * cr + u0[0] * sr,
    n1[1] * cr + u0[1] * sr,
    n1[2] * cr + u0[2] * sr,
  ]
  const nLen = Math.hypot(n2[0], n2[1], n2[2]) || 1
  const normal: [number, number, number] = [n2[0] / nLen, n2[1] / nLen, n2[2] / nLen]

  const halfDiag = 0.5 * Math.hypot(physX, physY, physZ)
  const offsetUm = clamp(ctrl.offsetFrac, -0.5, 0.5) * halfDiag
  const originUm: [number, number, number] = [
    baseOrigin[0] + normal[0] * offsetUm,
    baseOrigin[1] + normal[1] * offsetUm,
    baseOrigin[2] + normal[2] * offsetUm,
  ]

  const plane = ObliqueMprPlane.fromNormal(originUm, normal, octree.voxelUm, {
    pixelSpacingUm,
    slabThicknessUm: Math.max(0, ctrl.slabThicknessUm),
    slabMode: ctrl.slabMode,
    interpolation: 'trilinear',
  })

  const slice = sampleObliqueSliceCpu(
    {
      kind: 'octree',
      cache: octree.cache,
      levels: octree.levels,
      channel: 0,
      baseLevel: 0,
    },
    plane,
    sliceWidth,
    sliceHeight,
  )
  return { plane, slice }
}

export function Volume3D({
  d,
  s,
  onClose,
  labels3d,
  selectedId = null,
  onSelectId,
}: Volume3DProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const gpuRef = useRef<VolumeGpuRaymarcher | null>(null)
  const activePointers = useRef<Map<number, { x: number; y: number }>>(new Map())
  const pinchDist = useRef<number | null>(null)
  const downClient = useRef<{ x: number; y: number } | null>(null)
  const lastPtr = useRef<{ x: number; y: number } | null>(null)

  const physDzDx = useMemo(() => computePhysicalDzDx(d, s), [d, s])

  const [backend, setBackend] = useState<VolumeBackendKind>('canvas2d')
  const [gpuEpoch, setGpuEpoch] = useState(0)
  const [mode, setMode] = useState<VolumeRenderMode>('mip')
  const [nucleiColorMode, setNucleiColorMode] = useState<Nuclei3dColorMode>('glasbey')
  const [alphaDensity, setAlphaDensity] = useState(0.55)
  const [isoThresh, setIsoThresh] = useState(0.38)
  const [yaw, setYaw] = useState(0.55)
  const [pitch, setPitch] = useState(0.42)
  const [zoom, setZoom] = useState(1.0)
  const [zScale, setZScale] = useState(() => physDzDx.ratio)
  const [clipOpen, setClipOpen] = useState(false)
  const [obliqueOpen, setObliqueOpen] = useState(false)
  const [obliqueCtrl, setObliqueCtrl] = useState<ObliqueMprControlState>({
    orientation: 'axial',
    tiltDeg: 0,
    rollDeg: 0,
    offsetFrac: 0,
    slabThicknessUm: 0,
    slabMode: 'slice',
  })
  const obliqueCanvasRef = useRef<HTMLCanvasElement>(null)
  const [clip, setClip] = useState<VolumeClipBounds>({
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    zMin: 0,
    zMax: 1,
  })
  const [spinning, setSpinning] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [exportProgress, setExportProgress] = useState(0)
  const [boxSize, setBoxSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })

  // Initialize hardware 3D raymarcher: WebGPU WGSL first -> WebGL2 sampler3D -> Canvas2D fallback
  useEffect(() => {
    let active = true
    let glFallback: VolumeGpuRaymarcher | null = createWebGl2Raymarcher()
    gpuRef.current = glFallback
    setBackend(glFallback ? 'webgl2' : 'canvas2d')
    if (glFallback) setGpuEpoch((e) => e + 1)

    void createWebGpuRaymarcher().then((webgpuRay) => {
      if (!active) {
        webgpuRay?.dispose()
        return
      }
      if (webgpuRay) {
        glFallback?.dispose()
        glFallback = null
        gpuRef.current = webgpuRay
        setBackend('webgpu')
        setGpuEpoch((e) => e + 1)
      }
    })

    return () => {
      active = false
      gpuRef.current?.dispose()
      gpuRef.current = null
    }
  }, [])

  // Observe canvas container size
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const updateSize = () => {
      const w = canvas.clientWidth
      const h = canvas.clientHeight
      if (w > 0 && h > 0) {
        setBoxSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }))
      }
    }
    updateSize()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(updateSize)
    ro.observe(canvas)
    return () => ro.disconnect()
  }, [])

  // Non-passive wheel zoom
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      e.stopPropagation()
      setZoom((z) => clamp(z * Math.exp(-e.deltaY * 0.0015), 0.4, 3.5))
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })
    return () => canvas.removeEventListener('wheel', onWheel)
  }, [])

  // Downsample raw volume cleanly (higher cap when hardware GPU active)
  const rawVolume = useMemo(() => {
    const srcNz = d.planes.length
    const maxDim = backend === 'canvas2d' ? 160 : 224
    const scale = Math.min(1, maxDim / Math.max(d.width, d.height))
    const vx = Math.max(1, Math.round(d.width * scale))
    const vy = Math.max(1, Math.round(d.height * scale))
    const vz = Math.max(1, Math.min(srcNz, backend === 'canvas2d' ? 128 : 192))
    const nCh = d.names.length
    const rawChannels = Array.from({ length: nCh }, (_, ch) => {
      const out = new Float32Array(vx * vy * vz)
      for (let z = 0; z < vz; z++) {
        const sz = vz === srcNz ? z : Math.min(srcNz - 1, Math.floor(((z + 0.5) * srcNz) / vz))
        const src = d.planes[sz]?.[ch]
        if (!src) continue
        const zOff = z * vx * vy
        for (let y = 0; y < vy; y++) {
          const sy = Math.min(d.height - 1, Math.floor(((y + 0.5) * d.height) / vy))
          const sRow = sy * d.width
          const dRow = zOff + y * vx
          for (let x = 0; x < vx; x++) {
            const sx = Math.min(d.width - 1, Math.floor(((x + 0.5) * d.width) / vx))
            out[dRow + x] = src[sRow + sx]!
          }
        }
      }
      return out
    })
    return { vx, vy, nz: vz, rawChannels }
  }, [d.planes, d.width, d.height, d.names.length, backend])

  // Apply per-channel B&C, gamma, LUTs + pack 3D GPU RGBA volume & 3D label volume
  const volume = useMemo(() => {
    const { vx, vy, nz, rawChannels } = rawVolume
    const total = vx * vy * nz
    const visible = s.channels
      .map((cfg, ch) => ({ cfg, ch }))
      .filter(({ cfg, ch }) => cfg.visible && rawChannels[ch])

    const channels = visible.map(({ cfg, ch }) => {
      const src = rawChannels[ch]!
      const data = new Uint8Array(total)
      const invRange = 1 / Math.max(1e-6, cfg.max - cfg.min)
      const gamma = Math.max(0.05, cfg.gamma)
      for (let i = 0; i < total; i++) {
        const norm = clamp((src[i]! - cfg.min) * invRange, 0, 1)
        const adj = applyDisplayGamma(norm, gamma)
        data[i] = Math.round(adj * 255)
      }
      const { lutR, lutG, lutB, nonZeroFloor } = buildVolumeLut(cfg.lut)
      const isInverted = resolveLutName(cfg.lut) === 'grays-inverted'
      return { data, lutR, lutG, lutB, nonZeroFloor, isInverted }
    })

    // Composite RGBA8 3D volume texture for hardware raymarcher + scalar intensity for iso/auto-nuclei
    const colorRgba = new Uint8Array(total * 4)
    const scalar = new Uint8Array(total)
    const markerChan = channels[Math.min(1, Math.max(0, channels.length - 1))]?.data ?? channels[0]?.data
    for (let i = 0; i < total; i++) {
      let r = 0,
        g = 0,
        b = 0,
        maxV = 0
      for (let c = 0; c < channels.length; c++) {
        const chObj = channels[c]!
        const v = chObj.data[i]!
        if (v > maxV) maxV = v
        if (v === 0 && (!chObj.nonZeroFloor || chObj.isInverted)) continue
        r += chObj.lutR[v]!
        g += chObj.lutG[v]!
        b += chObj.lutB[v]!
      }
      const off = i * 4
      colorRgba[off] = r > 255 ? 255 : r
      colorRgba[off + 1] = g > 255 ? 255 : g
      colorRgba[off + 2] = b > 255 ? 255 : b
      colorRgba[off + 3] = maxV
      scalar[i] = maxV
    }

    // Resample provided labels3d (3D or 2D slice extruded) or build deterministic 3D nuclei labels on demand
    let resampledLabels: Uint32Array
    if (labels3d && labels3d.length === d.width * d.height * d.planes.length) {
      resampledLabels = new Uint32Array(total)
      const srcXy = d.width * d.height
      for (let z = 0; z < nz; z++) {
        const sz = Math.min(d.planes.length - 1, Math.floor(((z + 0.5) * d.planes.length) / nz))
        for (let y = 0; y < vy; y++) {
          const sy = Math.min(d.height - 1, Math.floor(((y + 0.5) * d.height) / vy))
          for (let x = 0; x < vx; x++) {
            const sx = Math.min(d.width - 1, Math.floor(((x + 0.5) * d.width) / vx))
            resampledLabels[z * vx * vy + y * vx + x] = labels3d[sz * srcXy + sy * d.width + sx]!
          }
        }
      }
    } else if (labels3d && labels3d.length === d.width * d.height) {
      // 2D label mask modulated by 3D scalar presence so nuclei retain 3D Z shape
      resampledLabels = new Uint32Array(total)
      for (let z = 0; z < nz; z++) {
        const zOff = z * vx * vy
        for (let y = 0; y < vy; y++) {
          const sy = Math.min(d.height - 1, Math.floor(((y + 0.5) * d.height) / vy))
          for (let x = 0; x < vx; x++) {
            const sx = Math.min(d.width - 1, Math.floor(((x + 0.5) * d.width) / vx))
            const idx = zOff + y * vx + x
            const lid = labels3d[sy * d.width + sx]!
            if (lid > 0 && scalar[idx]! > 28) resampledLabels[idx] = lid
          }
        }
      }
    } else {
      resampledLabels = buildAutoLabels3D(scalar, vx, vy, nz)
    }

    const labelRgba = new Uint8Array(total * 4)
    for (let i = 0; i < total; i++) {
      const id = resampledLabels[i]!
      const off = i * 4
      labelRgba[off] = id & 0xff
      labelRgba[off + 1] = (id >> 8) & 0xff
      labelRgba[off + 2] = markerChan ? markerChan[i]! : scalar[i]!
      labelRgba[off + 3] = id > 0 ? 255 : 0
    }

    return { vx, vy, nz, channels, scalar, colorRgba, resampledLabels, labelRgba, markerChan }
  }, [rawVolume, s.channels, labels3d, d.width, d.height, d.planes.length])

  // Build Octree3dBrickCache for multi-resolution brick streaming & ObliqueMprPlane slicing
  const octreeController = useMemo(() => {
    const dxUm = physDzDx.dxUm ?? 1.0
    const dzUm = physDzDx.dzUm ?? dxUm * zScale
    return createVolume3dOctreeController({
      vx: volume.vx,
      vy: volume.vy,
      nz: volume.nz,
      scalar: volume.scalar,
      voxelUm: [dxUm, dxUm, Math.max(0.05, dzUm)],
    })
  }, [volume.vx, volume.vy, volume.nz, volume.scalar, physDzDx.dxUm, physDzDx.dzUm, zScale])

  useEffect(() => () => octreeController.cache.dispose(), [octreeController])

  // Render live oblique MPR preview canvas when Oblique MPR drawer is open
  useEffect(() => {
    if (!obliqueOpen) return
    const canvas = obliqueCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const w = 160
    const h = 160
    if (canvas.width !== w) canvas.width = w
    if (canvas.height !== h) canvas.height = h
    const { slice } = sampleVolume3dObliqueSlice(octreeController, obliqueCtrl, w, h)
    const img = ctx.createImageData(w, h)
    const span = Math.max(1e-5, slice.maxVal - slice.minVal)
    for (let i = 0; i < w * h; i++) {
      const off = i * 4
      if (!slice.insideMask[i]) {
        img.data[off] = 11
        img.data[off + 1] = 12
        img.data[off + 2] = 15
        img.data[off + 3] = 255
        continue
      }
      const norm = clamp((slice.data[i]! - slice.minVal) / span, 0, 1)
      const [r, g, b] = evaluateLutRgb('viridis', norm)
      img.data[off] = Math.round(r * 255)
      img.data[off + 1] = Math.round(g * 255)
      img.data[off + 2] = Math.round(b * 255)
      img.data[off + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [obliqueOpen, octreeController, obliqueCtrl])

  // Upload 3D textures to GPU whenever volume or active GPU backend changes
  useEffect(() => {
    const gpu = gpuRef.current
    if (!gpu) return
    gpu.uploadVolumes(volume.vx, volume.vy, volume.nz, volume.colorRgba, volume.labelRgba)
  }, [volume, gpuEpoch])

  useEffect(() => {
    if (!spinning) return
    let raf = 0
    let prev = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - prev) / 1000)
      prev = now
      setYaw((y) => (y + dt * 0.55) % (Math.PI * 2))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [spinning])

  // Core frame renderer (used by interactive canvas AND 360° turntable export)
  const renderFrameToCanvas = useCallback(
    (
      targetCanvas: HTMLCanvasElement,
      frameYaw: number,
      framePitch: number,
      cw: number,
      ch: number,
      fastPreview: boolean,
    ) => {
      const ctx = targetCanvas.getContext('2d')
      if (!ctx) return
      if (targetCanvas.width !== cw) targetCanvas.width = cw
      if (targetCanvas.height !== ch) targetCanvas.height = ch

      const { vx, vy, nz, channels, scalar, resampledLabels, markerChan } = volume
      const maxXY = Math.max(vx, vy)
      const hx = (vx / maxXY) * 0.5
      const hy = (vy / maxXY) * 0.5
      const hz = Math.min(0.6, Math.max(0.08, (nz / maxXY) * zScale * 0.5))

      const cy = Math.cos(frameYaw),
        sy = Math.sin(frameYaw)
      const cp = Math.cos(framePitch),
        sp = Math.sin(framePitch)
      const rx = cy,
        ry = 0,
        rz = -sy
      const ux = sy * sp,
        uy = cp,
        uz = cy * sp
      const fx = sy * cp,
        fy = -sp,
        fz = cy * cp

      const invScale = 1.45 / (Math.min(cw, ch) * zoom)
      const baseSteps = fastPreview ? 56 : 112
      const steps = Math.min(240, Math.max(baseSteps, Math.ceil(nz * (fastPreview ? 1.5 : 2.5))))
      const cvdMode = s.cvd ? 'deuteranopia' : 'none'

      const gpu = gpuRef.current
      if (gpu && cvdMode === 'none') {
        gpu.render({
          cw,
          ch,
          hx,
          hy,
          hz,
          rx,
          ry,
          rz,
          ux,
          uy,
          uz,
          fx,
          fy,
          fz,
          invScale,
          mode,
          nucleiColorMode,
          alphaDensity,
          isoThresh,
          clip,
          steps,
          selectedId: selectedId ?? 0,
        })
        ctx.drawImage(gpu.canvas, 0, 0, cw, ch)
      } else {
        // Deterministic Canvas2D software raymarcher supporting all 4 modes + clip planes + Blinn-Phong
        const img = ctx.createImageData(cw, ch)
        const out = img.data
        const xyStride = vx * vy
        const chCount = channels.length
        const maxVals = new Uint8Array(chCount)

        const xLo = -hx + 2 * hx * clip.xMin
        const xHi = -hx + 2 * hx * clip.xMax
        const yLo = -hy + 2 * hy * clip.yMin
        const yHi = -hy + 2 * hy * clip.yMax
        const zLo = -hz + 2 * hz * clip.zMin
        const zHi = -hz + 2 * hz * clip.zMax
        const isoCut = Math.round(isoThresh * 255)
        const lx = 0.45,
          ly = -0.55,
          lz = 0.70

        for (let py = 0; py < ch; py++) {
          const ny = (py - ch * 0.5) * invScale
          const rowOff = py * cw * 4
          for (let px = 0; px < cw; px++) {
            const nx = (px - cw * 0.5) * invScale
            const ox = nx * rx + ny * ux - fx
            const oy = nx * ry + ny * uy - fy
            const oz = nx * rz + ny * uz - fz

            let tMin = 0
            let tMax = 2.0
            const slab = (o: number, dir: number, lo: number, hi: number) => {
              if (Math.abs(dir) < 1e-6) return o >= lo && o <= hi
              let t0 = (lo - o) / dir
              let t1 = (hi - o) / dir
              if (t0 > t1) {
                const tmp = t0
                t0 = t1
                t1 = tmp
              }
              if (t0 > tMin) tMin = t0
              if (t1 < tMax) tMax = t1
              return tMin <= tMax
            }

            const outIdx = rowOff + px * 4
            if (!slab(ox, fx, xLo, xHi) || !slab(oy, fy, yLo, yHi) || !slab(oz, fz, zLo, zHi)) {
              out[outIdx] = 11
              out[outIdx + 1] = 12
              out[outIdx + 2] = 15
              out[outIdx + 3] = 255
              continue
            }

            const span = tMax - tMin
            let r = 11,
              g = 12,
              b = 15

            if (mode === 'mip') {
              maxVals.fill(0)
              for (let stepIdx = 0; stepIdx < steps; stepIdx++) {
                const t = tMin + ((stepIdx + 0.5) / steps) * span
                const uxCoord = (ox + t * fx + hx) / (2 * hx)
                const uyCoord = (oy + t * fy + hy) / (2 * hy)
                const uzCoord = (oz + t * fz + hz) / (2 * hz)
                if (uxCoord < 0 || uxCoord > 1 || uyCoord < 0 || uyCoord > 1 || uzCoord < 0 || uzCoord > 1)
                  continue
                const vIdx =
                  mapVoxelIndex(uzCoord, nz) * xyStride +
                  mapVoxelIndex(uyCoord, vy) * vx +
                  mapVoxelIndex(uxCoord, vx)
                for (let c = 0; c < chCount; c++) {
                  const val = channels[c]!.data[vIdx]!
                  if (val > maxVals[c]!) maxVals[c] = val
                }
              }
              for (let c = 0; c < chCount; c++) {
                const mv = maxVals[c]!
                const chObj = channels[c]!
                if (mv === 0 && (!chObj.nonZeroFloor || chObj.isInverted)) continue
                r += chObj.lutR[mv]!
                g += chObj.lutG[mv]!
                b += chObj.lutB[mv]!
              }
            } else if (mode === 'alpha') {
              let ar = 0,
                ag = 0,
                ab = 0,
                trans = 1
              const stepFactor = (span / steps) * 8 * alphaDensity
              for (let stepIdx = 0; stepIdx < steps && trans > 0.02; stepIdx++) {
                const t = tMin + ((stepIdx + 0.5) / steps) * span
                const uxCoord = (ox + t * fx + hx) / (2 * hx)
                const uyCoord = (oy + t * fy + hy) / (2 * hy)
                const uzCoord = (oz + t * fz + hz) / (2 * hz)
                if (uxCoord < 0 || uxCoord > 1 || uyCoord < 0 || uyCoord > 1 || uzCoord < 0 || uzCoord > 1)
                  continue
                const vIdx =
                  mapVoxelIndex(uzCoord, nz) * xyStride +
                  mapVoxelIndex(uyCoord, vy) * vx +
                  mapVoxelIndex(uxCoord, vx)
                const sc = scalar[vIdx]! / 255
                if (sc < 0.03) continue
                const a = clamp(Math.pow(sc, 1.25) * stepFactor, 0, 0.95)
                const cr = volume.colorRgba[vIdx * 4]!
                const cg = volume.colorRgba[vIdx * 4 + 1]!
                const cb = volume.colorRgba[vIdx * 4 + 2]!
                ar += trans * cr * a
                ag += trans * cg * a
                ab += trans * cb * a
                trans *= 1 - a
              }
              r = Math.round(ar + trans * 11)
              g = Math.round(ag + trans * 12)
              b = Math.round(ab + trans * 15)
            } else if (mode === 'isosurface') {
              for (let stepIdx = 0; stepIdx < steps; stepIdx++) {
                const t = tMin + ((stepIdx + 0.5) / steps) * span
                const uxCoord = (ox + t * fx + hx) / (2 * hx)
                const uyCoord = (oy + t * fy + hy) / (2 * hy)
                const uzCoord = (oz + t * fz + hz) / (2 * hz)
                if (uxCoord < 0 || uxCoord > 1 || uyCoord < 0 || uyCoord > 1 || uzCoord < 0 || uzCoord > 1)
                  continue
                const ix = mapVoxelIndex(uxCoord, vx)
                const iy = mapVoxelIndex(uyCoord, vy)
                const iz = mapVoxelIndex(uzCoord, nz)
                const vIdx = iz * xyStride + iy * vx + ix
                if (scalar[vIdx]! >= isoCut) {
                  const gx =
                    (ix + 1 < vx ? scalar[vIdx + 1]! : 0) - (ix > 0 ? scalar[vIdx - 1]! : 0)
                  const gy =
                    (iy + 1 < vy ? scalar[vIdx + vx]! : 0) - (iy > 0 ? scalar[vIdx - vx]! : 0)
                  const gz =
                    (iz + 1 < nz ? scalar[vIdx + xyStride]! : 0) -
                    (iz > 0 ? scalar[vIdx - xyStride]! : 0)
                  const len = Math.hypot(gx, gy, gz) || 1
                  const nmx = -gx / len,
                    nmy = -gy / len,
                    nmz = -gz / len
                  const diff = Math.max(0, nmx * lx + nmy * ly + nmz * lz)
                  const hxV = lx - fx,
                    hyV = ly - fy,
                    hzV = lz - fz
                  const hLen = Math.hypot(hxV, hyV, hzV) || 1
                  const spec = Math.pow(
                    Math.max(0, (nmx * hxV + nmy * hyV + nmz * hzV) / hLen),
                    24,
                  ) * 95
                  const br = Math.max(52, volume.colorRgba[vIdx * 4]!)
                  const bgC = Math.max(150, volume.colorRgba[vIdx * 4 + 1]!)
                  const bb = Math.max(210, volume.colorRgba[vIdx * 4 + 2]!)
                  const shade = 0.28 + 0.75 * diff
                  r = Math.round(br * shade + spec)
                  g = Math.round(bgC * shade + spec)
                  b = Math.round(bb * shade + spec)
                  break
                }
              }
            } else {
              // 3D Segmented Nuclei
              for (let stepIdx = 0; stepIdx < steps; stepIdx++) {
                const t = tMin + ((stepIdx + 0.5) / steps) * span
                const uxCoord = (ox + t * fx + hx) / (2 * hx)
                const uyCoord = (oy + t * fy + hy) / (2 * hy)
                const uzCoord = (oz + t * fz + hz) / (2 * hz)
                if (uxCoord < 0 || uxCoord > 1 || uyCoord < 0 || uyCoord > 1 || uzCoord < 0 || uzCoord > 1)
                  continue
                const ix = mapVoxelIndex(uxCoord, vx)
                const iy = mapVoxelIndex(uyCoord, vy)
                const iz = mapVoxelIndex(uzCoord, nz)
                const vIdx = iz * xyStride + iy * vx + ix
                const id = resampledLabels[vIdx]!
                if (id > 0) {
                  const gx =
                    (ix + 1 < vx && resampledLabels[vIdx + 1]! > 0 ? 1 : 0) -
                    (ix > 0 && resampledLabels[vIdx - 1]! > 0 ? 1 : 0)
                  const gy =
                    (iy + 1 < vy && resampledLabels[vIdx + vx]! > 0 ? 1 : 0) -
                    (iy > 0 && resampledLabels[vIdx - vx]! > 0 ? 1 : 0)
                  const gz =
                    (iz + 1 < nz && resampledLabels[vIdx + xyStride]! > 0 ? 1 : 0) -
                    (iz > 0 && resampledLabels[vIdx - xyStride]! > 0 ? 1 : 0)
                  const len = Math.hypot(gx, gy, gz) || 1
                  const nmx = -gx / len,
                    nmy = -gy / len,
                    nmz = -gz / len
                  const diff = Math.max(0.15, nmx * lx + nmy * ly + nmz * lz)
                  let baseRgb: [number, number, number]
                  if (nucleiColorMode === 'glasbey') {
                    baseRgb = glasbeyColorRgb(id)
                  } else {
                    const mNorm = (markerChan ? markerChan[vIdx]! : scalar[vIdx]!) / 255
                    const [vr, vg, vb] = evaluateLutRgb('viridis', mNorm)
                    baseRgb = [Math.round(vr * 255), Math.round(vg * 255), Math.round(vb * 255)]
                  }
                  const shade = 0.3 + 0.75 * diff
                  r = Math.round(baseRgb[0] * shade)
                  g = Math.round(baseRgb[1] * shade)
                  b = Math.round(baseRgb[2] * shade)
                  if (selectedId && id === selectedId) {
                    r = Math.round(r * 0.45 + 255 * 0.55)
                    g = Math.round(g * 0.45 + 255 * 0.55)
                    b = Math.round(b * 0.45 + 255 * 0.55)
                  }
                  break
                }
              }
            }

            r = r > 255 ? 255 : r < 0 ? 0 : r
            g = g > 255 ? 255 : g < 0 ? 0 : g
            b = b > 255 ? 255 : b < 0 ? 0 : b
            if (cvdMode !== 'none') {
              const [cr, cg, cb] = simulateCvdSrgb([r / 255, g / 255, b / 255], cvdMode)
              r = Math.round(clamp(cr, 0, 1) * 255)
              g = Math.round(clamp(cg, 0, 1) * 255)
              b = Math.round(clamp(cb, 0, 1) * 255)
            }
            out[outIdx] = r
            out[outIdx + 1] = g
            out[outIdx + 2] = b
            out[outIdx + 3] = 255
          }
        }
        ctx.putImageData(img, 0, 0)
      }

      // Draw crisp 3D bounding wireframe & clipped volume box
      const proj = (x: number, y: number, z: number): [number, number] => {
        const cxp = x * rx + y * ry + z * rz
        const cyp = x * ux + y * uy + z * uz
        return [cw * 0.5 + cxp / invScale, ch * 0.5 + cyp / invScale]
      }
      const drawBox = (
        x0: number,
        x1: number,
        y0: number,
        y1: number,
        z0: number,
        z1: number,
        strokeStyle: string,
      ) => {
        const corners: [number, number, number][] = [
          [x0, y0, z0],
          [x1, y0, z0],
          [x1, y1, z0],
          [x0, y1, z0],
          [x0, y0, z1],
          [x1, y0, z1],
          [x1, y1, z1],
          [x0, y1, z1],
        ]
        const edges: [number, number][] = [
          [0, 1],
          [1, 2],
          [2, 3],
          [3, 0],
          [4, 5],
          [5, 6],
          [6, 7],
          [7, 4],
          [0, 4],
          [1, 5],
          [2, 6],
          [3, 7],
        ]
        ctx.strokeStyle = strokeStyle
        ctx.lineWidth = 1
        ctx.beginPath()
        for (const [a, b] of edges) {
          const p1 = proj(...corners[a]!)
          const p2 = proj(...corners[b]!)
          ctx.moveTo(p1[0], p1[1])
          ctx.lineTo(p2[0], p2[1])
        }
        ctx.stroke()
      }

      drawBox(-hx, hx, -hy, hy, -hz, hz, 'rgba(255,255,255,0.20)')
      const isClipped =
        clip.xMin > 0 || clip.xMax < 1 || clip.yMin > 0 || clip.yMax < 1 || clip.zMin > 0 || clip.zMax < 1
      if (isClipped) {
        drawBox(
          -hx + 2 * hx * clip.xMin,
          -hx + 2 * hx * clip.xMax,
          -hy + 2 * hy * clip.yMin,
          -hy + 2 * hy * clip.yMax,
          -hz + 2 * hz * clip.zMin,
          -hz + 2 * hz * clip.zMax,
          'rgba(56,189,248,0.55)',
        )
      }
    },
    [volume, zScale, zoom, s.cvd, mode, nucleiColorMode, alphaDensity, isoThresh, clip, selectedId],
  )

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const maxRes =
      backend === 'canvas2d'
        ? dragging || spinning
          ? 240
          : 380
        : dragging || spinning
          ? 480
          : 720
    const cssW = Math.max(1, boxSize.w || canvas.clientWidth || maxRes)
    const cssH = Math.max(1, boxSize.h || canvas.clientHeight || maxRes)
    const resScale = Math.min(1, maxRes / Math.max(cssW, cssH))
    const cw = Math.max(1, Math.round(cssW * resScale))
    const ch = Math.max(1, Math.round(cssH * resScale))
    renderFrameToCanvas(canvas, yaw, pitch, cw, ch, dragging || spinning)
  }, [renderFrameToCanvas, yaw, pitch, dragging, spinning, boxSize, backend, gpuEpoch])

  // 1-Click 360° Turntable Movie Export (WebM when supported, deterministic PNG strip fallback)
  const handleTurntableExport = useCallback(async () => {
    if (exporting) return
    setExporting(true)
    setExportProgress(0)
    const totalFrames = 36
    const frameSize = 320
    const frameCanvas = document.createElement('canvas')
    frameCanvas.width = frameSize
    frameCanvas.height = frameSize

    try {
      const canRecordWebm =
        typeof MediaRecorder !== 'undefined' &&
        typeof frameCanvas.captureStream === 'function' &&
        MediaRecorder.isTypeSupported('video/webm')

      if (canRecordWebm) {
        const stream = frameCanvas.captureStream(18)
        const recorder = new MediaRecorder(stream, { mimeType: 'video/webm' })
        const chunks: BlobPart[] = []
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunks.push(ev.data)
        }
        const finished = new Promise<Blob>((resolve) => {
          recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }))
        })
        recorder.start()
        for (let f = 0; f < totalFrames; f++) {
          const angle = yaw + (f / totalFrames) * Math.PI * 2
          renderFrameToCanvas(frameCanvas, angle, pitch, frameSize, frameSize, false)
          setExportProgress(Math.round(((f + 1) / totalFrames) * 100))
          await new Promise((r) => window.setTimeout(r, 45))
        }
        recorder.stop()
        const blob = await finished
        if (blob.size > 0) {
          const stem = d.name.replace(/\.[^.]+$/, '') || 'volume3d'
          download(`${stem}-turntable-360.webm`, blob)
          return
        }
      }

      // Deterministic 6×6 PNG turntable sequence strip fallback
      const cols = 6
      const rows = Math.ceil(totalFrames / cols)
      const tile = 160
      const strip = document.createElement('canvas')
      strip.width = cols * tile
      strip.height = rows * tile
      const sctx = strip.getContext('2d')!
      sctx.fillStyle = '#0b0c0f'
      sctx.fillRect(0, 0, strip.width, strip.height)
      for (let f = 0; f < totalFrames; f++) {
        const angle = yaw + (f / totalFrames) * Math.PI * 2
        renderFrameToCanvas(frameCanvas, angle, pitch, tile, tile, false)
        const cx = (f % cols) * tile
        const cy = Math.floor(f / cols) * tile
        sctx.drawImage(frameCanvas, cx, cy, tile, tile)
        setExportProgress(Math.round(((f + 1) / totalFrames) * 100))
      }
      const blob = await new Promise<Blob | null>((resolve) => strip.toBlob(resolve, 'image/png'))
      if (blob) {
        const stem = d.name.replace(/\.[^.]+$/, '') || 'volume3d'
        download(`${stem}-turntable-360-strip.png`, blob)
      }
    } finally {
      setExporting(false)
      setExportProgress(0)
    }
  }, [exporting, yaw, pitch, renderFrameToCanvas, d.name])

  function onPointerDown(e: ReactPointer<HTMLCanvasElement>) {
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // ignore synthetic capture failures
    }
    activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (activePointers.current.size >= 2) {
      const [a, b] = [...activePointers.current.values()]
      if (a && b) pinchDist.current = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
      lastPtr.current = null
      downClient.current = null
    } else {
      pinchDist.current = null
      lastPtr.current = { x: e.clientX, y: e.clientY }
      downClient.current = { x: e.clientX, y: e.clientY }
    }
    setDragging(true)
    setSpinning(false)
  }

  function onPointerMove(e: ReactPointer<HTMLCanvasElement>) {
    if (!activePointers.current.has(e.pointerId)) return
    activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (activePointers.current.size >= 2) {
      const [a, b] = [...activePointers.current.values()]
      if (a && b && pinchDist.current) {
        const nextDist = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
        const ratio = nextDist / pinchDist.current
        pinchDist.current = nextDist
        setZoom((z) => clamp(z * ratio, 0.35, 4.0))
      }
      return
    }
    if (!dragging || !lastPtr.current) return
    const dx = e.clientX - lastPtr.current.x
    const dy = e.clientY - lastPtr.current.y
    lastPtr.current = { x: e.clientX, y: e.clientY }
    setYaw((y) => y + dx * 0.01)
    setPitch((p) => clamp(p + dy * 0.01, -Math.PI / 2 + 0.05, Math.PI / 2 - 0.05))
  }

  function onPointerUp(e: ReactPointer<HTMLCanvasElement>) {
    // Detect clean click (< 4px movement) for 3D nucleus picking
    if (downClient.current && activePointers.current.size === 1) {
      const moved = Math.hypot(e.clientX - downClient.current.x, e.clientY - downClient.current.y)
      if (moved < 4 && onSelectId && canvasRef.current) {
        const rect = canvasRef.current.getBoundingClientRect()
        const cw = canvasRef.current.width || Math.max(1, rect.width)
        const ch = canvasRef.current.height || Math.max(1, rect.height)
        const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * cw
        const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * ch
        const hitId = pick3DNucleusAlongRay({
          px,
          py,
          cw,
          ch,
          vx: volume.vx,
          vy: volume.vy,
          nz: volume.nz,
          labels3d: volume.resampledLabels,
          yaw,
          pitch,
          zoom,
          zScale,
          clip,
        })
        onSelectId(hitId)
      }
    }

    activePointers.current.delete(e.pointerId)
    if (activePointers.current.size < 2) {
      pinchDist.current = null
    }
    if (activePointers.current.size === 1) {
      const [only] = [...activePointers.current.values()]
      lastPtr.current = only ? { x: only.x, y: only.y } : null
    } else {
      setDragging(false)
      lastPtr.current = null
      downClient.current = null
    }
  }

  const backendLabel =
    backend === 'webgpu' ? 'WebGPU 3D' : backend === 'webgl2' ? 'WebGL2 3D' : 'CPU 3D'

  return (
    <div className="volume3d" aria-label="3D Volume Viewer" data-testid="volume3d-viewer">
      <canvas
        ref={canvasRef}
        className="volume3d-canvas"
        style={{ touchAction: 'none' }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      />

      {/* Top mode switcher & physical dz/dx aspect readout */}
      <div
        style={{
          position: 'absolute',
          top: 10,
          left: 12,
          right: 12,
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          zIndex: 4,
          pointerEvents: 'none',
        }}
      >
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 4,
            padding: '4px 6px',
            borderRadius: 6,
            border: '1px solid rgba(255,255,255,0.14)',
            background: 'rgba(14,15,18,0.88)',
            pointerEvents: 'auto',
          }}
          role="tablist"
          aria-label="3D Volume render mode"
        >
          {(
            [
              ['mip', 'MIP'],
              ['alpha', 'Alpha Volume'],
              ['isosurface', 'Iso-Surface'],
              ['nuclei3d', '3D Nuclei'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={mode === id}
              data-testid={`volume3d-mode-${id}`}
              className="volume3d-btn"
              style={
                mode === id
                  ? { background: '#f4f4f5', color: '#09090b', borderColor: '#f4f4f5', fontWeight: 600 }
                  : undefined
              }
              onClick={() => setMode(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 8,
            padding: '4px 9px',
            borderRadius: 6,
            border: '1px solid rgba(255,255,255,0.14)',
            background: 'rgba(14,15,18,0.88)',
            color: '#e2e8f0',
            font: '11px/1.4 var(--mono)',
            pointerEvents: 'auto',
          }}
        >
          <span style={{ color: '#38bdf8' }}>{backendLabel}</span>
          <span>·</span>
          <span
            data-testid="volume3d-octree-status"
            title={`Octree3dBrickCache (${octreeController.backendMode}) · ${octreeController.stats.emptySkipped} empty bricks skipped`}
          >
            Octree {octreeController.stats.residentCount}b
          </span>
          <span>·</span>
          <span title="Physical Z/X voxel aspect ratio">
            {physDzDx.calibrated
              ? `dz/dx ${physDzDx.ratio.toFixed(2)}× (${physDzDx.dzUm!.toFixed(2)}/${physDzDx.dxUm!.toFixed(2)} µm)`
              : `dz/dx uncalibrated (Z ${zScale.toFixed(1)}×)`}
          </span>
          {selectedId ? <span style={{ color: '#fbbf24' }}>· Nucleus #{selectedId}</span> : null}
        </div>
      </div>

      {/* Collapsible Oblique MPR Slicer (Octree3dBrickCache + ObliqueMprPlane) */}
      {obliqueOpen && (
        <div
          data-testid="volume3d-oblique-panel"
          style={{
            position: 'absolute',
            left: 12,
            bottom: 58,
            width: 248,
            padding: '9px 11px',
            borderRadius: 7,
            border: '1px solid rgba(255,255,255,0.16)',
            background: 'rgba(14,15,18,0.94)',
            color: '#f3f4f6',
            font: '11px/1.4 var(--mono)',
            display: 'flex',
            flexDirection: 'column',
            gap: 7,
            zIndex: 5,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <Compass size={11} /> Oblique MPR Plane
            </strong>
            <button
              type="button"
              className="volume3d-btn"
              onClick={() =>
                setObliqueCtrl({
                  orientation: 'axial',
                  tiltDeg: 0,
                  rollDeg: 0,
                  offsetFrac: 0,
                  slabThicknessUm: 0,
                  slabMode: 'slice',
                })
              }
            >
              Reset
            </button>
          </div>
          <canvas
            ref={obliqueCanvasRef}
            data-testid="volume3d-oblique-canvas"
            width={160}
            height={160}
            style={{
              width: '100%',
              height: 132,
              objectFit: 'contain',
              borderRadius: 5,
              border: '1px solid rgba(255,255,255,0.12)',
              background: '#0b0c0f',
            }}
          />
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 4 }}>
            {(['axial', 'coronal', 'sagittal'] as const).map((orient) => (
              <button
                key={orient}
                type="button"
                className="volume3d-btn"
                style={
                  obliqueCtrl.orientation === orient
                    ? { background: '#38bdf8', color: '#09090b', borderColor: '#38bdf8', fontWeight: 600 }
                    : undefined
                }
                onClick={() => setObliqueCtrl((c) => ({ ...c, orientation: orient, tiltDeg: 0, rollDeg: 0 }))}
              >
                {orient.slice(0, 1).toUpperCase() + orient.slice(1)}
              </button>
            ))}
          </div>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span style={{ display: 'flex', justifyContent: 'space-between', color: '#cbd5e1' }}>
              <span>Oblique Tilt</span>
              <span>{obliqueCtrl.tiltDeg}°</span>
            </span>
            <input
              type="range"
              aria-label="Oblique tilt degrees"
              min={-85}
              max={85}
              step={1}
              value={obliqueCtrl.tiltDeg}
              onChange={(e) => setObliqueCtrl((c) => ({ ...c, tiltDeg: Number(e.target.value) }))}
            />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span style={{ display: 'flex', justifyContent: 'space-between', color: '#cbd5e1' }}>
              <span>Oblique Roll</span>
              <span>{obliqueCtrl.rollDeg}°</span>
            </span>
            <input
              type="range"
              aria-label="Oblique roll degrees"
              min={-85}
              max={85}
              step={1}
              value={obliqueCtrl.rollDeg}
              onChange={(e) => setObliqueCtrl((c) => ({ ...c, rollDeg: Number(e.target.value) }))}
            />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span style={{ display: 'flex', justifyContent: 'space-between', color: '#cbd5e1' }}>
              <span>Slice Offset</span>
              <span>{Math.round(obliqueCtrl.offsetFrac * 100)}%</span>
            </span>
            <input
              type="range"
              aria-label="Oblique slice offset"
              min={-0.45}
              max={0.45}
              step={0.02}
              value={obliqueCtrl.offsetFrac}
              onChange={(e) => setObliqueCtrl((c) => ({ ...c, offsetFrac: Number(e.target.value) }))}
            />
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: 6, alignItems: 'center' }}>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span style={{ display: 'flex', justifyContent: 'space-between', color: '#cbd5e1' }}>
                <span>Slab (µm)</span>
                <span>{obliqueCtrl.slabThicknessUm.toFixed(1)}</span>
              </span>
              <input
                type="range"
                aria-label="Oblique slab thickness"
                min={0}
                max={20}
                step={0.5}
                value={obliqueCtrl.slabThicknessUm}
                onChange={(e) => setObliqueCtrl((c) => ({ ...c, slabThicknessUm: Number(e.target.value) }))}
              />
            </label>
            <select
              aria-label="Oblique slab mode"
              value={obliqueCtrl.slabMode}
              onChange={(e) => setObliqueCtrl((c) => ({ ...c, slabMode: e.target.value as ObliqueSlabMode }))}
              style={{
                background: '#111827',
                color: '#f3f4f6',
                border: '1px solid rgba(255,255,255,0.18)',
                borderRadius: 4,
                padding: '3px 5px',
                fontSize: 11,
              }}
            >
              <option value="slice">Slice</option>
              <option value="mip">MIP</option>
              <option value="minip">MinIP</option>
              <option value="mean">Mean</option>
            </select>
          </div>
          <small style={{ color: '#94a3b8', fontSize: 10 }}>
            Octree: {octreeController.stats.residentCount} resident · {octreeController.stats.emptySkipped} empty skipped ·{' '}
            {octreeController.backendMode === 'webgpu-octree' ? 'WebGPU' : 'CPU fallback'}
          </small>
        </div>
      )}

      {/* Collapsible X/Y/Z Orthogonal Clipping Sliders */}
      {clipOpen && (
        <div
          data-testid="volume3d-clip-panel"
          style={{
            position: 'absolute',
            right: 12,
            bottom: 58,
            width: 248,
            padding: '9px 11px',
            borderRadius: 7,
            border: '1px solid rgba(255,255,255,0.16)',
            background: 'rgba(14,15,18,0.92)',
            color: '#f3f4f6',
            font: '11px/1.4 var(--mono)',
            display: 'flex',
            flexDirection: 'column',
            gap: 6,
            zIndex: 5,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <Scissors size={11} /> X / Y / Z Clipping Planes
            </strong>
            <button
              type="button"
              className="volume3d-btn"
              onClick={() => setClip({ xMin: 0, xMax: 1, yMin: 0, yMax: 1, zMin: 0, zMax: 1 })}
            >
              Reset
            </button>
          </div>
          {(
            [
              ['X', 'xMin', 'xMax'],
              ['Y', 'yMin', 'yMax'],
              ['Z', 'zMin', 'zMax'],
            ] as const
          ).map(([axis, kMin, kMax]) => (
            <div key={axis} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: '#cbd5e1' }}>
                <span>{axis} clip</span>
                <span>
                  {Math.round(clip[kMin] * 100)}% – {Math.round(clip[kMax] * 100)}%
                </span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <input
                  type="range"
                  aria-label={`${axis} clip min`}
                  min={0}
                  max={0.95}
                  step={0.02}
                  value={clip[kMin]}
                  onChange={(e) => {
                    const v = Number(e.target.value)
                    setClip((c) => ({ ...c, [kMin]: Math.min(v, c[kMax] - 0.05) }))
                  }}
                />
                <input
                  type="range"
                  aria-label={`${axis} clip max`}
                  min={0.05}
                  max={1}
                  step={0.02}
                  value={clip[kMax]}
                  onChange={(e) => {
                    const v = Number(e.target.value)
                    setClip((c) => ({ ...c, [kMax]: Math.max(v, c[kMin] + 0.05) }))
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Bottom control bar */}
      <div className="volume3d-bar" style={{ flexWrap: 'wrap', maxWidth: 'calc(100% - 24px)' }}>
        <span className="volume3d-tag">
          {d.planes.length} Z · Yaw {Math.round(((yaw * 180) / Math.PI) % 360)}° · Pitch{' '}
          {Math.round((pitch * 180) / Math.PI)}°
        </span>

        {mode === 'alpha' && (
          <label className="volume3d-ctrl">
            <span>Opacity</span>
            <input
              type="range"
              aria-label="Alpha volume opacity"
              min={0.08}
              max={1.0}
              step={0.04}
              value={alphaDensity}
              onChange={(e) => setAlphaDensity(Number(e.target.value))}
            />
            <span>{Math.round(alphaDensity * 100)}%</span>
          </label>
        )}

        {mode === 'isosurface' && (
          <label className="volume3d-ctrl">
            <span>Iso</span>
            <input
              type="range"
              aria-label="Iso-surface threshold"
              min={0.08}
              max={0.92}
              step={0.02}
              value={isoThresh}
              onChange={(e) => setIsoThresh(Number(e.target.value))}
            />
            <span>{isoThresh.toFixed(2)}</span>
          </label>
        )}

        {mode === 'nuclei3d' && (
          <button
            type="button"
            className="volume3d-btn"
            title="Toggle 3D nuclei coloring between Glasbey instance ID and continuous marker intensity"
            onClick={() => setNucleiColorMode((m) => (m === 'glasbey' ? 'marker' : 'glasbey'))}
          >
            <Layers size={12} /> {nucleiColorMode === 'glasbey' ? 'Glasbey ID' : 'Marker Intensity'}
          </button>
        )}

        <label className="volume3d-ctrl">
          <span>Z-scale</span>
          <input
            type="range"
            min={0.5}
            max={8}
            step={0.1}
            value={zScale}
            onChange={(e) => setZScale(Number(e.target.value))}
          />
          <span>{zScale.toFixed(1)}×</span>
        </label>

        <button
          type="button"
          className="volume3d-btn"
          data-testid="volume3d-oblique-toggle"
          title="Toggle arbitrary Oblique MPR slicer (Octree3dBrickCache + ObliqueMprPlane)"
          style={obliqueOpen ? { borderColor: '#38bdf8', color: '#38bdf8' } : undefined}
          onClick={() => setObliqueOpen((o) => !o)}
        >
          <Compass size={12} /> Oblique MPR
        </button>

        <button
          type="button"
          className="volume3d-btn"
          title="Toggle X/Y/Z orthogonal clipping sliders"
          style={clipOpen ? { borderColor: '#38bdf8', color: '#38bdf8' } : undefined}
          onClick={() => setClipOpen((o) => !o)}
        >
          <SlidersHorizontal size={12} /> Clip
        </button>

        <button
          type="button"
          className="volume3d-btn"
          disabled={exporting}
          title="Export deterministic 360° turntable movie (WebM or PNG frame strip)"
          onClick={() => void handleTurntableExport()}
        >
          <Film size={12} /> {exporting ? `${exportProgress}%` : '360° Movie'}
        </button>

        <button
          type="button"
          className="volume3d-btn"
          title={spinning ? 'Pause orbit' : 'Auto-orbit'}
          onClick={() => setSpinning((v) => !v)}
        >
          {spinning ? <Pause size={12} /> : <Play size={12} />}
        </button>

        <button
          type="button"
          className="volume3d-btn"
          title="Reset 3D view"
          onClick={() => {
            setYaw(0.55)
            setPitch(0.42)
            setZoom(1.0)
            setZScale(physDzDx.ratio)
            setClip({ xMin: 0, xMax: 1, yMin: 0, yMax: 1, zMin: 0, zMax: 1 })
            setSpinning(false)
          }}
        >
          <RotateCcw size={12} />
        </button>

        {onClose && (
          <button type="button" className="volume3d-btn" onClick={onClose}>
            2D Slice
          </button>
        )}
      </div>
    </div>
  )
}
