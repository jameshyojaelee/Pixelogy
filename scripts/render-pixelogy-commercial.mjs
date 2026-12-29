#!/usr/bin/env node
/**
 * Pixelogy v0.2.3 Cinema Commercial, 30.75s at 60 Hz (1920x1080 WebGL2 + crisp vector overlays).
 *
 * Full-bleed optical bio-imaging film (zero framed SaaS cards, zero dark opening frame, zero
 * third-party names, zero em-dashes, phone-legible typography >= 108px headlines):
 *   - Intro, 0.0-2.75s: PSF field racks into focus, Pixelogy lockup, field diaphragm opens on H-DAB
 *   Beat times below are local (film time minus INTRO):
 *   - 0.0-3.0s:   Click one gland. Find the rest. (Full-bleed H-DAB lit at frame 0 + 8px similarity ripple)
 *   - 3.0-5.5s:   Outline it in one click. (Smart Tissue Wand cyan contour draw)
 *   - 5.5-9.0s:   Measure from the margin out. (Exact signed distance rings + 388 segmented nuclei pop)
 *   - 9.0-12.5s:  Separate stains. Score tissue. (Optical wipe: RGB -> isolated DAB OD -> 4-tier positivity)
 *   - 12.5-16.0s: From tissue to single cells. (BPAE fluorescent puncta -> BBBC039 U2OS nuclei + k-NN graph)
 *   - 16.0-19.0s: Display != Quantification (Demo 16-bit blot brightness sweep + locked area + HiLo magenta)
 *   - 19.0-22.0s: Catch reused panels before review. (90-degree rotated duplicate scan + alignment lock)
 *   - 22.0-25.0s: Your agent can run it too. (51 local MCP tools · Slurm ready, real zero-egress JSON pulse)
 *   - 25.0-28.0s: Pixelogy / Blots. Cells. Slides. Figures. One app. / Free. Local. MIT. (racks out to intro frame 0)
 *
 * Outputs:
 *   - /Users/hyojaelee/Downloads/pixelogy-commercial.mp4  (30.75s 1080p60 18 Mbps BT.709 H.264 +faststart for X)
 *   - assets/pixelogy-commercial.webp                     (15.5s high-impact full-keyframe WebP for GitHub README)
 *   - assets/pixelogy-commercial-poster.png               (1920x1080 lit opening hero poster)
 *   - /tmp/pixelogy-commercial-v3/contact-sheet.png       (20-frame 4x5 QC contact sheet)
 *
 * Usage:
 *   node scripts/render-pixelogy-commercial.mjs --proof   # Render 20 keyframe PNGs + contact sheet in ~10s
 *   node scripts/render-pixelogy-commercial.mjs           # Full 30.75s 1080p60 MP4 + 15.5s README WebP + poster
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { homedir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateCommercialData } from './commercial-data.mjs';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const workDir = '/tmp/pixelogy-commercial-v3';
const dataDir = join(workDir, 'data');
const scratch = join(workDir, 'render');
const fontCache = '/tmp/osi-commercial-work';
const assetsOut = join(root, 'assets');
const downloadsMp4 = join(homedir(), 'Downloads', 'pixelogy-commercial.mp4');

const movie = 'pixelogy-commercial.mp4';
const webpOut = 'pixelogy-commercial.webp';
const poster = 'pixelogy-commercial-poster.png';
const sheet = 'contact-sheet.png';

const W = 1920;
const H = 1080;
const FPS = 60;
const INTRO = 2.75; // 165 frames, divisible by WEBP_STRIDE
const DURATION = INTRO + 28;
const frames = DURATION * FPS;
const POSTER_FRAME = Math.round((INTRO + 1.75) * FPS); // Lit H-DAB tissue + glowing matching glands + headline
const WEBP_STRIDE = 5; // Every 5th 60 Hz frame = 12 fps direct uncompressed RGB

// 16 keyframe timestamps covering every beat including Frame 0 and seamless loop tail
const checks = [
  -2.75, -2.25, -1.55, -0.45, // intro: PSF field, mid-rack, lockup, iris
  0.0, 1.35, 2.55, 4.45,
  6.45, 8.20, 10.40, 11.80,
  13.40, 15.20, 16.95, 18.40,
  20.10, 21.35, 23.90, 26.20,
].map((t) => t + INTRO);

const proof = process.argv.includes('--proof');
mkdirSync(scratch, { recursive: true });
mkdirSync(dataDir, { recursive: true });
process.env.TMPDIR = scratch;

const ff = (...args) =>
  execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', ...args], { cwd: scratch });

const fonts = [
  ['Plus Jakarta Sans', 500, 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_m07NSg.ttf'],
  ['Plus Jakarta Sans', 600, 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_d0nNSg.ttf'],
  ['Plus Jakarta Sans', 700, 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_TknNSg.ttf'],
  ['Geist Mono', 500, 'geistmono/v6/or3yQ6H-1_WfwkMZI_qYPLs1a-t7PU0AbeEPKJ5T.ttf'],
];

const assets = new Map();
const expose = (key, p) => {
  assert(existsSync(p), 'Missing input: ' + p);
  assets.set('/' + key, p);
};

for (const [family, weight, url] of fonts) {
  const cached = join(fontCache, basename(url));
  const local = join(scratch, basename(url));
  const file = existsSync(cached) ? cached : local;
  if (!existsSync(file)) {
    writeFileSync(
      file,
      execFileSync('curl', ['-fsSL', '--retry', '3', 'https://fonts.gstatic.com/s/' + url]),
    );
  }
  expose(family[0] + weight + '.ttf', file);
}

// Always ensure deterministic real-engine data layers exist
const metaPath = join(dataDir, 'commercial_meta.json');
const commercialMeta = existsSync(metaPath)
  ? JSON.parse(readFileSync(metaPath, 'utf8'))
  : await generateCommercialData(dataDir);

function exposeSources() {
  expose('pixelogy.svg', join(root, 'assets/icon.svg'));
  for (const name of [
    'hdab_rgb.png',
    'hdab_heat.png',
    'hdab_sdf.png',
    'hdab_dab.png',
    'hdab_tiers.png',
    'bpae_rgb.png',
    'u2os_rgb.png',
    'blot_raw.png',
    'blot_sat.png',
    'dup_panel_a.png',
    'dup_panel_b.png',
  ]) {
    expose(name, join(dataDir, name));
  }
}

// ---------------------------------------------------------------------------
// Headless Chrome Cinema Engine (WebGL2 full-bleed optical shaders + crisp 2D overlays)
// ---------------------------------------------------------------------------
async function studio({ fonts, W, H, FPS, INTRO, meta }) {
  await Promise.all(
    fonts.map(async ([family, weight]) => {
      const font = new FontFace(family, 'url(/' + family[0] + weight + '.ttf)', {
        weight: String(weight),
      });
      document.fonts.add(await font.load());
      if (font.status !== 'loaded' || !document.fonts.check(weight + ' 108px "' + family + '"')) {
        throw Error('Font load failed: ' + family);
      }
    }),
  );
  await document.fonts.ready;

  const mkCanvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
  const loadImg = async (path) => {
    const im = new Image();
    im.src = '/' + path;
    await im.decode();
    return im;
  };

  window.contact = async (times) => {
    const c = mkCanvas(1992, 30 + 314 * Math.ceil(times.length / 4));
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#07090e';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingQuality = 'high';
    for (const [k, t] of times.entries()) {
      const x = 18 + 492 * (k % 4);
      const y = 18 + 314 * Math.floor(k / 4);
      ctx.drawImage(await loadImg('qc' + k + '.png'), x, y, 480, 270);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 17px "Geist Mono"';
      const frame = Math.round(t * FPS);
      ctx.fillText(
        t.toFixed(2) + 's  (f' + String(frame).padStart(4, '0') + ')',
        x + 4,
        y + 295,
      );
    }
    return c.toDataURL().split(',')[1];
  };

  // Load all real engine images
  const imgs = {};
  for (const [k, file] of [
    ['icon', 'pixelogy.svg'],
    ['hdab', 'hdab_rgb.png'],
    ['heat', 'hdab_heat.png'],
    ['sdf', 'hdab_sdf.png'],
    ['dab', 'hdab_dab.png'],
    ['tiers', 'hdab_tiers.png'],
    ['bpae', 'bpae_rgb.png'],
    ['u2os', 'u2os_rgb.png'],
    ['blot', 'blot_raw.png'],
    ['blotSat', 'blot_sat.png'],
    ['dupA', 'dup_panel_a.png'],
    ['dupB', 'dup_panel_b.png'],
  ]) {
    imgs[k] = await loadImg(file);
  }

  // WebGL2 context for full-bleed optical shader scenes (bicubic tissue, ripple heat, SDF rings,
  // stain separation wipe, live 16-bit exposure sweep + HiLo magenta)
  const glCanvas = mkCanvas(W, H);
  const gl = glCanvas.getContext('webgl2', {
    antialias: false,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  if (!gl) throw Error('Need WebGL2');

  const vsSrc = `#version 300 es
    out vec2 vUv;
    void main() {
      vec2 p = vec2((gl_VertexID & 1) * 2 - 1, ((gl_VertexID >> 1) & 1) * 2 - 1);
      vUv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
      gl_Position = vec4(p, 0.0, 1.0);
    }
  `;

  // Unified full-bleed tissue + blot WebGL2 shader
  const fsTissueSrc = `#version 300 es
    precision highp float;
    in vec2 vUv;
    out vec4 fragColor;

    uniform sampler2D uBase;
    uniform sampler2D uHeat;
    uniform sampler2D uSdf;
    uniform sampler2D uDab;
    uniform sampler2D uTiers;
    uniform vec2 uCenter;
    uniform float uZoom;
    uniform vec2 uClickUv;
    uniform float uHeatAmt;
    uniform float uHeatRipple;
    uniform float uRingProgress;
    uniform float uRingFade;
    uniform float uWipeDab;
    uniform float uWipeTiers;
    uniform float uDimBg;

    // True Catmull-Rom, 9 bilinear taps. Interpolating: passes through every source pixel.
    vec3 sampleCrisp(sampler2D tex, vec2 uv) {
      vec2 size = vec2(textureSize(tex, 0));
      vec2 pos = uv * size;
      vec2 c1 = floor(pos - 0.5) + 0.5;
      vec2 f = pos - c1;
      vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
      vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
      vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
      vec2 w3 = f * f * (-0.5 + 0.5 * f);
      vec2 w12 = w1 + w2;
      vec2 p0 = (c1 - 1.0) / size;
      vec2 p3 = (c1 + 2.0) / size;
      vec2 p12 = (c1 + w2 / w12) / size;
      vec3 r = vec3(0.0);
      r += textureLod(tex, vec2(p0.x, p0.y), 0.0).rgb * w0.x * w0.y;
      r += textureLod(tex, vec2(p12.x, p0.y), 0.0).rgb * w12.x * w0.y;
      r += textureLod(tex, vec2(p3.x, p0.y), 0.0).rgb * w3.x * w0.y;
      r += textureLod(tex, vec2(p0.x, p12.y), 0.0).rgb * w0.x * w12.y;
      r += textureLod(tex, vec2(p12.x, p12.y), 0.0).rgb * w12.x * w12.y;
      r += textureLod(tex, vec2(p3.x, p12.y), 0.0).rgb * w3.x * w12.y;
      r += textureLod(tex, vec2(p0.x, p3.y), 0.0).rgb * w0.x * w3.y;
      r += textureLod(tex, vec2(p12.x, p3.y), 0.0).rgb * w12.x * w3.y;
      r += textureLod(tex, vec2(p3.x, p3.y), 0.0).rgb * w3.x * w3.y;
      return clamp(r, 0.0, 1.0);
    }

    void main() {
      // Aspect-correct cover mapping of square 512x512 tissue to 1920x1080
      float aspect = 1920.0 / 1080.0;
      vec2 centered = (vUv - 0.5) * vec2(1.0, 1.0 / aspect);
      vec2 uv = uCenter + centered / uZoom;
      vec2 cuv = clamp(uv, 0.002, 0.998);

      vec3 col = sampleCrisp(uBase, cuv);

      // Gentle optical vignette (never heavy dark box)
      float vig = 1.0 - 0.16 * dot((vUv - 0.5) * 1.35, (vUv - 0.5) * 1.35);

      // 1. Similarity heatmap driven by radial ripple from click point
      if (uHeatAmt > 0.001) {
        float h = texture(uHeat, cuv).r;
        float distFromClick = length(cuv - uClickUv);
        float front = smoothstep(uHeatRipple + 0.04, uHeatRipple - 0.06, distFromClick);
        float heatMask = uHeatAmt * front;
        // Soft ripple wave ring
        float wave = exp(-pow((distFromClick - uHeatRipple) * 48.0, 2.0)) * uHeatAmt * smoothstep(1.1, 0.0, uHeatRipple);

        // Dim non-matching stroma while keeping matching glands glowing warm amber
        float match = smoothstep(0.18, 0.85, h);
        vec3 dimmed = col * vec3(0.32, 0.35, 0.42);
        vec3 lit = mix(col * 1.06, col * vec3(1.18, 0.96, 0.52) + vec3(0.32, 0.18, 0.0), 0.55);
        vec3 heatCol = mix(dimmed, lit, match);
        col = mix(col, heatCol, heatMask);
        col += vec3(0.98, 0.78, 0.25) * wave * 0.42;
      }

      // 2. Signed Euclidean distance rings from real wand SDF
      if (uRingFade > 0.001) {
        vec3 sdfTex = texture(uSdf, cuv).rgb;
        float q16 = sdfTex.r * 255.0 * 256.0 + sdfTex.g * 255.0;
        float signedPx = (q16 / 65535.0 - 0.5) * 440.0;

        // Slightly dim distant background so rings & nuclei shine cleanly
        float bandDim = mix(1.0, 0.42, smoothstep(85.0, 145.0, signedPx) * uRingFade);
        col *= bandDim;

        // 6 concentric bands pulsing outward: -26, -12, 0 (margin), +24, +56, +90 px
        float rDists[6] = float[6](-26.0, -12.0, 0.0, 24.0, 56.0, 90.0);
        vec3 rCols[6] = vec3[6](
          vec3(0.18, 0.76, 0.98),
          vec3(0.35, 0.86, 1.00),
          vec3(0.98, 0.99, 1.00),
          vec3(0.98, 0.78, 0.18),
          vec3(0.98, 0.56, 0.22),
          vec3(0.96, 0.34, 0.48)
        );
        for (int i = 0; i < 6; i++) {
          float appear = smoothstep(float(i) * 0.14, float(i) * 0.14 + 0.14, uRingProgress);
          float dRing = abs(signedPx - rDists[i]);
          float widthPx = (i == 2) ? 2.1 : 1.75;
          float core = smoothstep(widthPx, widthPx * 0.25, dRing);
          float glow = exp(-dRing * 0.22) * 0.38;
          col = mix(col, rCols[i], core * appear * uRingFade * 0.94);
          col += rCols[i] * glow * appear * uRingFade;
        }
      }

      // 3. Stain separation & 4-tier positivity laser wipes
      if (uWipeDab > 0.001) {
        vec3 dabCol = sampleCrisp(uDab, cuv);
        float edge1 = smoothstep(uWipeDab + 0.008, uWipeDab - 0.008, vUv.x);
        col = mix(col, dabCol, edge1);
        float beam1 = exp(-pow((vUv.x - uWipeDab) * 140.0, 2.0)) * step(0.01, uWipeDab) * step(uWipeDab, 0.99);
        col += vec3(0.98, 0.76, 0.22) * beam1 * 0.85;
      }
      if (uWipeTiers > 0.001) {
        vec3 tierCol = sampleCrisp(uTiers, cuv);
        float edge2 = smoothstep(uWipeTiers + 0.008, uWipeTiers - 0.008, vUv.x);
        col = mix(col, tierCol, edge2);
        float beam2 = exp(-pow((vUv.x - uWipeTiers) * 140.0, 2.0)) * step(0.01, uWipeTiers) * step(uWipeTiers, 0.99);
        col += vec3(0.22, 0.84, 0.96) * beam2 * 0.85;
      }

      col *= vig;
      col *= (1.0 - uDimBg * 0.64);
      fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }
  `;

  const fsBlotSrc = `#version 300 es
    precision highp float;
    in vec2 vUv;
    out vec4 fragColor;

    uniform sampler2D uBlot;
    uniform sampler2D uSat;
    uniform float uSweepX;
    uniform float uGain;
    uniform float uGamma;
    uniform float uHiloWipe;

    void main() {
      // Center the 16-bit Western blot cleanly full-bleed on darkroom slate
      vec2 bg = mix(vec2(0.028, 0.036), vec2(0.055, 0.072), 1.0 - length(vUv - 0.5));
      vec3 col = vec3(bg.x, bg.y, bg.y * 1.25);

      // Fit blot aspect cleanly & zoom onto the band strip so exposure sweeps + HiLo magenta pop boldly on phone
      float bw = 0.94;
      float bh = 1.38;
      vec2 buv = (vUv - vec2(0.5, 0.48)) / vec2(bw, bh) + 0.5;
      if (buv.x >= 0.0 && buv.x <= 1.0 && buv.y >= 0.0 && buv.y <= 1.0) {
        float raw = texture(uBlot, buv).r;
        // Left of sweep bar uses modified display LUT (dramatic brightness/gamma shift), right uses baseline
        float isSwept = smoothstep(uSweepX + 0.012, uSweepX - 0.012, vUv.x);
        float dispBase = pow(clamp(raw * 1.45 + 0.03, 0.0, 1.0), 0.72);
        float dispMod = pow(clamp(raw * uGain + 0.14 * (uGain - 1.0), 0.0, 1.0), uGamma);
        float v = mix(dispBase, dispMod, isSwept);
        // Subtle cool monochrome darkroom membrane look
        vec3 blotCol = mix(vec3(0.03, 0.04, 0.06), vec3(0.96, 0.98, 1.0), v);

        // Pre-interpolation HiLo saturation mask flashes crisp magenta where raw >= 65000
        float sat = texture(uSat, buv).r;
        float hiloActive = smoothstep(uHiloWipe + 0.01, uHiloWipe - 0.01, vUv.x);
        if (sat > 0.3 && hiloActive > 0.05) {
          blotCol = mix(blotCol, vec3(1.0, 0.11, 0.55), hiloActive);
        }
        // Subtle bloom halo around saturated HiLo regions
        float satGlow = (
          texture(uSat, buv + vec2(0.004, 0.0)).r +
          texture(uSat, buv - vec2(0.004, 0.0)).r +
          texture(uSat, buv + vec2(0.0, 0.006)).r +
          texture(uSat, buv - vec2(0.0, 0.006)).r
        ) * 0.25 * hiloActive;
        blotCol += vec3(1.0, 0.12, 0.55) * satGlow * 0.45;

        // Soft edge feather into darkroom background
        float fe = smoothstep(0.0, 0.03, buv.x) * smoothstep(1.0, 0.97, buv.x)
                 * smoothstep(0.0, 0.04, buv.y) * smoothstep(1.0, 0.96, buv.y);
        col = mix(col, blotCol, fe);
      }

      // Crisp exposure sweep beam
      if (uSweepX > 0.02 && uSweepX < 0.98) {
        float beam = exp(-pow((vUv.x - uSweepX) * 160.0, 2.0));
        col += vec3(0.35, 0.78, 1.0) * beam * 0.75;
      }
      // Crisp HiLo reveal beam
      if (uHiloWipe > 0.02 && uHiloWipe < 0.98) {
        float beamH = exp(-pow((vUv.x - uHiloWipe) * 160.0, 2.0));
        col += vec3(1.0, 0.15, 0.58) * beamH * 0.85;
      }

      fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }
  `;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
    return sh;
  }
  function link(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    return p;
  }
  function mkTex(img, nearest = false) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, nearest ? gl.NEAREST : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, nearest ? gl.NEAREST : gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    return t;
  }

  const progTissue = link(vsSrc, fsTissueSrc);
  const progBlot = link(vsSrc, fsBlotSrc);
  const tex = {
    hdab: mkTex(imgs.hdab, false),
    heat: mkTex(imgs.heat, false),
    sdf: mkTex(imgs.sdf, true), // Nearest keeps 16-bit hi/lo byte packing bit-exact!
    dab: mkTex(imgs.dab, false),
    tiers: mkTex(imgs.tiers, false),
    blot: mkTex(imgs.blot, false),
    blotSat: mkTex(imgs.blotSat, true),
  };

  // Final 1920x1080 compositing 2D canvas (sharp optical overlays + vector typography)
  const outCanvas = mkCanvas(W, H);
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';

  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, t) => {
    const x = clamp01((t - a) / (b - a));
    return x * x * (3 - 2 * x);
  };
  const easeOut4 = (x) => 1 - Math.pow(1 - clamp01(x), 4);

  // Map tissue UV [0..1] to screen pixel [0..W, 0..H] using exact shader camera formula
  function tissueUvToScreen(u, v, centerX, centerY, zoom) {
    const aspect = W / H;
    const sx = (0.5 + (u - centerX) * zoom) * W;
    const sy = (0.5 + (v - centerY) * zoom * aspect) * H;
    return [sx, sy];
  }

  // Precompute wand contour perimeter cumulative lengths for smooth 0.7s stroke animation
  const wandPts = meta.hdab.wandPolygon;
  const wandCum = [0];
  let wandTotalLen = 0;
  for (let i = 1; i <= wandPts.length; i++) {
    const a = wandPts[i - 1];
    const b = wandPts[i % wandPts.length];
    wandTotalLen += Math.hypot(b[0] - a[0], b[1] - a[1]);
    wandCum.push(wandTotalLen);
  }

  function renderTissueGL(params) {
    gl.viewport(0, 0, W, H);
    gl.useProgram(progTissue);
    const bind = (unit, t, name) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.uniform1i(gl.getUniformLocation(progTissue, name), unit);
    };
    bind(0, tex.hdab, 'uBase');
    bind(1, tex.heat, 'uHeat');
    bind(2, tex.sdf, 'uSdf');
    bind(3, tex.dab, 'uDab');
    bind(4, tex.tiers, 'uTiers');
    gl.uniform2f(gl.getUniformLocation(progTissue, 'uCenter'), params.cx, params.cy);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uZoom'), params.zoom);
    gl.uniform2f(
      gl.getUniformLocation(progTissue, 'uClickUv'),
      meta.hdab.simClickPt[0],
      meta.hdab.simClickPt[1],
    );
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uHeatAmt'), params.heatAmt ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uHeatRipple'), params.heatRipple ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uRingProgress'), params.ringProgress ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uRingFade'), params.ringFade ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uWipeDab'), params.wipeDab ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uWipeTiers'), params.wipeTiers ?? 0);
    gl.uniform1f(gl.getUniformLocation(progTissue, 'uDimBg'), params.dimBg ?? 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    ctx.drawImage(glCanvas, 0, 0);
  }

  function renderBlotGL(params) {
    gl.viewport(0, 0, W, H);
    gl.useProgram(progBlot);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex.blot);
    gl.uniform1i(gl.getUniformLocation(progBlot, 'uBlot'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tex.blotSat);
    gl.uniform1i(gl.getUniformLocation(progBlot, 'uSat'), 1);
    gl.uniform1f(gl.getUniformLocation(progBlot, 'uSweepX'), params.sweepX);
    gl.uniform1f(gl.getUniformLocation(progBlot, 'uGain'), params.gain);
    gl.uniform1f(gl.getUniformLocation(progBlot, 'uGamma'), params.gamma);
    gl.uniform1f(gl.getUniformLocation(progBlot, 'uHiloWipe'), params.hiloWipe);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    ctx.drawImage(glCanvas, 0, 0);
  }

  // Soft gradient scrim behind headline (NEVER a box!)
  function drawHeadline(headline, support, alpha, position = 'bottom-left', accentColor = '#fbbf24') {
    if (alpha <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = clamp01(alpha);

    if (position === 'bottom-left') {
      const g = ctx.createLinearGradient(0, H * 0.56, 0, H);
      g.addColorStop(0, 'rgba(6, 9, 15, 0)');
      g.addColorStop(0.55, 'rgba(6, 9, 15, 0.58)');
      g.addColorStop(1, 'rgba(6, 9, 15, 0.84)');
      ctx.fillStyle = g;
      ctx.fillRect(0, H * 0.56, W, H * 0.44);

      const slide = (1 - easeOut4(alpha)) * 22;
      const baseY = support ? H - 152 : H - 96;
      const headSize = headline.length > 30 ? 94 : 108;
      ctx.font = `700 ${headSize}px "Plus Jakarta Sans"`;
      ctx.fillStyle = '#f8fafc';
      ctx.shadowColor = 'rgba(0, 0, 0, 0.65)';
      ctx.shadowBlur = 24;
      ctx.fillText(headline, 86, baseY + slide, W - 172);

      if (support) {
        ctx.shadowBlur = 14;
        ctx.font = '600 48px "Plus Jakarta Sans"';
        ctx.fillStyle = accentColor;
        ctx.fillText(support, 90, baseY + 66 + slide);
      }
    } else if (position === 'top-left') {
      const g = ctx.createLinearGradient(0, 0, 0, H * 0.36);
      g.addColorStop(0, 'rgba(6, 9, 15, 0.82)');
      g.addColorStop(0.65, 'rgba(6, 9, 15, 0.42)');
      g.addColorStop(1, 'rgba(6, 9, 15, 0)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H * 0.36);

      const slide = (1 - easeOut4(alpha)) * 18;
      ctx.font = '700 108px "Plus Jakarta Sans"';
      ctx.fillStyle = '#f8fafc';
      ctx.shadowColor = 'rgba(0, 0, 0, 0.65)';
      ctx.shadowBlur = 22;
      ctx.fillText(headline, 86, 148 + slide);

      if (support) {
        ctx.shadowBlur = 14;
        ctx.font = '600 46px "Plus Jakarta Sans"';
        ctx.fillStyle = accentColor;
        ctx.fillText(support, 90, 212 + slide);
      }
    }
    ctx.restore();
  }

  function drawWandContour(progress, alpha, cx, cy, zoom) {
    if (progress <= 0.001 || alpha <= 0.001 || wandPts.length < 3) return;
    const targetDist = clamp01(progress) * wandTotalLen;
    ctx.save();
    ctx.globalAlpha = clamp01(alpha);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const tracePath = () => {
      ctx.beginPath();
      const [sx0, sy0] = tissueUvToScreen(wandPts[0][0], wandPts[0][1], cx, cy, zoom);
      ctx.moveTo(sx0, sy0);
      let tip = [sx0, sy0];
      for (let i = 1; i <= wandPts.length; i++) {
        const prevD = wandCum[i - 1];
        const nextD = wandCum[i];
        const a = wandPts[i - 1];
        const b = wandPts[i % wandPts.length];
        if (nextD <= targetDist) {
          const [sx, sy] = tissueUvToScreen(b[0], b[1], cx, cy, zoom);
          ctx.lineTo(sx, sy);
          tip = [sx, sy];
        } else {
          const frac = (targetDist - prevD) / Math.max(1e-6, nextD - prevD);
          const u = lerp(a[0], b[0], frac);
          const v = lerp(a[1], b[1], frac);
          const [sx, sy] = tissueUvToScreen(u, v, cx, cy, zoom);
          ctx.lineTo(sx, sy);
          tip = [sx, sy];
          break;
        }
      }
      return tip;
    };

    // Optical bloom pass on contour ONLY (never on tissue!)
    tracePath();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.42)';
    ctx.lineWidth = 14;
    ctx.shadowColor = '#22d3ee';
    ctx.shadowBlur = 26;
    ctx.stroke();

    // Crisp bright cyan core
    const tip = tracePath();
    ctx.strokeStyle = '#67e8f9';
    ctx.lineWidth = 4.5;
    ctx.shadowBlur = 10;
    ctx.stroke();

    // Leading optical spark while tracing
    if (progress < 0.99) {
      ctx.beginPath();
      ctx.arc(tip[0], tip[1], 10, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.shadowColor = '#22d3ee';
      ctx.shadowBlur = 28;
      ctx.fill();
    }
    ctx.restore();
  }

  function drawPointerCursor(x, y, clickPulse, alpha) {
    if (alpha <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = clamp01(alpha);

    // Click ripple rings
    if (clickPulse > 0 && clickPulse < 1) {
      const r = 12 + easeOut4(clickPulse) * 95;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(251, 191, 36, ${(1 - clickPulse) * 0.9})`;
      ctx.lineWidth = 4;
      ctx.stroke();
    }

    // Crisp optical pointer reticle
    ctx.translate(x, y);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, 34);
    ctx.lineTo(9, 26);
    ctx.lineTo(16, 40);
    ctx.lineTo(22, 37);
    ctx.lineTo(15, 23);
    ctx.lineTo(26, 23);
    ctx.closePath();
    ctx.fillStyle = '#ffffff';
    ctx.shadowColor = 'rgba(0,0,0,0.65)';
    ctx.shadowBlur = 10;
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.restore();
  }

  function drawCoverImage(img, zoom = 1.0, cx = 0.5, cy = 0.5, alpha = 1.0) {
    ctx.save();
    ctx.globalAlpha = clamp01(alpha);
    const imgAspect = img.width / img.height;
    const canvasAspect = W / H;
    let drawW, drawH;
    if (imgAspect > canvasAspect) {
      drawH = H * zoom;
      drawW = drawH * imgAspect;
    } else {
      drawW = W * zoom;
      drawH = drawW / imgAspect;
    }
    const dx = W * 0.5 - cx * drawW;
    const dy = H * 0.5 - cy * drawH;
    ctx.drawImage(img, dx, dy, drawW, drawH);
    ctx.restore();
    return { dx, dy, drawW, drawH };
  }

  // ===== INTRO: "First Light" (lives inside studio(); it is serialized with toString) =====
  if (!gl.getExtension('EXT_color_buffer_float')) throw Error('Need EXT_color_buffer_float');
  const PSF_PX = 2.6;      // screen px per optical unit v. Airy first zero (v = 3.83) = 10 px
  const Z0 = 52;           // defocus at frame 0, optical units u. Disc radius = 52 * 2.6 = 135 px
  const HERO = { x: W * 0.5, y: 430, zoom: 1.3 };
  const ICON = 208;

  // Scalar diffraction PSF: h(v,u) = |2 * int_0^1 J0(v p) exp(i u p^2 / 2) p dp|^2
  const LUT_V = 512, LUT_U = 256, V_MAX = 104, U_MAX = 84;
  const psfLut = (() => {
    const NQ = 161;
    const J0 = (x) => {
      if (x < 8) {
        const y = x * x;
        return (57568490574 + y * (-13362590354 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 - y * 184.9052456))))) /
          (57568490411 + y * (1029532985 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y)))));
      }
      const z = 8 / x, y = z * z, a = x - 0.785398164;
      return Math.sqrt(0.636619772 / x) * (Math.cos(a) * (1 + y * (-0.001098628627 + y * 0.00002734510407)) -
        z * Math.sin(a) * (-0.01562499995 + y * 0.0001430488765));
    };
    const rho = Array.from({ length: NQ }, (_, i) => i / (NQ - 1));
    const wt = rho.map((p, i) => (2 * p * (i === 0 || i === NQ - 1 ? 1 : i % 2 ? 4 : 2)) / (3 * (NQ - 1)));
    const bes = new Float32Array(LUT_V * NQ);
    for (let i = 0; i < LUT_V; i++)
      for (let q = 0; q < NQ; q++) bes[i * NQ + q] = J0((i / (LUT_V - 1)) * V_MAX * rho[q]) * wt[q];
    const out = new Float32Array(LUT_V * LUT_U);
    for (let j = 0; j < LUT_U; j++) {
      const u = (j / (LUT_U - 1)) * U_MAX;
      const c = rho.map((p) => Math.cos(0.5 * u * p * p));
      const s = rho.map((p) => Math.sin(0.5 * u * p * p));
      for (let i = 0; i < LUT_V; i++) {
        let re = 0, im = 0;
        for (let q = 0; q < NQ; q++) { const b = bes[i * NQ + q]; re += b * c[q]; im += b * s[q]; }
        out[j * LUT_V + i] = re * re + im * im;
      }
    }
    return out;
  })();
  const rawTex = (internal, w, h, format, type, data, filter = gl.LINEAR) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
    return t;
  };
  const texPsf = rawTex(gl.R16F, LUT_V, LUT_U, gl.RED, gl.FLOAT, psfLut);
  const texBeads = rawTex(gl.RGBA16F, W, H, gl.RGBA, gl.HALF_FLOAT, null);
  const fboBeads = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fboBeads);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texBeads, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error('Bead FBO incomplete');
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const texDabMip = mkTex(imgs.dab, false);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.MIRRORED_REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.MIRRORED_REPEAT);

  // Emitters: amber at the engine's object centroids in the DAB glands, aqua at hematoxylin peaks
  // picked below. Decorative placement on real tissue, not a segmentation claim. Index 0 = click point.
  const beads = (() => {
    const c = mkCanvas(512, 512), x = c.getContext('2d');
    x.drawImage(imgs.hdab, 0, 0);
    const px = x.getImageData(0, 0, 512, 512).data;
    const hash = (i) => { const s = Math.sin(i * 127.1 + 11.7) * 43758.5453; return s - Math.floor(s); };
    const rows = [[meta.hdab.simClickPt[0], meta.hdab.simClickPt[1], 0, 0.85, 1, 1]];
    meta.hdab.nuclei.forEach((n, i) => {
      let r = 0, b = 0;
      for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
        const k = 4 * (Math.min(511, Math.max(0, Math.round(n.y * 512) + dy)) * 512 +
          Math.min(511, Math.max(0, Math.round(n.x * 512) + dx)));
        r += px[k]; b += px[k + 2];
      }
      const amber = clamp01((r / Math.max(1, b) - 0.92) / 0.45);
      rows.push([n.x, n.y, (hash(i) - 0.5) * 0.36, 0.05 + 1.15 * Math.pow(hash(i + 999), 5), amber, 0]);
    });
    // Blue stromal nuclei: greedy peaks of the smoothed hematoxylin channel, min 13 px apart.
    const hc = mkCanvas(512, 512), hx = hc.getContext('2d');
    hx.filter = 'blur(2.5px)';
    hx.drawImage(imgs.dab, 0, 0);
    const hp = hx.getImageData(0, 0, 512, 512).data, cand = [];
    for (let y = 4; y < 508; y++) for (let q = 4; q < 508; q++) {
      const k = 4 * (y * 512 + q), v = hp[k + 2];
      if (hp[k] < 70 && v > 50 && v >= hp[k - 2] && v >= hp[k + 6] && v >= hp[k + 2 - 2048] && v >= hp[k + 2 + 2048]) cand.push([v, q, y]);
    }
    cand.sort((a, b) => b[0] - a[0]);
    const kept = [];
    for (const [v, q, y] of cand) {
      if (kept.every((o) => Math.hypot(o[0] - q, o[1] - y) > 13)) {
        const i = kept.push([q, y]);
        rows.push([q / 512, y / 512, (hash(i + 77) - 0.5) * 0.36, 0.10 + 1.25 * Math.pow(hash(i + 555), 3), 0, 0]);
      }
    }
    return { n: rows.length, data: new Float32Array(rows.flat()) };
  })();
  const vaoBeads = gl.createVertexArray();
  gl.bindVertexArray(vaoBeads);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, beads.data, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 24, 0);
  gl.vertexAttribDivisor(0, 1);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 24, 16);
  gl.vertexAttribDivisor(1, 1);
  gl.bindVertexArray(null);

  const progBeads = link(`#version 300 es
    layout(location=0) in vec4 aBead;   // uv.xy, relative axial offset, weight
    layout(location=1) in vec2 aTint;   // amber 0..1, hero flag
    uniform vec2 uCenter; uniform float uZoom, uZ, uPsfPx;
    out vec2 vPx; flat out float vZ; flat out vec3 vCol;
    void main() {
      vec2 q = vec2((gl_VertexID & 1) * 2 - 1, ((gl_VertexID >> 1) & 1) * 2 - 1);
      vZ = uZ * (1.0 + aBead.z);
      float ext = (abs(vZ) * 1.12 + 16.0) * uPsfPx;
      vec2 s = 0.5 + (aBead.xy - uCenter) * uZoom * vec2(1.0, 16.0 / 9.0);
      vPx = q * ext;
      vec2 p = s + vPx / vec2(1920.0, 1080.0);
      // Partial energy conservation: the disc dims as it grows, but never to black.
      float gain = pow(1.0 + 0.25 * vZ * vZ, 0.90);
      vCol = mix(vec3(0.34, 0.92, 1.0), vec3(1.0, 0.60, 0.22), aTint.x) * aBead.w * gain;
      gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    }`, `#version 300 es
    precision highp float;
    in vec2 vPx; flat in float vZ; flat in vec3 vCol; out vec4 o;
    uniform sampler2D uPsf; uniform float uPsfPx, uAxialCA;
    float psf(float r, float z, float lam) {      // lam = wavelength / 530 nm
      return texture(uPsf, vec2(r / (uPsfPx * lam) / 104.0, abs(z) / lam / 84.0)).r;
    }
    void main() {
      float r = length(vPx);
      vec3 h = vec3(psf(r, vZ * (1.0 + uAxialCA), 620.0 / 530.0),
                    psf(r, vZ, 1.0),
                    psf(r, vZ * (1.0 - uAxialCA), 460.0 / 530.0));
      o = vec4(h * vCol, 1.0);
    }`);

  const progIntro = link(vsSrc, `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 fragColor;
    uniform sampler2D uBase, uDab, uBeads;
    uniform vec2 uCenter, uHeroPx;
    uniform float uZoom, uBlurPx, uAxialCA, uIrisR, uIrisRot, uBeadAmt, uFieldGain, uScrim;
    ${fsTissueSrc.slice(fsTissueSrc.indexOf('vec3 sampleCrisp'), fsTissueSrc.indexOf('void main()'))}
    const float PI = 3.14159265;
    vec2 toUv(vec2 px) { return uCenter + (px / vec2(1920.0, 1080.0) - 0.5) * vec2(1.0, 0.5625) / uZoom; }
    vec3 grade(vec3 t) {                          // DAB OD -> amber light, hematoxylin OD -> aqua light
      float dab = clamp((t.r - 0.055) / 0.933, 0.0, 1.0);
      float hem = clamp((t.b - 0.110) / 0.255, 0.0, 1.0);
      return vec3(1.0, 0.50, 0.10) * pow(dab, 1.5) * 1.25 + vec3(0.05, 0.42, 0.50) * pow(hem, 1.4) * 0.75
           + vec3(0.020, 0.024, 0.026);
    }
    vec3 field(vec2 px) {
      if (uBlurPx < 0.75) return grade(sampleCrisp(uDab, toUv(px)));
      float lod = max(0.0, log2(uBlurPx * 0.18 * 512.0 * 1.0 / (1920.0 * uZoom)) + 0.5);
      vec3 a = vec3(0.0);
      for (int i = 0; i < 96; i++) {              // golden-angle disc, one radius per wavelength
        float k = sqrt((float(i) + 0.5) / 96.0), th = float(i) * 2.39996323;
        vec2 d = vec2(cos(th), sin(th)) * k * uBlurPx;
        a.r += grade(textureLod(uDab, toUv(px + d * (1.0 + uAxialCA)), lod).rgb).r;
        a.g += grade(textureLod(uDab, toUv(px + d), lod).rgb).g;
        a.b += grade(textureLod(uDab, toUv(px + d * (1.0 - uAxialCA)), lod).rgb).b;
      }
      return mix(grade(sampleCrisp(uDab, toUv(px))), a / 96.0, smoothstep(0.75, 5.0, uBlurPx));
    }
    float iris(vec2 p) {                          // regular 9-blade polygon, returns apothem distance
      float n = 2.0 * PI / 9.0, a = atan(p.y, p.x) - uIrisRot;
      return length(p) * cos(mod(a + 0.5 * n, n) - 0.5 * n);
    }
    void main() {
      vec2 px = vUv * vec2(1920.0, 1080.0);
      vec2 c = (vUv - 0.5) * 1.35;
      float vig = 1.0 - 0.16 * dot(c, c);         // identical to progTissue
      vec3 col = vec3(0.0);
      if (uIrisR < 2400.0) {
        vec3 lin = field(px) * uFieldGain + texture(uBeads, vec2(vUv.x, 1.0 - vUv.y)).rgb * uBeadAmt;
        vec2 sp = (px - vec2(960.0, 520.0)) / vec2(760.0, 420.0);
        lin *= 1.0 - uScrim * exp(-dot(sp, sp) * 1.4);
        col = pow(1.0 - exp(-lin * 1.55), vec3(1.0 / 2.2)) * vig;
      }
      if (uIrisR > 0.0) {
        float d = iris(px - uHeroPx);
        float ca = 0.8 + 2.4 * smoothstep(0.0, 260.0, uIrisR);
        vec3 m = smoothstep(vec3(1.4), vec3(-1.4), vec3(d) - uIrisR - vec3(-ca, 0.0, ca));
        vec3 bf = sampleCrisp(uBase, clamp(toUv(px), 0.002, 0.998)) * vig;
        col = mix(col, bf, m);
        float out1 = max(0.0, d - uIrisR);
        col += vec3(1.0, 0.93, 0.80) * exp(-out1 * 0.045) * 0.30 * (1.0 - m.g);   // glare off the blades
      }
      fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }`);

  const heroUv = meta.hdab.simClickPt;
  const heroEnd = tissueUvToScreen(heroUv[0], heroUv[1], 0.52, 0.62, 1.08);
  // Camera is solved from "where is the hero on screen", so the click point never leaves its mark.
  function introCamera(k) {
    if (k >= 1) return { cx: 0.52, cy: 0.62, zoom: 1.08, hx: heroEnd[0], hy: heroEnd[1] };
    const hx = lerp(HERO.x, heroEnd[0], k), hy = lerp(HERO.y, heroEnd[1], k), zoom = lerp(HERO.zoom, 1.08, k);
    return { hx, hy, zoom, cx: heroUv[0] - (hx / W - 0.5) / zoom, cy: heroUv[1] - (hy / H - 0.5) / (zoom * (W / H)) };
  }
  function renderIntroGL(p) {
    const set = (prog) => (n, ...v) => gl['uniform' + v.length + 'f'](gl.getUniformLocation(prog, n), ...v);
    const bind = (prog, unit, t, n) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.uniform1i(gl.getUniformLocation(prog, n), unit);
    };
    gl.viewport(0, 0, W, H);
    bind0();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboBeads);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(progBeads);
    let u = set(progBeads);
    bind(progBeads, 0, texPsf, 'uPsf');
    u('uCenter', p.cx, p.cy); u('uZoom', p.zoom); u('uZ', p.z); u('uPsfPx', PSF_PX); u('uAxialCA', 0.11);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.bindVertexArray(vaoBeads);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, beads.n);
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    gl.useProgram(progIntro);
    u = set(progIntro);
    bind(progIntro, 0, tex.hdab, 'uBase');
    bind(progIntro, 1, texDabMip, 'uDab');
    bind(progIntro, 2, texBeads, 'uBeads');
    u('uCenter', p.cx, p.cy); u('uHeroPx', p.hx, p.hy); u('uZoom', p.zoom);
    u('uBlurPx', Math.abs(p.z) * PSF_PX); u('uAxialCA', 0.11);
    u('uIrisR', p.irisR ?? 0); u('uIrisRot', p.irisRot ?? 0);
    u('uBeadAmt', p.beadAmt); u('uFieldGain', p.fieldGain); u('uScrim', p.scrim ?? 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    ctx.drawImage(glCanvas, 0, 0);
  }
  function bind0() { for (let i = 0; i < 5; i++) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, null); } }

  // Fine-focus knob: moving at t = 0, overshoots focus by 6 units, settles.
  function focusZ(t) {
    if (t < 0.96) return lerp(Z0, -6, 1 - Math.pow(1 - t / 0.96, 1.5));
    return lerp(-6, 0, smooth(0.96, 1.20, t));
  }
  function drawFocalPixel(x, y, size, alpha) {      // same geometry as the amber cell in icon.svg
    if (alpha <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = clamp01(alpha);
    ctx.shadowColor = 'rgba(120, 53, 15, 0.55)';
    ctx.shadowBlur = 8;
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.roundRect(x - size / 2, y - size / 2, size, size, size * 0.24);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = size * 0.17;
    ctx.stroke();
    ctx.restore();
  }
  function renderIntro(t) {
    const cam = introCamera(smooth(2.07, 2.71, t));
    const z = focusZ(t);
    const open = clamp01((t - 1.95) / 0.70);
    const irisR = open <= 0 ? 0 : 1400 * Math.pow(open, 2.4);
    const irisRot = 0.17 + open * 0.5;
    const near = 1 - clamp01(Math.abs(z) / Z0);
    const settle = smooth(0.78, 1.12, t);
    renderIntroGL({
      ...cam, z, irisR, irisRot,
      beadAmt: lerp(0.54, 0.40, near) * (1 - 0.35 * settle),
      fieldGain: lerp(0.42, 0.95, smooth(0.35, 0.95, near)) * (1 - 0.34 * settle),
      scrim: 0.62 * settle,
    });
    // Lockup resolves on the same focus move, then the diaphragm wipes it from its own centre pixel.
    const a = smooth(0.80, 1.06, t);
    if (a > 0.01 && irisR < 1400) {
      ctx.save();
      if (irisR > 0) {
        const R = irisR / Math.cos(Math.PI / 9);
        ctx.beginPath();
        ctx.rect(0, 0, W, H);
        for (let i = 0; i <= 9; i++) {
          const th = irisRot + (i + 0.5) * ((2 * Math.PI) / 9);
          ctx[i ? 'lineTo' : 'moveTo'](cam.hx + R * Math.cos(th), cam.hy + R * Math.sin(th));
        }
        ctx.clip('evenodd');
      }
      const soft = (1 - smooth(0.80, 1.18, t)) * 22;
      ctx.globalAlpha = a * (1 - smooth(2.10, 2.19, t));
      ctx.filter = soft > 0.3 ? `blur(${soft.toFixed(2)}px)` : 'none';
      const s = ICON * (1 + 0.10 * (1 - easeOut4((t - 0.80) / 0.42)));
      ctx.drawImage(imgs.icon, HERO.x - s / 2, HERO.y - s / 2, s, s);
      ctx.globalAlpha = a * (1 - smooth(1.92, 2.08, t));
      ctx.textAlign = 'center';
      ctx.font = '700 168px "Plus Jakarta Sans"';
      ctx.fillStyle = '#f8fafc';
      ctx.shadowColor = 'rgba(0,0,0,0.55)';
      ctx.shadowBlur = 30;
      ctx.fillText('Pixelogy', W * 0.5, 712);
      ctx.restore();
    }
    if (t >= 1.85) drawFocalPixel(cam.hx, cam.hy, (ICON * 46) / 512, smooth(1.85, 1.93, t));
  }
  // Loop tail: endcard field racks out until it is pixel-identical to renderIntro(0).
  function renderLoopTail(k) {
    const cam = introCamera(0);
    renderIntroGL({ ...cam, z: Z0 * k, beadAmt: lerp(0.40, 0.54, k), fieldGain: lerp(0.42, 0.95, smooth(0.35, 0.95, 1 - k)) });
  }
  // ===== END INTRO =====

  function renderFrame(T) {
    ctx.fillStyle = '#070a10';
    ctx.fillRect(0, 0, W, H);
    if (T < INTRO) return renderIntro(T);
    const t = T - INTRO; // every beat below keeps its original local time

    // =========================================================================
    // BEATS 1-4 (0.0s - 12.5s): UNBROKEN REAL H-DAB TISSUE SEQUENCE
    // =========================================================================
    if (t < 12.65) {
      // Smooth continuous camera choreography across Beats 1-4:
      // Frame 0 starts centered nicely framing the glands (cx=0.52, cy=0.62, zoom=1.08)
      // Gently pushes in on the lower-right gland during wand & distance rings, then relaxes for stain wipe
      const push1 = smooth(0.0, 3.0, t);
      const push2 = smooth(3.0, 5.5, t);
      const pull4 = smooth(9.0, 10.6, t);
      const cx = lerp(0.52, 0.58, push1 * 0.5 + push2 * 0.5) - pull4 * 0.06;
      const cy = lerp(0.62, 0.78, push1 * 0.28 + push2 * 0.72) - pull4 * 0.16;
      const zoom = lerp(1.08, 1.22, push1 * 0.35 + push2 * 0.65) - pull4 * 0.12;

      // Beat 1: Similarity heatmap reveal from click at 0.35s, recedes cleanly at 3.0-3.5s
      const heatIn = smooth(0.35, 0.55, t);
      const heatOut = 1.0 - smooth(2.95, 3.55, t);
      const heatAmt = heatIn * heatOut;
      const heatRipple = easeOut4((t - 0.35) / 1.15) * 1.15;

      // Beat 3: Signed distance rings pulse outward 5.5-9.0s, recede cleanly at 8.85-9.25s
      const ringProgress = clamp01((t - 5.55) / 1.85);
      const ringFade = smooth(5.45, 5.75, t) * (1.0 - smooth(8.85, 9.25, t));

      // Beat 4: Optical laser stain-separation & 4-tier wipes (9.0-12.5s)
      const wipeDab = smooth(9.15, 10.35, t);
      const wipeTiers = smooth(10.85, 11.95, t);

      renderTissueGL({
        cx,
        cy,
        zoom,
        heatAmt,
        heatRipple,
        ringProgress,
        ringFade,
        wipeDab,
        wipeTiers,
        dimBg: 0,
      });

      // Beat 1 cursor arrives & clicks at 0.35s
      if (t < 1.9) {
        const [tx, ty] = tissueUvToScreen(meta.hdab.simClickPt[0], meta.hdab.simClickPt[1], cx, cy, zoom);
        // Intro's amber focal pixel is the click target; the click consumes it.
        drawFocalPixel(tx, ty, ((ICON * 46) / 512) * (1 + 0.7 * smooth(0.35, 0.55, t)), 1 - smooth(0.35, 0.55, t));
        const move = easeOut4(t / 0.35);
        const px = lerp(tx + 170, tx, move);
        const py = lerp(ty + 110, ty, move);
        const clickPulse = clamp01((t - 0.35) / 0.65);
        const curAlpha = smooth(0.0, 0.12, t) * (1.0 - smooth(1.25, 1.85, t));
        drawPointerCursor(px, py, t >= 0.35 ? clickPulse : 0, curAlpha);
      }

      // Beat 2: Smart Tissue Wand cyan contour draws around gland in 0.75s, stays visible through Beat 3
      if (t >= 3.1 && t <= 9.25) {
        const wandProg = easeOut4((t - 3.25) / 0.85);
        const wandAlpha = smooth(3.15, 3.3, t) * (1.0 - smooth(8.85, 9.2, t));
        drawWandContour(wandProg, wandAlpha, cx, cy, zoom);
      }

      // Headlines (108px, <= 2 elements per beat, >= 1.2s stillness!)
      if (t < 3.0) {
        const a = smooth(0.0, 0.25, t) * (1.0 - smooth(2.65, 2.98, t));
        drawHeadline('Click one gland. Find the rest.', null, a, 'bottom-left');
      } else if (t < 5.5) {
        const a = smooth(3.05, 3.35, t) * (1.0 - smooth(5.15, 5.48, t));
        drawHeadline('Outline it in one click.', null, a, 'bottom-left', '#67e8f9');
      } else if (t < 9.0) {
        const a = smooth(5.55, 5.85, t) * (1.0 - smooth(8.6, 8.95, t));
        drawHeadline(
          'Measure from the margin out.',
          '6 concentric signed distance bands · exact EDT',
          a,
          'bottom-left',
          '#fbbf24',
        );
      } else if (t < 12.65) {
        const a = smooth(9.1, 9.4, t) * (1.0 - smooth(12.15, 12.55, t));
        const stageLabel =
          t < 10.85 ? 'Beer-Lambert DAB optical density' : '4-tier DAB positivity map';
        drawHeadline('Separate stains. Score tissue.', stageLabel, a, 'bottom-left', '#fbbf24');
      }
    }

    // =========================================================================
    // BEAT 5 (12.5s - 16.0s): FROM TISSUE TO SINGLE CELLS (BPAE -> BBBC039 U2OS GRAPH)
    // =========================================================================
    if (t >= 12.25 && t < 16.2) {
      const enter = smooth(12.25, 12.75, t);
      const exit = 1.0 - smooth(15.8, 16.18, t);
      const alpha = enter * exit;
      const splitWipe = smooth(13.85, 14.55, t);

      ctx.save();
      ctx.globalAlpha = alpha;

      // Full-bleed BPAE fluorescent cells with subtle optical push-in + detected puncta
      const bZoom = lerp(1.04, 1.12, clamp01((t - 12.5) / 2.2));
      const bRect = drawCoverImage(imgs.bpae, bZoom, 0.5, 0.5, 1.0);
      if (splitWipe < 0.99) {
        const pAlpha = smooth(12.75, 13.3, t) * (1.0 - splitWipe);
        ctx.save();
        ctx.globalAlpha = alpha * pAlpha * 0.92;
        for (const p of meta.bpae.puncta) {
          const px = bRect.dx + p.x * bRect.drawW;
          const py = bRect.dy + p.y * bRect.drawH;
          ctx.beginPath();
          ctx.arc(px, py, 5.5, 0, Math.PI * 2);
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
        ctx.restore();
      }

      // Smooth vertical wipe into 16-bit BBBC039 U2OS segmented nuclei + growing k-NN neighbor graph
      if (splitWipe > 0.001) {
        const wipeX = splitWipe * W;
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, wipeX, H);
        ctx.clip();

        const uZoom = lerp(1.02, 1.08, clamp01((t - 13.9) / 2.1));
        const uRect = drawCoverImage(imgs.u2os, uZoom, 0.5, 0.5, 1.0);

        // Grow spatial neighbor graph edges outward from center
        const graphProg = easeOut4((t - 14.15) / 1.15);
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.72)';
        ctx.lineWidth = 2.6;
        ctx.shadowColor = 'rgba(251, 191, 36, 0.65)';
        ctx.shadowBlur = 10;
        for (const [i, j] of meta.u2os.edges) {
          const a = meta.u2os.nodes[i];
          const b = meta.u2os.nodes[j];
          const dCenter = Math.hypot((a.x + b.x) * 0.5 - 0.5, (a.y + b.y) * 0.5 - 0.5);
          if (dCenter > graphProg * 0.85) continue;
          const ax = uRect.dx + a.x * uRect.drawW;
          const ay = uRect.dy + a.y * uRect.drawH;
          const bx = uRect.dx + b.x * uRect.drawW;
          const by = uRect.dy + b.y * uRect.drawH;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#fef08a';
        for (const n of meta.u2os.nodes) {
          const dCenter = Math.hypot(n.x - 0.5, n.y - 0.5);
          if (dCenter > graphProg * 0.85) continue;
          ctx.beginPath();
          ctx.arc(uRect.dx + n.x * uRect.drawW, uRect.dy + n.y * uRect.drawH, 4.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();

        // Optical wipe seam
        if (splitWipe < 0.99) {
          ctx.save();
          ctx.strokeStyle = '#67e8f9';
          ctx.lineWidth = 4;
          ctx.shadowColor = '#22d3ee';
          ctx.shadowBlur = 22;
          ctx.beginPath();
          ctx.moveTo(wipeX, 0);
          ctx.lineTo(wipeX, H);
          ctx.stroke();
          ctx.restore();
        }
      }

      ctx.restore();

      const headA = smooth(12.6, 12.9, t) * (1.0 - smooth(15.65, 15.98, t));
      const sub =
        t < 14.2
          ? 'Fluorescence puncta'
          : `${meta.u2os.objectCount} segmented nuclei · ${meta.u2os.edges.length} neighbor edges`;
      drawHeadline('From tissue to single cells.', sub, headA, 'bottom-left', '#67e8f9');
    }

    // =========================================================================
    // BEAT 6 (16.0s - 19.0s): DISPLAY != QUANTIFICATION + HILO SATURATION FIREWALL
    // =========================================================================
    if (t >= 15.95 && t < 19.15) {
      const enter = smooth(15.95, 16.25, t);
      const exit = 1.0 - smooth(18.85, 19.15, t);
      const sweepX = smooth(16.15, 17.55, t);
      // Display gain/gamma swings dramatically while quantitative area readout stays locked!
      const phase = clamp01((t - 16.15) / 1.40);
      const gain = t < 17.55 ? 0.55 + Math.sin(phase * Math.PI * 1.65) * 1.55 + 1.1 : 1.55;
      const gamma = t < 17.55 ? 0.42 + (1 - Math.cos(phase * Math.PI * 1.4)) * 0.55 : 0.72;
      const hiloWipe = smooth(17.55, 18.25, t);

      ctx.save();
      ctx.globalAlpha = enter * exit;
      renderBlotGL({ sweepX, gain, gamma, hiloWipe });

      // Crisp locked quantitative readout floating cleanly at top-right (zero box, phone-legible!)
      ctx.textAlign = 'right';
      ctx.font = '500 38px "Geist Mono"';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('DEMO 16-BIT BLOT · RAW QUANTIFICATION', W - 86, 106);

      ctx.font = '700 64px "Geist Mono"';
      ctx.fillStyle = '#38bdf8';
      ctx.shadowColor = 'rgba(56, 189, 248, 0.45)';
      ctx.shadowBlur = 16;
      ctx.fillText(
        `Lane 1: ${meta.blot.lane0Area.toLocaleString('en-US')} (locked)`,
        W - 86,
        178,
      );

      ctx.shadowBlur = 0;
      ctx.font = '500 38px "Geist Mono"';
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(`Display gain: ${gain.toFixed(2)}x  ·  gamma: ${gamma.toFixed(2)}`, W - 86, 236);

      if (hiloWipe > 0.25) {
        const ha = smooth(17.65, 18.0, t);
        ctx.globalAlpha = enter * exit * ha;
        ctx.font = '700 54px "Geist Mono"';
        ctx.fillStyle = '#ff2a8a';
        ctx.shadowColor = 'rgba(255, 42, 138, 0.65)';
        ctx.shadowBlur = 18;
        ctx.fillText(`HiLo: ${meta.blot.saturatedPixels} clipped px`, W - 86, 304);
      }
      ctx.textAlign = 'left';
      ctx.restore();

      const headA = smooth(16.1, 16.38, t) * (1.0 - smooth(18.7, 19.0, t));
      const sub =
        t < 17.6
          ? 'Contrast changes display only, never raw measurements'
          : 'Pre-interpolation HiLo flags clipped pixels immediately';
      drawHeadline(
        'Display != Quantification',
        sub,
        headA,
        'bottom-left',
        t < 17.6 ? '#38bdf8' : '#ff4da6',
      );
    }

    // =========================================================================
    // BEAT 7 (19.0s - 22.0s): CATCH REUSED PANELS BEFORE REVIEW (90-DEG DUPLICATE LOCK)
    // =========================================================================
    if (t >= 18.95 && t < 22.15) {
      const enter = smooth(18.95, 19.25, t);
      const exit = 1.0 - smooth(21.85, 22.15, t);
      const alpha = enter * exit;
      const scanY = smooth(19.15, 20.1, t);
      const rotProg = easeOut4((t - 20.15) / 0.85);
      const lockAlpha = smooth(20.9, 21.15, t);

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = '#070b12';
      ctx.fillRect(0, 0, W, H);

      const panelSize = 620;
      const py = 96;
      const leftX = W * 0.5 - panelSize - 44;
      const rightX = W * 0.5 + 44;

      // Left panel (Fig 2A)
      ctx.drawImage(imgs.dupA, leftX, py, panelSize, panelSize);

      // Right panel (Fig 4C): starts rotated 90 deg CW (as in dupB), smoothly rotates -90 deg to align!
      ctx.save();
      const rcx = rightX + panelSize * 0.5;
      const rcy = py + panelSize * 0.5;
      ctx.translate(rcx, rcy);
      ctx.rotate(-rotProg * Math.PI * 0.5);
      ctx.drawImage(imgs.dupB, -panelSize * 0.5, -panelSize * 0.5, panelSize, panelSize);
      ctx.restore();

      // Clean panel labels above images
      ctx.font = '600 34px "Geist Mono"';
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText('Fig 2A · Vehicle', leftX, py - 24);
      ctx.fillText(
        rotProg > 0.5 ? 'Fig 4C · Rotated -90° (Match)' : 'Fig 4C · Treated',
        rightX,
        py - 24,
      );

      // Optical scan beam sweeping down both panels
      if (scanY > 0.01 && scanY < 0.99) {
        const sy = py + scanY * panelSize;
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 4;
        ctx.shadowColor = '#38bdf8';
        ctx.shadowBlur = 24;
        ctx.beginPath();
        ctx.moveTo(leftX - 18, sy);
        ctx.lineTo(rightX + panelSize + 18, sy);
        ctx.stroke();
        ctx.shadowBlur = 0;
      }

      // Red integrity lock borders + real NCC readout once aligned
      if (lockAlpha > 0.01) {
        ctx.save();
        ctx.globalAlpha = alpha * lockAlpha;
        ctx.strokeStyle = '#fb7185';
        ctx.lineWidth = 6;
        ctx.shadowColor = '#f43f5e';
        ctx.shadowBlur = 28;
        ctx.strokeRect(leftX, py, panelSize, panelSize);
        ctx.strokeRect(rightX, py, panelSize, panelSize);

        // Connecting match line
        ctx.beginPath();
        ctx.moveTo(leftX + panelSize, py + panelSize * 0.5);
        ctx.lineTo(rightX, py + panelSize * 0.5);
        ctx.stroke();

        ctx.font = '700 36px "Geist Mono"';
        ctx.fillStyle = '#fda4af';
        ctx.textAlign = 'center';
        ctx.fillText(
          `DEMO · 90° DUPLICATE · NCC ${meta.scanner.topNcc.toFixed(3)} · LOCAL SCAN`,
          W * 0.5,
          py + panelSize + 52,
        );
        ctx.textAlign = 'left';
        ctx.restore();
      }
      ctx.restore();

      const headA = smooth(19.1, 19.38, t) * (1.0 - smooth(21.7, 22.0, t));
      drawHeadline('Catch reused panels before review.', null, headA, 'bottom-left', '#fda4af');
    }

    // =========================================================================
    // BEAT 8 (22.0s - 25.0s): YOUR AGENT CAN RUN IT TOO (51 LOCAL MCP TOOLS · SLURM READY)
    // =========================================================================
    if (t >= 21.95 && t < 25.2) {
      const enter = smooth(21.95, 22.3, t);
      const exit = 1.0 - smooth(24.85, 25.18, t);
      const pulseStart = 23.35;
      const pulseProg = easeOut4((t - pulseStart) / 1.15);

      ctx.save();
      ctx.globalAlpha = enter * exit;
      renderTissueGL({
        cx: 0.44,
        cy: 0.62,
        zoom: 1.08,
        heatAmt: t >= pulseStart ? smooth(pulseStart, pulseStart + 0.25, t) : 0,
        heatRipple: pulseProg * 1.18,
        dimBg: 0.35,
      });

      // Soft left-side dark scrim for crisp zero-box MCP terminal stream
      const scrim = ctx.createLinearGradient(0, 0, W * 0.62, 0);
      scrim.addColorStop(0, 'rgba(6, 9, 15, 0.92)');
      scrim.addColorStop(0.75, 'rgba(6, 9, 15, 0.72)');
      scrim.addColorStop(1, 'rgba(6, 9, 15, 0)');
      ctx.fillStyle = scrim;
      ctx.fillRect(0, 0, W * 0.64, H);

      // Type on real pixelogy_find_similar_tissue MCP call & zero-pixel-egress JSON response
      const lines = [
        { txt: '> pixelogy_find_similar_tissue', col: '#38bdf8', t0: 22.15 },
        { txt: '  patchSize: 8, point: [300, 360]', col: '#cbd5e1', t0: 22.42 },
        { txt: '{', col: '#94a3b8', t0: 22.72 },
        { txt: `  "privacyTier": "${meta.mcp.privacyTier}",`, col: '#34d399', t0: 22.86 },
        { txt: `  "pixelDataEmitted": ${meta.mcp.pixelDataEmitted},`, col: '#34d399', t0: 23.02 },
        { txt: `  "matchedPatches": ${meta.mcp.topMatchCount},`, col: '#fbbf24', t0: 23.18 },
        { txt: `  "highSimilarity": ${meta.mcp.highSimilarityFraction}`, col: '#fbbf24', t0: 23.32 },
        { txt: '}', col: '#94a3b8', t0: 23.42 },
      ];
      ctx.font = '500 34px "Geist Mono"';
      lines.forEach((ln, idx) => {
        if (t < ln.t0) return;
        const chars = Math.min(ln.txt.length, Math.floor((t - ln.t0) * 85));
        ctx.fillStyle = ln.col;
        ctx.fillText(ln.txt.slice(0, chars), 90, 290 + idx * 54);
      });

      // Optical JSON pulse traveling from result into the tissue gland!
      if (t >= 23.25 && t <= 24.4) {
        const p = easeOut4((t - 23.25) / 0.55);
        const [tx, ty] = tissueUvToScreen(meta.hdab.simClickPt[0], meta.hdab.simClickPt[1], 0.44, 0.62, 1.08);
        const sx = 740;
        const sy = 590;
        const px = lerp(sx, tx, p);
        const py = lerp(sy, ty, p);
        ctx.strokeStyle = `rgba(251, 191, 36, ${(1 - p * 0.7) * 0.8})`;
        ctx.lineWidth = 4;
        ctx.shadowColor = '#fbbf24';
        ctx.shadowBlur = 20;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(px, py, 9, 0, Math.PI * 2);
        ctx.fillStyle = '#fef08a';
        ctx.fill();
        ctx.shadowBlur = 0;
      }

      ctx.restore();

      const headA = smooth(22.05, 22.35, t) * (1.0 - smooth(24.7, 25.0, t));
      drawHeadline(
        'Your agent can run it too.',
        `${meta.mcp.toolCount} local MCP tools · Slurm ready`,
        headA,
        'bottom-left',
        '#fbbf24',
      );
    }

    // =========================================================================
    // BEAT 9 (25.0s - 28.0s): ENDCARD -> RACK FOCUS OUT TO INTRO FRAME 0
    // =========================================================================
    if (t >= 24.95) {
      const enter = smooth(24.95, 25.35, t);
      const dimBg = 0.85;
      ctx.save();
      ctx.globalAlpha = enter;
      renderTissueGL({ cx: 0.52, cy: 0.62, zoom: 1.08, dimBg });

      // Soft radial optical focus scrim behind endcard text (no box!)
      {
        const rg = ctx.createRadialGradient(W * 0.5, H * 0.48, 80, W * 0.5, H * 0.48, 760);
        rg.addColorStop(0, `rgba(6, 9, 15, 0.72)`);
        rg.addColorStop(1, 'rgba(6, 9, 15, 0)');
        ctx.fillStyle = rg;
        ctx.fillRect(0, 0, W, H);
      }

      // Rack focus back out: crossfade to the in-focus field, then defocus onto intro frame 0.
      const tail = smooth(27.0, 27.4, t);
      if (tail > 0) {
        ctx.globalAlpha = tail;
        renderLoopTail(smooth(27.05, 28.0, t));
        ctx.globalAlpha = enter;
      }

      const textAlpha = enter * (1.0 - smooth(27.0, 27.4, t));
      if (textAlpha > 0.01) {
        ctx.globalAlpha = textAlpha;
        ctx.textAlign = 'center';

        // Crisp Pixelogy icon + wordmark
        const iconSize = 112;
        ctx.drawImage(imgs.icon, W * 0.5 - iconSize * 0.5, 232, iconSize, iconSize);

        ctx.font = '700 124px "Plus Jakarta Sans"';
        ctx.fillStyle = '#f8fafc';
        ctx.shadowColor = 'rgba(0,0,0,0.75)';
        ctx.shadowBlur = 28;
        ctx.fillText('Pixelogy', W * 0.5, 476);

        ctx.font = '600 54px "Plus Jakarta Sans"';
        ctx.fillStyle = '#e2e8f0';
        ctx.shadowBlur = 16;
        ctx.fillText('Blots. Cells. Slides. Figures. One app.', W * 0.5, 566);

        ctx.font = '600 46px "Plus Jakarta Sans"';
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('Free. Local. MIT.', W * 0.5, 646);

        ctx.font = '500 36px "Geist Mono"';
        ctx.fillStyle = '#93c5fd';
        ctx.fillText('github.com/jameshyojaelee/Pixelogy', W * 0.5, 738);

        ctx.shadowBlur = 0;
        ctx.font = '500 24px "Plus Jakarta Sans"';
        ctx.fillStyle = 'rgba(203, 213, 225, 0.76)';
        ctx.fillText('Research use only. Not for clinical diagnosis.', W * 0.5, H - 56);
        ctx.textAlign = 'left';
      }
      ctx.restore();
    }
  }

  window.render = async (sequence) => {
    for (const n of sequence) {
      renderFrame(n / FPS);
      const pixels = ctx.getImageData(0, 0, W, H).data;
      const r = await fetch('/frame/' + n, { method: 'POST', body: pixels });
      if (!r.ok) throw Error(await r.text());
    }
  };
}

// ---------------------------------------------------------------------------
// Node Orchestrator: Headless Chrome -> 1080p60 18 Mbps MP4 + 15.5s README WebP
// ---------------------------------------------------------------------------
const sequence = proof
  ? checks.map((t) => Math.round(t * FPS))
  : Array.from({ length: frames }, (_, n) => n);

const bytes = W * H * 4;
let received = 0;
let encoder = null;
let finished = null;
let webpRawEncoder = null;
const webpRawDir = join(scratch, 'webp-direct-rgb');

const job = {};
job.promise = new Promise((resolve, reject) => Object.assign(job, { resolve, reject }));

function writePngFromRgba(buf, name) {
  const rawPath = join(scratch, name + '.rgba');
  writeFileSync(rawPath, buf);
  ff('-f', 'rawvideo', '-s', `${W}x${H}`, '-pixel_format', 'rgba', '-i', rawPath, name);
}

function startEncoders() {
  mkdirSync(webpRawDir, { recursive: true });
  // High-bitrate 18 Mbps H.264 1080p60 BT.709 master so full-bleed tissue never smears on X!
  encoder = spawn(
    'ffmpeg',
    [
      '-loglevel', 'error', '-y',
      '-f', 'rawvideo', '-s', `${W}x${H}`, '-pixel_format', 'rgba', '-framerate', String(FPS),
      '-i', 'pipe:0',
      '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '15',
      '-maxrate', '18000k', '-bufsize', '36000k',
      '-profile:v', 'high', '-level', '4.2', '-g', String(FPS * 2),
      '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
      'raw-master.mp4',
    ],
    { cwd: scratch, stdio: ['pipe', 'ignore', 'inherit'] },
  );
  finished = once(encoder, 'exit');
  encoder.on('error', job.reject);
  encoder.stdin.on('error', job.reject);

  webpRawEncoder = spawn(
    'ffmpeg',
    [
      '-loglevel', 'error', '-y',
      '-f', 'rawvideo', '-s', `${W}x${H}`, '-pixel_format', 'rgba',
      '-framerate', String(FPS / WEBP_STRIDE),
      '-i', 'pipe:0',
      '-pix_fmt', 'rgb24', '-compression_level', '2',
      join(webpRawDir, 'f_%04d.png'),
    ],
    { cwd: scratch, stdio: ['pipe', 'ignore', 'inherit'] },
  );
  webpRawEncoder.on('error', job.reject);
  webpRawEncoder.stdin.on('error', job.reject);
}

function tagMaster() {
  ff(
    '-i', 'raw-master.mp4',
    '-c:v', 'copy',
    '-bsf:v', 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:sample_aspect_ratio=1/1',
    '-movflags', '+faststart',
    movie,
  );
}

function encodeReadmeWebp() {
  // Build a crisp 15.5s highlight cut for GitHub README directly from uncompressed 12 fps RGB frames:
  //   intro + similarity, smart wand, distance rings, display vs quantification + HiLo,
  //   endcard through the loop tail = 15.55s @ 12 fps. Windows are film time (INTRO included).
  const pyScript = `
import sys
from pathlib import Path
from PIL import Image

scratch = Path(sys.argv[1])
raw_dir = Path(sys.argv[2])
webp_out = scratch / sys.argv[3]
base_fps = float(sys.argv[4])

paths = sorted(raw_dir.glob('f_*.png'))
assert len(paths) > 0, f'No direct RGB frames in {raw_dir}'

# Select 15.5s highlight windows (at base_fps = 12 fps)
windows_sec = [
    (0.0, 5.35),   # intro + similarity
    (5.85, 7.85),
    (8.35, 10.75),
    (18.75, 21.55),
    (27.75, 30.75), # endcard through the loop tail
]
selected = []
for a, b in windows_sec:
    ia = max(0, min(len(paths) - 1, round(a * base_fps)))
    ib = max(ia + 1, min(len(paths), round(b * base_fps)))
    selected.extend(paths[ia:ib])

# Pure keyframe (kmin=0, kmax=1) full-frame WebP under 6.5 MB for fast GitHub README playback
candidates = [
    (960, 540, 74),
    (960, 540, 68),
    (854, 480, 72),
    (854, 480, 64),
]
dur = round(1000.0 / base_fps)
for w, h, q in candidates:
    imgs = [Image.open(p).convert('RGB').resize((w, h), Image.Resampling.LANCZOS) for p in selected]
    imgs[0].save(
        webp_out,
        format='WEBP',
        save_all=True,
        append_images=imgs[1:],
        duration=dur,
        loop=0,
        quality=q,
        method=5,
        minimize_size=False,
        kmin=0,
        kmax=1,
    )
    sz = webp_out.stat().st_size
    print(f'README 15.5s WebP ({w}x{h}@{base_fps:.0f}fps q={q}, {len(imgs)}f, kmax=1): {sz / 1048576:.2f} MB', flush=True)
    if sz <= 6.5 * 1024 * 1024:
        sys.exit(0)
print(f'ERROR: WebP still exceeded 6.5 MB ({webp_out.stat().st_size} bytes)', file=sys.stderr)
sys.exit(1)
`;
  const out = execFileSync(
    'python3',
    ['-c', pyScript, scratch, webpRawDir, webpOut, String(FPS / WEBP_STRIDE)],
    { encoding: 'utf8' },
  );
  process.stdout.write(out);
}

function verifyMaster() {
  const master = join(scratch, movie);
  const { streams, format } = JSON.parse(
    execFileSync('ffprobe', ['-v', 'error', '-show_streams', '-show_format', '-of', 'json', master]),
  );
  const s = streams[0];
  assert.deepEqual(
    [streams.length, s.width, s.height, s.codec_name, s.profile, s.pix_fmt, s.avg_frame_rate, +s.nb_frames, +format.duration],
    [1, W, H, 'h264', 'High', 'yuv420p', '60/1', frames, DURATION],
  );
  const file = readFileSync(master);
  assert(file.indexOf('moov') > 0 && file.indexOf('moov') < file.indexOf('mdat'));
  console.log(
    `Verified H.264 High 1080p60 BT.709 faststart, ${DURATION}s, ${(Number(format.size) / 1048576).toFixed(2)} MB`,
  );

  const selection = checks.map((t) => 'eq(n\\,' + Math.round(t * FPS) + ')').join('+');
  const rgb =
    'scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24,setparams=color_trc=iec61966-2-1:color_primaries=bt709:colorspace=gbr';
  ff('-xerror', '-i', master, '-vf', 'select=' + selection + ',' + rgb, '-fps_mode', 'passthrough', '-start_number', '0', 'qc%d.png');
  checks.forEach((_, i) => expose('qc' + i + '.png', join(scratch, 'qc' + i + '.png')));
}

exposeSources();

const server = createServer(async (req, res) => {
  try {
    if (req.url === '/') {
      res.setHeader('Content-Type', 'text/html');
      return res.end(`<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,">
        <title>Pixelogy Cinema v3</title><script type="module">
        try {
          console.log = msg => fetch('/log', { method: 'POST', body: String(msg) });
          await (${studio.toString()})(${JSON.stringify({ fonts, W, H, FPS, INTRO, meta: commercialMeta })});
          await window.render(${JSON.stringify(sequence)});
          const r = await fetch('/verify', { method: 'POST' });
          if (!r.ok) throw Error(await r.text());
          const body = await window.contact(${JSON.stringify(checks)});
          await fetch('/complete', { method: 'POST', body });
        } catch (e) { await fetch('/error', { method: 'POST', body: String(e) + ' ' + (e.stack || '') }); }
        </script>`);
    }
    if (req.method === 'POST') {
      assert.equal(req.headers.origin, 'http://127.0.0.1:' + server.address().port);
      if (req.url === '/frame/' + sequence[received]) {
        const data = Buffer.allocUnsafe(bytes);
        let size = 0;
        for await (const chunk of req) {
          data.set(chunk, size);
          size += chunk.length;
        }
        assert.equal(size, bytes);
        const idx = received++;
        const n = sequence[idx];
        if (proof) {
          const fname = 'qc' + idx + '.png';
          writePngFromRgba(data, fname);
          expose(fname, join(scratch, fname));
        } else {
          if (n === POSTER_FRAME) writePngFromRgba(data, poster);
          if (!encoder.stdin.write(data)) await once(encoder.stdin, 'drain');
          if (n % WEBP_STRIDE === 0 && webpRawEncoder) {
            if (!webpRawEncoder.stdin.write(data)) await once(webpRawEncoder.stdin, 'drain');
          }
        }
        if (received % 180 === 0 || proof) console.log('Rendered', received, '/', sequence.length);
        return res.end('ok');
      }
      let body = '';
      for await (const chunk of req) body += chunk;
      if (req.url === '/log') console.log(body);
      else if (req.url === '/error') throw Error(body);
      else if (req.url === '/verify') {
        assert.equal(received, sequence.length);
        if (webpRawEncoder) {
          const wDone = once(webpRawEncoder, 'exit');
          webpRawEncoder.stdin.end();
          assert.equal((await wDone)[0], 0);
        }
        if (encoder) {
          encoder.stdin.end();
          assert.equal((await finished)[0], 0);
          tagMaster();
        }
        if (!proof) {
          encodeReadmeWebp();
          verifyMaster();
        }
      } else if (req.url === '/complete') {
        const data = Buffer.from(body, 'base64');
        assert.equal(data.toString('ascii', 1, 4), 'PNG');
        writeFileSync(join(workDir, sheet), data);
        if (!proof) {
          copyFileSync(join(scratch, movie), join(workDir, movie));
          copyFileSync(join(scratch, movie), downloadsMp4);
          copyFileSync(join(scratch, webpOut), join(assetsOut, webpOut));
          copyFileSync(join(scratch, poster), join(assetsOut, poster));
        }
        job.resolve();
      } else {
        throw Error('Unexpected POST: ' + req.url);
      }
      return res.end('ok');
    }
    const p = assets.get(req.url);
    if (!p) {
      res.writeHead(404);
      return res.end();
    }
    res.setHeader(
      'Content-Type',
      p.endsWith('.ttf') ? 'font/ttf' : p.endsWith('.svg') ? 'image/svg+xml' : 'image/png',
    );
    res.end(readFileSync(p));
  } catch (e) {
    res.writeHead(500);
    res.end(String(e));
    job.reject(e);
  }
});

server.listen(0, '127.0.0.1');
await once(server, 'listening');

let browser;
try {
  if (!proof) startEncoders();
  browser = spawn(
    process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    [
      '--headless', '--no-first-run', '--no-default-browser-check',
      '--use-angle=metal', '--enable-gpu',
      '--disable-background-timer-throttling', '--disable-background-networking',
      '--force-color-profile=srgb',
      '--user-data-dir=' + mkdtempSync(join(scratch, 'chrome-')),
      'http://127.0.0.1:' + server.address().port + '/',
    ],
    { stdio: 'ignore' },
  );
  browser.once('error', job.reject);
  browser.once('exit', (code) => job.reject(Error('Chrome exited early: ' + code)));
  await job.promise;
  console.log(
    proof
      ? 'Proof contact sheet ready: ' + join(workDir, sheet)
      : `30.75s 1080p60 MP4 ready at ${downloadsMp4} + 15.5s README WebP & poster updated in assets/`,
  );
} finally {
  encoder?.stdin.end();
  webpRawEncoder?.stdin.end();
  browser?.kill('SIGTERM');
  server.close();
}
