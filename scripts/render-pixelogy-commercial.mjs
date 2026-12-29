#!/usr/bin/env node
/**
 * Pixelogy v0.2.3 Cinema Commercial, 28.0s at 60 Hz (1920x1080 WebGL2 + crisp vector overlays).
 *
 * Full-bleed optical bio-imaging film (zero framed SaaS cards, zero dark opening frame, zero
 * third-party names, zero em-dashes, phone-legible typography >= 108px headlines):
 *   - 0.0-3.0s:   Click one gland. Find the rest. (Full-bleed H-DAB lit at frame 0 + 8px similarity ripple)
 *   - 3.0-5.5s:   Outline it in one click. (Smart Tissue Wand cyan contour draw)
 *   - 5.5-9.0s:   Measure from the margin out. (Exact signed distance rings + 388 segmented nuclei pop)
 *   - 9.0-12.5s:  Separate stains. Score tissue. (Optical wipe: RGB -> isolated DAB OD -> 4-tier positivity)
 *   - 12.5-16.0s: From tissue to single cells. (BPAE fluorescent puncta -> BBBC039 U2OS nuclei + k-NN graph)
 *   - 16.0-19.0s: Display != Quantification (Demo 16-bit blot brightness sweep + locked area + HiLo magenta)
 *   - 19.0-22.0s: Catch reused panels before review. (90-degree rotated duplicate scan + alignment lock)
 *   - 22.0-25.0s: Your agent can run it too. (51 local MCP tools · Slurm ready, real zero-egress JSON pulse)
 *   - 25.0-28.0s: Pixelogy / Blots. Cells. Slides. Figures. One app. / Free. Local. MIT. (loops cleanly to frame 0)
 *
 * Outputs:
 *   - /Users/hyojaelee/Downloads/pixelogy-commercial.mp4  (28s 1080p60 18 Mbps BT.709 H.264 +faststart for X)
 *   - assets/pixelogy-commercial.webp                     (12s high-impact full-keyframe WebP for GitHub README)
 *   - assets/pixelogy-commercial-poster.png               (1920x1080 lit opening hero poster)
 *   - /tmp/pixelogy-commercial-v3/contact-sheet.png       (16-frame 4x4 QC contact sheet)
 *
 * Usage:
 *   node scripts/render-pixelogy-commercial.mjs --proof   # Render 16 keyframe PNGs + contact sheet in ~10s
 *   node scripts/render-pixelogy-commercial.mjs           # Full 28s 1080p60 MP4 + 12s README WebP + poster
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
const DURATION = 28;
const frames = DURATION * FPS;
const POSTER_FRAME = Math.round(1.75 * FPS); // Lit H-DAB tissue + glowing matching glands + headline
const WEBP_STRIDE = 5; // Every 5th 60 Hz frame = 12 fps direct uncompressed RGB

// 16 keyframe timestamps covering every beat including Frame 0 and seamless loop tail
const checks = [
  0.0, 1.35, 2.55, 4.45,
  6.45, 8.20, 10.40, 11.80,
  13.40, 15.20, 16.95, 18.40,
  20.10, 21.35, 23.90, 26.20,
];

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
async function studio({ fonts, W, H, FPS, meta }) {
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
    const c = mkCanvas(1992, 1286);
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

    // Sharp Catmull-Rom cubic texture fetch for crisp full-bleed 512->1080p tissue
    vec4 cubicWeight(float v) {
      vec4 n = vec4(1.0, 2.0, 3.0, 4.0) - v;
      vec4 s = n * n * n;
      float x = s.x;
      float y = s.y - 4.0 * s.x;
      float z = s.z - 4.0 * s.y + 6.0 * s.x;
      float w = 6.0 - x - y - z;
      return vec4(x, y, z, w) * (1.0 / 6.0);
    }
    vec3 sampleCrisp(sampler2D tex, vec2 uv) {
      vec2 texSize = vec2(textureSize(tex, 0));
      vec2 inv = 1.0 / texSize;
      vec2 coord = uv * texSize - 0.5;
      vec2 f = fract(coord);
      coord -= f;
      vec4 xc = cubicWeight(f.x);
      vec4 yc = cubicWeight(f.y);
      vec4 c = coord.xxyy + vec2(-0.5, 1.5).xyxy;
      vec4 s = vec4(xc.xz + xc.yw, yc.xz + yc.yw);
      vec4 off = (c + vec4(xc.yw, yc.yw) / s) * inv.xxyy;
      vec3 s0 = texture(tex, off.xz).rgb;
      vec3 s1 = texture(tex, off.yz).rgb;
      vec3 s2 = texture(tex, off.xw).rgb;
      vec3 s3 = texture(tex, off.yw).rgb;
      float sx = s.x / (s.x + s.y);
      float sy = s.z / (s.z + s.w);
      return mix(mix(s3, s2, sx), mix(s1, s0, sx), sy);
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

      // Fit blot aspect cleanly & zoom onto the band strip so exposure sweeps + HiLo magenta pop boldly
      float bw = 0.92;
      float bh = 1.15;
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

  function renderFrame(t) {
    ctx.fillStyle = '#070a10';
    ctx.fillRect(0, 0, W, H);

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
      const cy = lerp(0.62, 0.72, push1 * 0.35 + push2 * 0.65) - pull4 * 0.10;
      const zoom = lerp(1.08, 1.24, push1 * 0.35 + push2 * 0.65) - pull4 * 0.14;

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

      // Beat 3: Real segmented nuclei illuminate as each signed distance ring passes over them!
      if (ringFade > 0.01) {
        const maxWavePx = lerp(-35, 125, ringProgress);
        ctx.save();
        for (const nuc of meta.hdab.nuclei) {
          if (nuc.d > maxWavePx) continue;
          const pop = clamp01((maxWavePx - nuc.d) / 18);
          const [nx, ny] = tissueUvToScreen(nuc.x, nuc.y, cx, cy, zoom);
          if (nx < 0 || nx > W || ny < 0 || ny > H) continue;
          let col = '#fb7185';
          if (nuc.d < 0) col = '#38bdf8';
          else if (nuc.d < 24) col = '#fbbf24';
          else if (nuc.d < 56) col = '#fb923c';
          ctx.globalAlpha = pop * ringFade * 0.95;
          ctx.beginPath();
          ctx.arc(nx, ny, 4.6 + (1 - pop) * 3.8, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
          ctx.strokeStyle = 'rgba(8, 12, 20, 0.75)';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
        ctx.restore();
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
          `${meta.hdab.nuclei.length} segmented nuclei · 6 signed bands`,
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
          ? 'Fluorescence puncta & nuclear contours'
          : `${meta.u2os.objectCount} nuclei · ${meta.u2os.edges.length} neighbor edges · r = 0.949`;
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

      // Crisp locked quantitative readout floating cleanly at top-right (zero box!)
      ctx.textAlign = 'right';
      ctx.font = '500 32px "Geist Mono"';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('DEMO 16-BIT BLOT · RAW QUANTIFICATION', W - 86, 108);

      ctx.font = '700 54px "Geist Mono"';
      ctx.fillStyle = '#38bdf8';
      ctx.shadowColor = 'rgba(56, 189, 248, 0.45)';
      ctx.shadowBlur = 16;
      ctx.fillText(
        `Lane 1: ${meta.blot.lane0Area.toLocaleString('en-US')} (locked)`,
        W - 86,
        172,
      );

      ctx.shadowBlur = 0;
      ctx.font = '500 32px "Geist Mono"';
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(`Display gain: ${gain.toFixed(2)}x  ·  gamma: ${gamma.toFixed(2)}`, W - 86, 224);

      if (hiloWipe > 0.25) {
        const ha = smooth(17.65, 18.0, t);
        ctx.globalAlpha = enter * exit * ha;
        ctx.font = '700 44px "Geist Mono"';
        ctx.fillStyle = '#ff2a8a';
        ctx.shadowColor = 'rgba(255, 42, 138, 0.65)';
        ctx.shadowBlur = 18;
        ctx.fillText(`HiLo: ${meta.blot.saturatedPixels} clipped px`, W - 86, 282);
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
          `90° DUPLICATE · NCC ${meta.scanner.topNcc.toFixed(3)} · LOCAL SCAN`,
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
    // BEAT 9 (25.0s - 28.0s): ENDCARD -> SEAMLESS LOOP BACK TO FRAME 0 LIT TISSUE
    // =========================================================================
    if (t >= 24.95) {
      const enter = smooth(24.95, 25.35, t);
      const loopBack = smooth(27.15, 28.0, t);
      // Matches Frame 0 exact camera (0.52, 0.62, 1.08) so 28.0s === 0.0s with zero blink!
      const dimBg = (1.0 - loopBack) * 0.85;
      ctx.save();
      ctx.globalAlpha = enter;
      renderTissueGL({ cx: 0.52, cy: 0.62, zoom: 1.08, dimBg });

      // Soft radial optical focus scrim behind endcard text (no box!)
      if (1.0 - loopBack > 0.01) {
        const rg = ctx.createRadialGradient(W * 0.5, H * 0.48, 80, W * 0.5, H * 0.48, 760);
        rg.addColorStop(0, `rgba(6, 9, 15, ${(1.0 - loopBack) * 0.72})`);
        rg.addColorStop(1, 'rgba(6, 9, 15, 0)');
        ctx.fillStyle = rg;
        ctx.fillRect(0, 0, W, H);
      }

      const textAlpha = enter * (1.0 - smooth(27.0, 27.65, t));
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
// Node Orchestrator: Headless Chrome -> 1080p60 18 Mbps MP4 + 12s README WebP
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
  // Build a crisp 12.0s highlight cut for GitHub README directly from uncompressed 12 fps RGB frames:
  //   0.0-2.6s (Similarity) + 3.1-5.1s (Smart Wand) + 5.6-8.0s (Distance Rings)
  //   + 16.0-18.8s (Display != Quantification + HiLo) + 25.0-27.2s (Endcard) = 12.0s @ 12 fps (144 frames)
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

# Select 12.0s highlight windows (at base_fps = 12 fps)
windows_sec = [
    (0.0, 2.6),
    (3.1, 5.1),
    (5.6, 8.0),
    (16.0, 18.8),
    (25.0, 27.2),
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
    print(f'README 12s WebP ({w}x{h}@{base_fps:.0f}fps q={q}, {len(imgs)}f, kmax=1): {sz / 1048576:.2f} MB', flush=True)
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
          await (${studio.toString()})(${JSON.stringify({ fonts, W, H, FPS, meta: commercialMeta })});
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
      : `28s 1080p60 MP4 ready at ${downloadsMp4} + 12s README WebP & poster updated in assets/`,
  );
} finally {
  encoder?.stdin.end();
  webpRawEncoder?.stdin.end();
  browser?.kill('SIGTERM');
  server.close();
}
