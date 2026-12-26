#!/usr/bin/env node
/**
 * Pixelogy Cinema Commercial, 25.0s at 60 Hz (1920x1080 WebGL2 half-float optical bloom).
 *
 * Original bio-imaging visual language built exclusively for Pixelogy:
 *   - Act 1 (0.0-4.3s):   3D Volumetric Z-Stack Focal-Plane Prism (6 live 16-bit confocal slices
 *                         floating in 3D optical glass parallax with a calm Z-focal beam)
 *   - Act 2 (4.3-9.6s):   Live 16-bit 3D Confocal Z-Stack -> Laser Wipe -> 3D Volume MIP + HeLa
 *   - Act 3 (9.6-15.6s):  Native Dark Manuscript Integrity Scanner + Western Blot HiLo Wipe ->
 *                         3D Flip -> Real CMMI H-DAB -> Cavalieri Stereology + BBBC039 Brush RF
 *   - Act 4 (15.6-21.4s): Clean Optical Sensor-Grid Reveal (8 Modes / 35+ Assays / 45 MCP Tools ->
 *                         Commercial Workflow Consolidation -> Free. Local. Open source.)
 *   - Act 5 (21.4-25.0s): Crisp Optical Aperture Rings Endcard + RUO Footer
 *
 * Outputs:
 *   - /tmp/pixelogy-commercial-qc/pixelogy-commercial.mp4  (1080p60 BT.709 H.264 +faststart)
 *   - assets/pixelogy-commercial.webp                      (Direct RGB -> full-frame WebP, <= 5.8 MB)
 *   - assets/pixelogy-commercial-poster.png                (1920x1080 opening hero poster)
 *   - /tmp/pixelogy-commercial-qc/contact-sheet.png        (16-frame 4x4 QC contact sheet)
 *
 * Usage:
 *   node scripts/render-pixelogy-commercial.mjs --proof    # Render 16 keyframe PNGs in ~10s
 *   node scripts/render-pixelogy-commercial.mjs            # Full 25s 1080p60 render + WebP + QC
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const scratch = '/tmp/pixelogy-commercial-qc/webgl-v2';
const fontCache = '/tmp/osi-commercial-work';
const captures = process.env.PIXEL_CAPTURES || '/tmp/pixelogy-commercial-qc/captures';
const qcOut = '/tmp/pixelogy-commercial-qc';
const assetsOut = join(root, 'assets');

const movie = 'pixelogy-commercial.mp4';
const webpOut = 'pixelogy-commercial.webp';
const poster = 'pixelogy-commercial-poster.png';
const sheet = 'contact-sheet.png';

const W = 1920, H = 1080, FPS = 60, DURATION = 25, frames = DURATION * FPS;
const POSTER_FRAME = Math.round(2.35 * FPS);
const WEBP_STRIDE = 4; // Capture every 4th 60 Hz frame directly as uncompressed RGB (= 15 fps)

// 16 keyframe timestamps across all 5 acts (0.0s .. 25.0s)
const checks = [
  0.85, 2.35, 3.65, 5.40,
  7.10, 8.55, 10.60, 11.90,
  13.60, 14.85, 16.90, 18.00,
  19.70, 20.65, 22.80, 24.00,
];

const proof = process.argv.find((a) => a.startsWith('--proof'));
const qcOnly = process.argv.includes('--qc');
const encodeOnly = process.argv.includes('--encode-only');
mkdirSync(scratch, { recursive: true });
mkdirSync(qcOut, { recursive: true });
process.env.TMPDIR = scratch;

const ff = (...args) => execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', ...args], { cwd: scratch });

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
    writeFileSync(file, execFileSync('curl', ['-fsSL', '--retry', '3', 'https://fonts.gstatic.com/s/' + url]));
  }
  expose(family[0] + weight + '.ttf', file);
}

function sources() {
  expose('pixelogy.svg', join(root, 'assets/icon.svg'));
  expose('studio.png', join(root, 'docs/screenshots/studio-dark-confocal.png'));
  for (const id of ['z0', 'z1', 'z2', 'z3', 'z4', 'z5', 'mip0', 'mip1', 'mip2']) {
    expose(id + '.png', join(captures, 'confocal_' + id + '.png'));
  }
  expose('hela.png', join(captures, 'hela_real.png'));
  expose('blot_clean.png', join(captures, 'blot_clean.png'));
  expose('blot_hilo.png', join(captures, 'blot_hilo.png'));
  const darkScanner = join(captures, 'manuscript_scanner_dark.png');
  expose('scanner.png', existsSync(darkScanner) ? darkScanner : join(captures, 'manuscript_scanner_live.png'));
  expose('hdab_rgb.png', join(captures, 'hdab_rgb.png'));
  expose('hdab_stereo.png', join(captures, 'hdab_stereology.png'));
  expose('brush_rf.png', join(captures, 'brush_classifier_live.png'));
}

// ---------------------------------------------------------------------------
// Headless Chrome WebGL2 Cinema Engine (Original Pixelogy Optical Language)
// ---------------------------------------------------------------------------
async function studio({ fonts, W, H, FPS }) {
  await Promise.all(
    fonts.map(async ([family, weight]) => {
      const font = new FontFace(family, 'url(/' + family[0] + weight + '.ttf)', { weight: String(weight) });
      document.fonts.add(await font.load());
      if (font.status !== 'loaded' || !document.fonts.check(weight + ' 110px "' + family + '"')) {
        throw Error('Font load failed: ' + family);
      }
    }),
  );
  await document.fonts.ready;

  const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
  const load = async (path) => {
    const im = new Image();
    im.src = '/' + path;
    await im.decode();
    return im;
  };

  window.contact = async (times) => {
    const c = canvas(1992, 1286), ctx = c.getContext('2d');
    ctx.fillStyle = '#090c12';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingQuality = 'high';
    for (const [k, t] of times.entries()) {
      const x = 18 + 492 * (k % 4);
      const y = 18 + 314 * Math.floor(k / 4);
      ctx.drawImage(await load('qc' + k + '.png'), x, y, 480, 270);
      ctx.fillStyle = '#b5c3d3';
      ctx.font = '500 16px "Geist Mono"';
      const frame = Math.round(t * FPS);
      ctx.fillText(
        '00:' + String(Math.floor(frame / FPS)).padStart(2, '0') + ':' + String(frame % FPS).padStart(2, '0'),
        x + 3,
        y + 294,
      );
    }
    return c.toDataURL().split(',')[1];
  };

  const gl = canvas(W, H).getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
  if (!gl?.getExtension('EXT_color_buffer_float')) throw Error('Need WebGL2 + EXT_color_buffer_float');
  console.log(gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL));

  const { sin, cos, PI, exp, min, max, floor } = Math;
  const unit = (n) => max(0, min(1, n));
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (n) => unit(n) ** 2 * (3 - 2 * unit(n));
  const S = (a, b, t) => ease((t - a) / (b - a));
  const arrival = (n) => 1 - (1 - unit(n)) ** 4;
  const mix = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));
  const color = (h) => h.match(/../g).map((ch) => parseInt(ch, 16) / 255);

  const ice = color('eef6ff');
  const white = color('f7f9ff');
  const soft = color('c4cfe0');
  const amber = color('fbbf24');
  const teal = color('2dd4bf');
  const cyan = color('38bdf8');
  const rose = color('fb7185');

  const pre = `#version 300 es
    precision highp float;
    const vec2 res = vec2(1920., 1080.);
    float sat(float x) { return clamp(x, 0., 1.); }
    float sq(float x) { return x * x; }
    float bell(float x) { return exp(-x * x); }
    float radial(vec2 v) { return exp(-dot(v, v)); }
    mat2 rot(float t) { return mat2(cos(t), sin(t), -sin(t), cos(t)); }
  `;

  const fullVS = `
    out vec2 uv;
    void main() {
      uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
      gl_Position = vec4(2. * uv - 1., 0., 1.);
    }`;

  function shader(vs, fs) {
    const p = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, 'out vec4 frag;\n' + fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, pre + code);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s) + code);
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const loc = {};
    return (values = {}, textures = []) => {
      gl.useProgram(p);
      for (const [k, v] of Object.entries(values)) {
        const l = (loc[k] ??= gl.getUniformLocation(p, k));
        if (typeof v === 'number') gl.uniform1f(l, v);
        else gl['uniform' + v.length + 'fv'](l, v);
      }
      textures.forEach((tex, i) => {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i((loc[i] ??= gl.getUniformLocation(p, 'tex' + i)), i);
      });
    };
  }

  function texture(image, w, h) {
    const tex = gl.createTexture(), T = gl.TEXTURE_2D;
    gl.bindTexture(T, tex);
    gl.texParameteri(T, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(T, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(T, gl.TEXTURE_MIN_FILTER, image ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(T, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    if (image) {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(T, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.generateMipmap(T);
    } else {
      gl.texImage2D(T, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    }
    return tex;
  }

  function surface(w, h) {
    const tex = texture(null, w, h), fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error('Framebuffer incomplete');
    return { fb, tex, w, h };
  }

  const scene = surface(2 * W, 2 * H);
  const haze = surface(480, 270);
  const mist = surface(240, 135);
  const flare = surface(480, 270);
  const target = (dst) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst?.fb ?? null);
    gl.viewport(0, 0, dst?.w ?? W, dst?.h ?? H);
  };
  const tri = () => gl.drawArrays(gl.TRIANGLES, 0, 3);
  const over = () => { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); };
  const plus = () => { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); };
  const opaque = () => gl.disable(gl.BLEND);

  const images = {};
  const init = async () => {
    const files = [
      'pixelogy.svg', 'studio.png',
      'z0.png', 'z1.png', 'z2.png', 'z3.png', 'z4.png', 'z5.png',
      'mip0.png', 'mip1.png', 'mip2.png', 'hela.png',
      'blot_clean.png', 'blot_hilo.png', 'scanner.png',
      'hdab_rgb.png', 'hdab_stereo.png', 'brush_rf.png',
    ];
    for (const file of files) {
      const im = await load(file);
      if (file.endsWith('.svg')) {
        const c = canvas(512, 512);
        c.getContext('2d').drawImage(im, 0, 0, 512, 512);
        images[file] = texture(c);
      } else {
        images[file] = texture(im);
      }
    }
  };

  // -------------------------------------------------------------------------
  // Pixelogy Optical Stage Shader:
  //   - Precision obsidian laboratory lighting
  //   - Concentric microscope objective aperture / Airy-disk rings (Act 1 & Act 5)
  //   - 16-bit CMOS pixel-matrix sensor grid with radial optical shimmer (Act 4 & Act 5)
  //   - Confocal laser scanline sweeps on scene transitions
  // -------------------------------------------------------------------------
  const stageBg = shader(fullVS, `
    in vec2 uv;
    uniform float t, ringsAmt, gridAmt, scanX, scanAmt, finale;
    uniform vec2 focus;
    uniform vec3 colA, colB;

    void main() {
      vec2 p = uv * res;
      vec2 d = p - focus;
      vec3 c = vec3(5, 7, 11) / 255.;

      // Subtle volumetric microscope condenser pools (clean, balanced, zero muddy blotches)
      c += radial(d / vec2(660., 540.)) * (colA * .065 + vec3(.003, .007, .016));
      c += radial((d - vec2(-220., 210.)) / vec2(500., 380.)) * colB * .042;
      c += radial((p - vec2(260., 760.)) / vec2(780., 640.)) * vec3(.006, .011, .019);

      // Clean Optical CMOS Hairline Reticle Grid (crisp lines + intersection pips, zero murky squares)
      if (gridAmt > .001) {
        float pitch = 56.;
        vec2 g = mod(p - focus + pitch * .5, pitch) - pitch * .5;
        float pxLine = max(bell(g.x / .60), bell(g.y / .60));
        float crossDot = radial(g / 1.9);
        float distNorm = length(d / vec2(960., 540.));
        float vignette = smoothstep(1.15, .14, distNorm);
        float wave = .55 + .45 * sin(distNorm * 7.5 - t * 1.35);
        c += gridAmt * vignette * (
          vec3(.08, .14, .22) * pxLine * .24 +
          mix(colA, colB, .5) * crossDot * (.14 + .08 * wave)
        );
      }

      // Precision Microscope Objective Reticle & Airy-Disk Optical Rings (Act 1 & Act 5)
      if (ringsAmt > .001) {
        float r = length(d);
        float ang = atan(d.y, d.x);
        float sweep = .55 + .45 * cos(ang * 2. - t * .85);
        float rings = 0.;
        // Concentric objective focal rings (exact radii in px)
        rings += bell((r - 245.) / 1.05) * .36;
        rings += bell((r - 365.) / 1.15) * .52 * (.55 + .45 * sin(ang - t * .6));
        rings += bell((r - 485.) / 1.05) * .28;
        rings += bell((r - 610.) / 1.25) * .16;
        // Soft Airy-disk optical glow around primary aperture ring
        float airy = bell((r - 365.) / 42.) * .085 * sweep + bell((r - 245.) / 26.) * .055;
        // Precision vernier tick marks around r = 365 ring
        float tickAngle = mod(ang + 3.14159265, 3.14159265 / 24.) - 3.14159265 / 48.;
        float ticks = bell(tickAngle / .0055) * smoothstep(353., 356., r) * (1. - smoothstep(374., 377., r));
        // Subtle optical crosshairs fading near center
        float gapMask = smoothstep(140., 225., r) * (1. - smoothstep(520., 680., r));
        float cross = (bell(d.x / .75) + bell(d.y / .75)) * gapMask * .14;
        // On finale, clear the inner title region softly so Pixelogy wordmark pops cleanly
        float centerClear = mix(1., smoothstep(190., 340., r), finale);
        vec3 ringCol = mix(colA, colB, .5 + .5 * sin(ang + t * .45));
        c += ringsAmt * centerClear * (ringCol * (rings * .42 + ticks * .26 + airy) + vec3(.65, .78, .92) * cross);
      }

      // Confocal Laser Scanline Sweep between acts
      if (scanAmt > .001) {
        float dx = p.x - scanX;
        float core = bell(dx / 2.2);
        float halo = bell(dx / 42.) * .32 + bell(dx / 170.) * .11;
        vec3 laser = mix(colA, colB, uv.y);
        c += scanAmt * (laser * halo + vec3(.90, .97, 1.) * core * .65);
      }

      frag = vec4(c, 1.);
    }`);

  // -------------------------------------------------------------------------
  // 3D Perspective Plane Vertex Shader (supports Z-offset for Volumetric Stack!)
  // -------------------------------------------------------------------------
  const planeVS = `
    uniform vec2 center, size;
    uniform vec3 angles;
    uniform float pad, zShift;
    out vec2 q;
    void main() {
      vec2 uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
      q = (uv - .5) * (size + 2. * pad);
      vec3 p = vec3(q, zShift);
      p.xz = rot(-angles.x) * p.xz;
      p.yz = rot(angles.y) * p.yz;
      p.xy = rot(angles.z) * p.xy;
      float w = 1. - p.z / 2100.;
      gl_Position = vec4((center * 2. / res - 1.) * w + 2. * p.xy / res, 0., w);
    }`;

  // -------------------------------------------------------------------------
  // Pixelogy Hero Visual: 3D Translucent Optical Z-Slice Plane Shader (Act 1)
  // Renders actual 16-bit confocal slices on crystal-clear floating glass plates
  // with precision corner reticles and focal-plane laser excitation highlight!
  // -------------------------------------------------------------------------
  const zslice = shader(planeVS, `
    in vec2 q;
    uniform sampler2D tex0;
    uniform vec2 size;
    uniform float opacity, focusHit, sliceIdx;
    uniform vec3 rimCol;

    float box(vec2 p, vec2 halfSize, float radius) {
      vec2 d = abs(p) - halfSize + radius;
      return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - radius;
    }

    void main() {
      vec2 uv = q / size + .5;
      float r = 22.;
      float d = box(q, size * .5, r);
      if (d > 24.) discard;

      // Razor-thin optical glass plate border + soft focal-plane rim glow
      float rim = bell(d / 1.35) * (.55 + .85 * focusHit);
      float outerGlow = bell(max(0., d) / 14.) * (.14 + .28 * focusHit);
      float inside = 1. - smoothstep(-.8, .8, d);

      // Subtle optical glass substrate tint + fine coordinate grid inside slice
      vec2 gp = abs(fract(uv * 8.) - .5);
      float microGrid = max(smoothstep(.485, .5, gp.x), smoothstep(.485, .5, gp.y)) * .06;
      vec3 glass = vec3(.02, .035, .058) * (.48 + .35 * focusHit) + rimCol * microGrid;

      // Actual 16-bit confocal fluorescence pixels: dark background stays translucent glass,
      // bright cells shine vividly in 3D volumetric depth!
      vec3 px = texture(tex0, uv).rgb;
      float lum = max(px.r, max(px.g, px.b));
      vec3 fluo = pow(px, vec3(.92)) * (1.18 + .52 * focusHit);

      // Corner optical alignment ticks
      vec2 corner = abs(uv - .5);
      float isCorner = step(.42, corner.x) * step(.42, corner.y);
      float tick = isCorner * (bell((corner.x - .465) / .003) + bell((corner.y - .465) / .003)) * .5;

      vec3 col = (glass + fluo + rimCol * tick) * inside + rimCol * (rim + outerGlow);
      // Pre-multiplied alpha: translucent where empty, solid luminous where cells or rim sit
      float alpha = inside * clamp(.16 + lum * .95 + .14 * focusHit, 0., 1.) + clamp(rim * .85 + outerGlow * .4, 0., 1.);
      frag = vec4(col * opacity, alpha * opacity);
    }`);

  // -------------------------------------------------------------------------
  // 3D Tilted Metallic Studio Window Shader (Acts 2 & 3)
  // -------------------------------------------------------------------------
  const panel = shader(planeVS, `
    in vec2 q;
    uniform sampler2D tex0, tex1, tex2, tex3;
    uniform vec2 size;
    uniform vec4 cropRect;
    uniform float opacity, theme, phase, split, blendZ, reveal;
    uniform vec3 tint, laserCol;

    float box(vec2 p, vec2 halfSize, float radius) {
      vec2 d = abs(p) - halfSize + radius;
      return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - radius;
    }

    vec3 darkPaper(vec3 c) {
      float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b));
      float chroma = hi - lo;
      vec3 base = vec3(.036, .044, .064) + pow(max(0., .975 - hi), 1.05) * vec3(.88, .92, .98);
      vec3 vivid = (c - lo * .75) * 1.32 + vec3(.04, .045, .06);
      return mix(base, vivid, smoothstep(.04, .22, chroma));
    }

    void main() {
      vec2 uv = q / size + .5;
      vec2 suv = cropRect.xy + uv * cropRect.zw;
      float r = min(size.x, size.y) * .033;
      float d = box(q, size * .5, r);
      float od = d - 10.;
      float shadow = box(q - vec2(-6, 26), size * .5, r + 6.);
      float alpha = .62 * bell(max(0., shadow) / 46.) + .17 * bell(max(0., shadow) / 87.);
      vec3 col = vec3(.001, .002, .004) * alpha;
      float light = bell((uv.x + uv.y * .35 - phase) / .22);
      float back = bell((uv.x + uv.y * .55 + phase - 1.5) / .34);
      float reflect = .5 + .5 * cos(uv.x * 7. + uv.y * 5. + phase);
      vec3 edge = mix(vec3(.72, .83, .99), tint, .49);
      vec3 rim = vec3(.045, .053, .073) + edge * (.10 * reflect + .11 * light);
      rim += edge * (.42 + light * .83 + back * .39) * bell((od + 1.2) / 1.27);
      rim += edge * (.075 + .16 * reflect) * bell((od + 2.7) / 2.);
      rim *= 1. - .68 * bell((od + 7.5) / 2.);
      rim += edge * (.16 + .26 * back) * bell((d - .6) / .95);
      float edgeMask = 1. - smoothstep(-.76, .76, od);
      col = mix(col, rim, edgeMask) + tint * .093 * bell(od / 12.) * light;
      alpha = mix(alpha, 1., edgeMask);

      vec3 source = texture(tex0, suv).rgb;
      if (theme == 0.) {
        source *= 1.14;
      } else if (theme == 2.) {
        vec3 s1 = texture(tex1, suv).rgb;
        float cut = uv.x + .11 * uv.y - split;
        source = mix(source, s1, 1. - smoothstep(-.018, .018, cut));
        source += laserCol * bell(cut / .0022) * .78 + laserCol * bell(cut / .042) * .14;
      } else if (theme == 3.) {
        source = texture(tex0, (vec2(440., 108.) + uv * vec2(1760., 1124.)) / vec2(2880., 1800.)).rgb;
        vec2 v = (uv * vec2(1760., 1124.) - vec2(470., 194.)) / 820.;
        if (all(greaterThanEqual(v, vec2(0))) && all(lessThanEqual(v, vec2(1)))) {
          source = mix(texture(tex1, v).rgb, texture(tex2, v).rgb, blendZ);
        }
        vec2 vol = (uv * vec2(1760., 1124.) - vec2(0., 84.)) / vec2(1760., 1040.);
        float cut = uv.x + .11 * uv.y - split;
        if (vol.y > 0.) {
          source = mix(source, texture(tex3, vol).rgb, 1. - smoothstep(-.018, .018, cut));
          source += laserCol * bell(cut / .0022) * .76 + laserCol * bell(cut / .042) * .14;
        }
      } else if (theme == 4.) {
        vec3 s0 = darkPaper(source);
        vec3 s1 = darkPaper(texture(tex1, suv).rgb);
        float cut = uv.x + .11 * uv.y - split;
        source = mix(s0, s1, 1. - smoothstep(-.018, .018, cut));
        source += laserCol * bell(cut / .0022) * .82 + laserCol * bell(cut / .044) * .16;
      }

      vec3 sheen = vec3(.77, .84, 1.) * (light * .024 + .014 * sq(1. - uv.y));
      float gate = 1. - smoothstep(-.72, .72, d);
      col = mix(col, source + sheen, gate);

      float opacityMask = 1.;
      if (reveal < 1.) {
        float wipe = uv.x + .13 * uv.y - reveal * 1.3;
        col += tint * .34 * bell(wipe / .007) * edgeMask;
        opacityMask = 1. - smoothstep(-.035, .035, wipe);
      }
      frag = vec4(col, alpha) * opacity * opacityMask;
    }`);

  const quad = () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  const sprite = shader(planeVS, `
    in vec2 q;
    uniform sampler2D tex0;
    uniform vec2 size;
    uniform float opacity, clipY, gloss;
    uniform vec3 c1, c2;
    void main() {
      vec2 uv = q / size + .5;
      vec4 s = texture(tex0, uv);
      vec3 tint = mix(c1, c2, smoothstep(.02, .98, uv.x));
      tint = mix(tint, vec3(1.), .38 * bell((gl_FragCoord.x * .5 - gloss) / 135.));
      frag = vec4(s.rgb * tint, s.a) * opacity * (1. - smoothstep(clipY - 1., clipY + 1., gl_FragCoord.y * .5));
    }`);

  const halo = shader(planeVS, `
    in vec2 q;
    uniform vec2 size;
    uniform vec3 tint;
    uniform float opacity;
    void main() {
      vec2 uv = q / size;
      frag = vec4(tint * opacity * radial(uv * 5.), 0.);
    }`);

  const ruleLine = shader(planeVS, `
    in vec2 q;
    uniform vec2 size;
    uniform vec3 c1, c2;
    uniform float opacity, sweep;
    void main() {
      vec2 uv = q / size + .5;
      float edgeFade = smoothstep(0., .12, uv.x) * smoothstep(1., .88, uv.x);
      float line = bell(q.y / 1.1) * edgeFade;
      float pulse = bell((uv.x - sweep) / .14) * bell(q.y / 4.5) * edgeFade;
      vec3 col = mix(c1, c2, uv.x);
      frag = vec4((col * line * .75 + vec3(.92, .98, 1.) * pulse * 1.1) * opacity, 0.);
    }`);

  const scrim = shader(planeVS, `
    in vec2 q;
    uniform vec2 size;
    uniform float opacity;
    void main() {
      vec2 uv = q / (size * .5);
      float m = smoothstep(1., 0., length(vec2(uv.x * .85, uv.y)));
      float a = m * m * opacity;
      frag = vec4(vec3(5, 7, 11) / 255. * a, a);
    }`);

  const progress = shader(planeVS, `
    in vec2 q;
    uniform float opacity, idx;
    uniform vec3 tint;
    void main() {
      float i = floor((q.x + 36.) / 36.);
      float x = (q.x + 36.) - i * 36. - 18.;
      float v = 1. - smoothstep(.1, .6, abs(i - idx));
      float w = v * 9.;
      float shape = 1. - smoothstep(2.8, 4.0, length(vec2(max(0., abs(x) - w), q.y)));
      vec3 c = mix(vec3(.55, .60, .70), tint, v);
      frag = vec4(c, 1.) * shape * opacity * (.82 + .18 * v);
    }`);

  const flat = [0, 0, 0], plain = [1, 1, 1], fullCrop = [0, 0, 1, 1];
  function glow(x, y, w, h, tint, opacity) {
    if (opacity <= 0) return;
    plus();
    halo({ center: [x, y], size: [w, h], angles: flat, pad: 0, zShift: 0, tint, opacity });
    quad();
  }
  function stamp(tex, x, y, w, h, opacity, angles = flat, c1 = plain, c2 = c1, clipY = 1500, gloss = -999) {
    if (opacity <= .0001) return;
    over();
    sprite({ center: [x, y], size: [w, h], angles, pad: 0, zShift: 0, opacity, c1, c2, clipY, gloss }, [tex]);
    quad();
  }

  const glyphs = new Map();
  function glyph(str, px, weight = 600, track = -.05, mono = false) {
    const key = [str, px, weight, track, mono].join('/');
    if (glyphs.has(key)) return glyphs.get(key);
    const drawStr = mono ? str.replace(/·/g, '|') : str;
    const c = canvas(1, 1), ctx = c.getContext('2d');
    const family = mono ? 'Geist Mono' : 'Plus Jakarta Sans';
    function setup() {
      ctx.font = weight + ' ' + px * 2 + 'px "' + family + '"';
      ctx.letterSpacing = px * track * 2 + 'px';
      ctx.textRendering = 'geometricPrecision';
    }
    setup();
    const advance = ctx.measureText(drawStr).width / 2;
    const w = Math.ceil(advance + px * .42), h = Math.ceil(px * 1.57);
    c.width = w * 2;
    c.height = h * 2;
    setup();
    ctx.fillStyle = 'white';
    ctx.fillText(drawStr, px * .36, 2 * px * 1.12);
    const entry = { tex: texture(c), w, h, px, advance };
    glyphs.set(key, entry);
    return entry;
  }
  function type(g, x, y, opacity, c1 = white, c2 = c1, scale = 1, clipY = 1500, gloss = -999) {
    if (opacity <= .0001) return;
    stamp(g.tex, x + (g.w * .5 - g.px * .18) * scale, y + (g.h * .5 - g.px * 1.12) * scale, g.w * scale, g.h * scale, opacity, flat, c1, c2, clipY, gloss);
  }
  function centered(g, x, y, opacity, c1, c2, scale = 1, clipY = 1500, gloss = -999) {
    type(g, x - g.advance * .5 * scale, y, opacity, c1, c2, scale, clipY, gloss);
  }
  function pixelMark(x, y, size, opacity, angles = flat) {
    glow(x, y + 4, size * 3.8, size * 3.4, amber, opacity * .16);
    stamp(images['pixelogy.svg'], x, y, size, size, opacity, angles);
  }

  // -------------------------------------------------------------------------
  // ACT 1: Original 3D Volumetric Confocal Z-Stack Focal-Plane Prism (0.0s - 4.3s)
  // -------------------------------------------------------------------------
  function act1VolumetricOpening(t) {
    const exit = S(3.65, 4.32, t), a = 1 - exit;
    if (a <= .001) return;

    // Right Hero Visual: 6 actual 16-bit confocal optical Z-slices floating in 3D isometric space
    const unfold = arrival((t - .06) / 1.35);
    const collapse = S(3.55, 4.32, t);
    const cx = 1385 - 95 * collapse;
    const cy = 502 + 12 * sin(t * .78);
    const yaw = .48 - .14 * S(0, 3.85, t) + .35 * collapse;
    const pitch = .64 - .08 * S(0, 3.85, t) - .24 * collapse;
    const roll = -.20 + .06 * S(0, 3.85, t);
    const spacing = (14 + 46 * unfold) * (1 - .78 * collapse);
    const planeSz = 445 * (.86 + .14 * unfold) * (1 + .18 * collapse);

    // Calm focal-plane excitation laser scans smoothly from slice 0 -> slice 5
    const scanFocus = lerp(-.3, 5.3, S(.42, 3.45, t));

    glow(cx, cy, 860, 760, cyan, a * .072);
    glow(cx + 80, cy - 110, 620, 540, amber, a * .055);

    // Render back-to-front (k=0 bottom slice -> k=5 top slice) for clean translucent optical parallax
    for (let k = 0; k < 6; k++) {
      const sliceIn = arrival((t - .06 - k * .07) / .78);
      const active = exp(-((k - scanFocus) ** 2) / .65);
      const frac = k / 5;
      const rimCol = frac < .5 ? mix(cyan, teal, frac * 2) : mix(teal, amber, (frac - .5) * 2);
      const dy = (2.5 - k) * spacing;
      const zShift = (k - 2.5) * spacing * .55;

      over();
      zslice(
        {
          center: [cx, cy + dy],
          size: [planeSz, planeSz],
          angles: [yaw, pitch, roll],
          pad: 28,
          zShift,
          opacity: a * sliceIn * (.72 + .28 * active),
          focusHit: active,
          sliceIdx: k,
          rimCol,
        },
        [images['z' + k + '.png']],
      );
      quad();
    }

    // Subtle focal-depth telemetry readout cleanly anchored below the 3D Z-stack prism
    const metaA = arrival((t - .65) / .75) * a;
    const activeZ = min(16, max(1, Math.round(1 + (scanFocus / 5) * 15)));
    centered(
      glyph(`Z-STACK  ·  16-BIT LINEAR  ·  SLICE ${String(activeZ).padStart(2, '0')} / 16`, 17, 500, .09, true),
      cx,
      934 + 16 * (1 - metaA),
      metaA * .86,
      color('9db8d4'),
    );

    // Left Typography Lockup
    const sc = 1 + .018 * S(.45, 3.80, t) + exit * .025;
    const x = 114 - 96 * exit;
    const show = arrival((t - .20) / .72) * a;
    pixelMark(x + 26, 286 - 12 * (1 - show), 58, show);
    type(glyph('PIXELOGY  |  BIO-IMAGING WORKBENCH', 20, 500, .10, true), x + 70, 294 - 12 * (1 - show), show, color('c2d3ea'));

    function line(words, base, delay, highlight = false) {
      let cursor = x;
      for (const word of words) {
        const g = glyph(word, 96, 600, -.042);
        const v = arrival((t - delay) / .84);
        const y = base + (base - 540) * (sc - 1);
        let c = white, d = c;
        if (highlight) { c = color('76f5d2'); d = color('fbbf24'); }
        type(g, cursor, y + 106 * (1 - v), v * a, c, d, sc, y + 32, lerp(70, 1280, S(1.05, 3.35, t)));
        cursor += (g.advance + 22) * sc;
        delay += .12;
      }
    }
    line(['All', 'bio-imaging,'], 446, .34, false);
    line(['one', 'app.'], 566, .56, true);

    const sub = arrival((t - .88) / .75) * a;
    type(
      glyph('Paid suites + open-source tools  |  27.3 MiB Rust', 23, 500, .012, true),
      x,
      664 + 24 * (1 - sub),
      sub,
      color('a8c0d8'),
    );
  }

  // -------------------------------------------------------------------------
  // ACT 2: Live 16-bit 3D Confocal -> Laser Wipe -> 3D MIP + HeLa (4.3s - 9.6s)
  // -------------------------------------------------------------------------
  function act2Confocal(t) {
    const s = t - 4.3, dur = 5.3, f = unit(s / dur);
    const a = S(-.05, .44, s) * (1 - S(dur - .52, dur, s));
    if (a <= .001) return;

    const arr = 1 - arrival((s + .2) / 1.32);
    const leave = S(dur - .68, dur + .25, s);
    const flow = sin(f * PI);
    const anchorX = 1280 + 190 * arr - 100 * leave + 18 * cos(PI * f);
    const anchorY = 515 - 12 * flow + 90 * arr - 65 * leave;
    const z = (1 - .22 * arr - .28 * leave) * (.965 + .055 * f);
    const yaw = .21 - .19 * f + .48 * arr - .48 * leave;
    const pitch = -.05 + .09 * f - .13 * arr;
    const roll = -.025 + .04 * f + .05 * leave;
    const phase = -.5 + 2.4 * f;

    const layer = 5.0 * S(0.0, 2.55, s);
    const lo = min(4, floor(layer));
    const wipe = lerp(-.16, 1.30, S(2.05, 3.35, s));
    const mipIdx = s < 3.45 ? 0 : s < 4.25 ? 1 : 2;
    const mw = 1040 - 38 * flow;
    const mh = mw * (1124 / 1760);

    glow(anchorX + 120, anchorY - 60, mw * 1.55, mh * 1.65, cyan, a * .065);
    over();
    panel(
      {
        center: [anchorX, anchorY],
        size: [mw * z, mh * z],
        angles: [yaw - .12 + .22 * f, pitch, roll],
        pad: 120,
        zShift: 0,
        cropRect: fullCrop,
        theme: 3,
        opacity: a,
        phase,
        tint: cyan,
        laserCol: teal,
        split: wipe,
        blendZ: ease(layer - lo),
        reveal: 1,
      },
      [images['studio.png'], images['z' + lo + '.png'], images['z' + (lo + 1) + '.png'], images['mip' + mipIdx + '.png']],
    );
    quad();

    const hEnter = S(.55, 1.65, s);
    if (hEnter > .005) {
      const hx = anchorX - 365 * z + 50 * (1 - hEnter);
      const hy = anchorY + 258 * z + 36 * (1 - hEnter);
      const hw = 395 * z, hh = 272 * z;
      glow(hx, hy, hw * 1.45, hh * 1.45, teal, a * hEnter * .06);
      over();
      panel(
        {
          center: [hx, hy],
          size: [hw, hh],
          angles: [yaw - .18, pitch + .03, roll - .02],
          pad: 90,
          zShift: 0,
          cropRect: [0.14, 0.08, 0.72, 0.78],
          theme: 0,
          opacity: a * hEnter,
          phase: phase + .35,
          tint: teal,
          laserCol: teal,
          split: -1,
          blendZ: 0,
          reveal: 1,
        },
        [images['hela.png'], images['hela.png'], images['hela.png'], images['hela.png']],
      );
      quad();
    }

    const x = 116 - 44 * arr + 20 * leave;
    const enter = arrival((s + .02) / .78);
    const fade = 1 - S(dur - .55, dur, s);
    const logoA = a * arrival((s + .12) / .74);
    pixelMark(x + 42, 348 + 30 * (1 - enter), 86, logoA, [(1 - enter) * .72, 0, 0]);
    over();
    progress({ center: [x + 148, 351], size: [72, 16], pad: 0, zShift: 0, angles: flat, opacity: logoA, idx: 0, tint: cyan });
    quad();

    type(glyph('3D & Confocal.', 90, 700, -.042), x - 4, 524 + 86 * (1 - enter) - 20 * leave, a * enter, white, mix(white, cyan, .22), 1, 560);

    const hide = S(2.35, 2.72, s), show = arrival((s - 2.72) / .58);
    const desc = ['Confocal Z-stacks, 3D MIP,', 'and deconvolution.'];
    for (const [j, ln] of desc.entries()) {
      const rv = arrival((s - .12 - j * .08) / .76);
      type(glyph(ln, 40, 500, -.019), x, 622 + 53 * j + (1 - rv) * 40 - hide * 22, a * rv * (1 - hide), soft);
    }
    const altLbl = glyph('Paid + open source, unified', 29, 600, -.022);
    const altPaid = glyph('Imaris, Huygens & ZEN', 38, 600, -.019);
    const altOss = glyph('+ Fiji, Bio-Formats & napari', 34, 500, -.018);
    type(altLbl, x, 614 + (1 - show) * 26, show * fade, mix(cyan, white, .22), mix(cyan, white, .22));
    type(altPaid, x, 668 + (1 - show) * 26, show * fade, ice, ice, min(1, 560 / altPaid.advance));
    type(altOss, x, 718 + (1 - show) * 26, show * fade, soft, soft, min(1, 560 / altOss.advance));
  }

  // -------------------------------------------------------------------------
  // ACT 3: Blots, Local Manuscript Screening & Pathology (9.6s - 15.6s)
  // -------------------------------------------------------------------------
  function act3IntegrityPathology(t) {
    const s = t - 9.6, dur = 6.0, f = unit(s / dur);
    const a = S(-.05, .44, s) * (1 - S(dur - .52, dur, s));
    if (a <= .001) return;

    const arr = 1 - arrival((s + .2) / 1.32);
    const leave = S(dur - .68, dur + .25, s);
    const flow = sin(f * PI);
    const anchorX = 635 - 190 * arr + 100 * leave - 18 * cos(PI * f);
    const anchorY = 532 - 12 * flow + 90 * arr - 65 * leave;
    const z = (1 - .22 * arr - .28 * leave) * (.965 + .055 * f);
    const yaw = -(0.21 - .19 * f + .48 * arr - .48 * leave);
    const pitch = -.05 + .09 * f - .13 * arr;
    const roll = -(-.025 + .04 * f + .05 * leave);
    const phase = -.45 + 2.4 * f;

    const swap = S(2.65, 3.50, s);
    const firstW = 1 - S(2.68, 3.28, s);
    const secondW = S(3.02, 3.55, s);

    if (firstW > .005) {
      const sw = 805 * z, sh = 505 * z;
      const sx = anchorX - 92 * z, sy = anchorY - 72 * z - 90 * swap;
      glow(sx, sy, sw * 1.45, sh * 1.45, amber, a * firstW * .065);
      over();
      panel(
        {
          center: [sx, sy],
          size: [sw, sh],
          angles: [yaw - .54 * swap, pitch, roll],
          pad: 110,
          zShift: 0,
          cropRect: [0.0, 0.27, 1.0, 0.72],
          theme: 0,
          opacity: a * firstW,
          phase,
          tint: amber,
          laserCol: rose,
          split: -1,
          blendZ: 0,
          reveal: 1,
        },
        [images['scanner.png'], images['scanner.png'], images['scanner.png'], images['scanner.png']],
      );
      quad();

      const blotWipe = lerp(-.14, 1.25, S(.55, 2.05, s));
      const bw = 460 * z, bh = 340 * z;
      const bx = anchorX + 268 * z, by = anchorY + 208 * z - 66 * swap;
      glow(bx, by, bw * 1.4, bh * 1.4, rose, a * firstW * .062);
      over();
      panel(
        {
          center: [bx, by],
          size: [bw, bh],
          angles: [yaw + .18 - .58 * swap, pitch - .02, roll + .02],
          pad: 90,
          zShift: 0,
          cropRect: [0.02, 0.08, 0.96, 0.84],
          theme: 4,
          opacity: a * firstW,
          phase: phase + .4,
          tint: rose,
          laserCol: rose,
          split: blotWipe,
          blendZ: 0,
          reveal: 1,
        },
        [images['blot_clean.png'], images['blot_hilo.png'], images['blot_clean.png'], images['blot_hilo.png']],
      );
      quad();
    }

    if (secondW > .005) {
      const stereoWipe = lerp(-.14, 1.28, S(3.55, 5.05, s));
      const hw = 715 * z, hh = 610 * z;
      const hx = anchorX - 102 * z, hy = anchorY - 12 * z + 110 * (1 - swap);
      glow(hx, hy, hw * 1.45, hh * 1.45, amber, a * secondW * .065);
      over();
      panel(
        {
          center: [hx, hy],
          size: [hw, hh],
          angles: [yaw + .54 * (1 - swap), pitch, roll],
          pad: 110,
          zShift: 0,
          cropRect: [0.0, 0.06, 1.0, 0.88],
          theme: 2,
          opacity: a * secondW,
          phase: phase - .2,
          tint: amber,
          laserCol: amber,
          split: stereoWipe,
          blendZ: 0,
          reveal: S(3.02, 3.58, s),
        },
        [images['hdab_rgb.png'], images['hdab_stereo.png'], images['hdab_rgb.png'], images['hdab_stereo.png']],
      );
      quad();

      const rfIn = S(3.40, 4.18, s);
      if (rfIn > .005) {
        const rw = 420 * z, rh = 310 * z;
        const rx = anchorX + 280 * z, ry = anchorY + 198 * z + 34 * (1 - rfIn);
        glow(rx, ry, rw * 1.45, rh * 1.45, teal, a * secondW * rfIn * .068);
        over();
        panel(
          {
            center: [rx, ry],
            size: [rw, rh],
            angles: [yaw + .18, pitch + .02, roll - .02],
            pad: 90,
            zShift: 0,
            cropRect: [0.02, 0.06, 0.96, 0.90],
            theme: 0,
            opacity: a * secondW * rfIn,
            phase: phase + .45,
            tint: teal,
            laserCol: teal,
            split: -1,
            blendZ: 0,
            reveal: 1,
          },
          [images['brush_rf.png'], images['brush_rf.png'], images['brush_rf.png'], images['brush_rf.png']],
        );
        quad();
      }
    }

    const x = 1236 + 44 * arr - 20 * leave;
    const enter = arrival((s + .02) / .78);
    const fade = 1 - S(dur - .55, dur, s);
    const logoA = a * arrival((s + .12) / .74);
    pixelMark(x + 42, 348 + 30 * (1 - enter), 86, logoA, [-(1 - enter) * .72, 0, 0]);
    over();
    progress({ center: [x + 148, 351], size: [72, 16], pad: 0, zShift: 0, angles: flat, opacity: logoA, idx: 1, tint: amber });
    quad();

    const gSwitch = glyph('Switch in 1 click.', 84, 700, -.042);
    type(gSwitch, x - 4, 524 + 86 * (1 - enter) - 20 * leave, a * enter, white, mix(white, amber, .22), min(1, 595 / gSwitch.advance), 560);

    const hide = S(2.70, 3.10, s), show = arrival((s - 3.10) / .58);
    const desc = ['Blots, local screening,', 'histology, and spatial AI.'];
    for (const [j, ln] of desc.entries()) {
      const rv = arrival((s - .12 - j * .08) / .76);
      type(glyph(ln, 40, 500, -.019), x, 622 + 53 * j + (1 - rv) * 40 - hide * 22, a * rv * (1 - hide), soft);
    }
    const altLbl = glyph('Paid + open source, unified', 29, 600, -.022);
    const altPaid = glyph('Image Lab, HALO & Proofig', 38, 600, -.019);
    const altOss = glyph('+ QuPath, Ilastik & CellProfiler', 34, 500, -.018);
    type(altLbl, x, 614 + (1 - show) * 26, show * fade, mix(amber, white, .22), mix(amber, white, .22));
    type(altPaid, x, 668 + (1 - show) * 26, show * fade, ice, ice, min(1, 575 / altPaid.advance));
    type(altOss, x, 718 + (1 - show) * 26, show * fade, soft, soft, min(1, 575 / altOss.advance));
  }

  // -------------------------------------------------------------------------
  // ACT 4: Sensor-Grid Consolidation & Crisp Open-Source Climax (15.6s - 21.4s)
  // -------------------------------------------------------------------------
  function act4Consolidation(t) {
    const u = t - 15.6;
    if (u < -.05) return;

    // Beat 4A (u = 0.0 .. 3.15): Easy to switch + zero lock-in bio-imaging interop
    if (u < 3.25) {
      const show = arrival((u + .04) / .78);
      const hide = S(2.55, 3.12, u);
      const a = show * (1 - hide);
      glow(960, 480, 1240, 360, cyan, a * .055);
      centered(glyph('Easy to switch. Zero lock-in.', 86, 600, -.040), 960, 444 + 78 * (1 - show) - 26 * hide, a, white, color('8df4df'), 1, 492);

      // Luminous scanning hairline rule
      plus();
      ruleLine({
        center: [960, 520],
        size: [1160, 28],
        angles: flat,
        pad: 0,
        zShift: 0,
        c1: cyan,
        c2: amber,
        opacity: a * .95,
        sweep: lerp(-.15, 1.15, S(.35, 2.55, u)),
      });
      quad();

      const s1 = arrival((u - .30) / .70) * (1 - hide);
      const s2 = arrival((u - .50) / .70) * (1 - hide);
      centered(
        glyph('Reads .czi .nd2 .lif .svs .qptiff .gel  |  Fiji .roi & QuPath .geojson', 24, 500, .008, true),
        960,
        594 + 26 * (1 - s1) - 16 * hide,
        s1,
        color('d4e3f4'),
      );
      centered(
        glyph('Fiji Keymap  |  Exports Python & .ijm  |  8 modes, 35+ assays, 45 MCP tools', 23, 500, .012, true),
        960,
        648 + 26 * (1 - s2) - 16 * hide,
        s2,
        color('8faac6'),
      );
    }

    // Beat 4B (u = 2.95 .. 5.85): Ultra-clean precision climax
    if (u < 2.92) return;
    const exit = S(5.15, 5.82, u);
    const v0 = arrival((u - 2.98) / .72);
    const v1 = arrival((u - 3.20) / .74);
    const a = v0 * (1 - exit);
    glow(960, 520, 1260, 440, teal, a * .06);
    glow(740, 520, 620, 380, amber, a * .048);

    const g1 = glyph('Free. Local.', 112, 700, -.042);
    const g2 = glyph('Open source.', 112, 600, -.042);
    const gap = 36;
    const startX = 960 - (g1.advance + gap + g2.advance) / 2;
    const glossX = lerp(-120, 2100, S(3.55, 5.10, u));
    type(g1, startX, 540 + (1 - v0) * 102 - exit * 54, v0 * (1 - exit), color('fef3c7'), color('6ef2d6'), 1, 588, glossX);
    type(g2, startX + g1.advance + gap, 540 + (1 - v1) * 102 - exit * 54, v1 * (1 - exit), white, ice, 1, 588, glossX);

    const sub = arrival((u - 3.55) / .72) * (1 - exit);
    centered(
      glyph('$0 forever  |  27.3 MiB Rust  |  Desktop, Browser & Slurm HPC  |  MIT', 24, 500, .020, true),
      960,
      646 + 28 * (1 - sub) - exit * 20,
      sub,
      color('bfd2e6'),
    );
  }

  // -------------------------------------------------------------------------
  // ACT 5: Crisp Optical Aperture Rings Endcard (21.4s - 25.0s)
  // -------------------------------------------------------------------------
  function act5Endcard(t) {
    const u = t - 21.4;
    if (u < -.05) return;
    const enter = arrival((u + .04) / .90);
    const label = arrival((u - .18) / .84);
    const tag = arrival((u - .34) / .80);
    const url = arrival((u - .50) / .80);
    const zoom = 1 + .028 * S(0, 3.6, u);

    pixelMark(960, 326 - (1 - enter) * 44, 146 * zoom, enter, [1.05 * (1 - enter), 0, 0]);
    centered(glyph('Pixelogy', 118, 700, -.044), 960, 536 + (1 - label) * 74, label, white, ice, zoom, 582, lerp(0, 2010, S(.75, 2.75, u)));
    centered(glyph('Paid & open-source bio-imaging, in one app.', 33, 600, -.020), 960, 616 + (1 - tag) * 28, tag, color('8df4df'), color('fef3c7'), zoom);
    centered(glyph('github.com/jameshyojaelee/Pixelogy', 30, 500, .020, true), 960, 688 + (1 - url) * 22, url, color('b6d7ff'), color('8df4df'), zoom);
    centered(glyph('Optional bridges: pStash, SigCurve, FlowCyto & FigSmith  |  openscienceinfra.com', 19, 500, .022, true), 960, 738 + (1 - url) * 18, url * .84, color('93adc7'), color('93adc7'), zoom);

    const foot = arrival((u - .65) / .78);
    if (foot > .001) {
      over();
      scrim({ center: [960, 1016], size: [1580, 190], angles: flat, pad: 0, zShift: 0, opacity: foot * .92 });
      quad();
      const fCol = color('a3b4ca');
      centered(glyph('Research use only  ·  Not for clinical diagnosis.', 16, 500, .016), 960, 998 + (1 - foot) * 12, foot * .88, fCol);
      centered(
        glyph('Third-party names are trademarks of their respective owners. Independent MIT project; not affiliated or endorsed.', 16, 500, .012),
        960,
        1026 + (1 - foot) * 12,
        foot * .82,
        fCol,
      );
    }
  }

  // Half-float optical bloom + soft highlight shoulder + gentle dither (smudge-free for WebP & H.264)
  const blur = shader(fullVS, `
    in vec2 uv;
    uniform sampler2D tex0; uniform vec2 delta;
    void main() {
      vec3 s = vec3(0.);
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++)
        s += texture(tex0, uv + vec2(i, j) * delta).rgb * (i == 0 ? 2. : 1.) * (j == 0 ? 2. : 1.);
      frag = vec4(s / 16., 1.);
    }`);

  const finish = shader(fullVS, `
    in vec2 uv;
    uniform sampler2D tex0, tex1, tex2;
    uniform float fade;
    void main() {
      vec3 c = texture(tex0, uv).rgb;
      vec3 bloom = vec3(0.);
      for (int i = 0; i < 8; i++) {
        vec2 v = vec2(cos(float(i) * .785398), sin(float(i) * .785398));
        bloom += .015 * texture(tex1, uv + v * vec2(.0024, .0043)).rgb;
        bloom += .008 * texture(tex2, uv + v * vec2(.010, .018)).rgb;
      }
      c += max(vec3(0.), bloom - .018) * .58;
      vec3 knee = max(c - .82, 0.);
      c = min(c, .82) + .19 * (1. - exp(-knee * 7.));
      float grain = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))) - .5;
      c += grain * (0.55 / 255.);
      frag = vec4(mix(vec3(5, 7, 11) / 255., c, fade), 1.);
    }`);

  function post(t) {
    opaque();
    for (const [src, dst, d] of [[scene, haze, 2.5], [haze, flare, 1.8], [flare, mist, 1.75]]) {
      target(dst);
      blur({ delta: [d / src.w, d / src.h] }, [src.tex]);
      tri();
    }
    target(null);
    finish({ fade: S(0, .52, t) * (1 - S(24.25, 24.98, t)) }, [scene.tex, flare.tex, mist.tex]);
    tri();
  }

  async function renderFrame(frame) {
    const t = frame / FPS;

    const act2 = S(4.08, 4.68, t) * (1 - S(9.35, 9.90, t));
    const act3 = S(9.35, 9.90, t) * (1 - S(15.30, 15.90, t));
    const act4 = S(15.30, 15.90, t) * (1 - S(21.05, 21.70, t));
    const act5 = S(21.05, 21.75, t);
    const act1 = 1 - S(3.85, 4.45, t);

    // Focus point tracks the visual hero smoothly across every act
    let fx = 1385, fy = 540;
    if (t >= 4.0 && t < 9.6) {
      const k = S(4.0, 4.7, t);
      fx = lerp(1385, 1280, k);
      fy = lerp(540, 515, k);
    } else if (t >= 9.6 && t < 15.6) {
      const k = S(9.45, 10.15, t);
      fx = lerp(1280, 635, k);
      fy = lerp(515, 532, k);
    } else if (t >= 15.6) {
      const k = S(15.35, 16.05, t);
      fx = lerp(635, 960, k);
      fy = lerp(532, 540, k);
    }

    const colA = mix(mix(cyan, amber, act3), teal, act4 * .5 + act5 * .35);
    const colB = mix(mix(amber, rose, act3), amber, act4 + act5);

    // Confocal laser scanline sweeps cleanly on act cuts (4.3s, 9.6s, 15.6s)
    const cut1 = S(4.06, 4.62, t), cut2 = S(9.36, 9.92, t), cut3 = S(15.36, 15.92, t);
    let scanX = -300, scanAmt = 0;
    if (cut1 > 0 && cut1 < 1) { scanX = lerp(-120, 2040, cut1); scanAmt = sin(cut1 * PI); }
    else if (cut2 > 0 && cut2 < 1) { scanX = lerp(2040, -120, cut2); scanAmt = sin(cut2 * PI); }
    else if (cut3 > 0 && cut3 < 1) { scanX = lerp(-120, 2040, cut3); scanAmt = sin(cut3 * PI); }

    const ringsAmt = max(act1 * .95, act5 * .95);
    const gridAmt = max(act1 * .22, max(act2 * .14, max(act3 * .14, act4 * .78)));

    target(scene);
    opaque();
    stageBg({ t, ringsAmt, gridAmt, scanX, scanAmt, finale: act5, focus: [fx, fy], colA, colB });
    tri();

    if (t < 4.38) act1VolumetricOpening(t);
    if (t >= 4.18 && t < 9.72) act2Confocal(t);
    if (t >= 9.48 && t < 15.72) act3IntegrityPathology(t);
    if (t >= 15.48 && t < 21.55) act4Consolidation(t);
    if (t >= 21.25) act5Endcard(t);

    post(t);
    const pixels = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const err = gl.getError();
    if (err !== gl.NO_ERROR || gl.isContextLost()) throw Error('WebGL error ' + err + ' at frame ' + frame);
    return pixels;
  }

  window.render = async (sequence) => {
    await init();
    for (const n of sequence) {
      const body = await renderFrame(n);
      const response = await fetch('/frame/' + n, { method: 'POST', body });
      if (!response.ok) throw Error('Frame ' + n + ': ' + (await response.text()));
    }
  };
}

// ---------------------------------------------------------------------------
// Local Transport + FFmpeg Master H.264 + Animated WebP + Contact Sheet QC
// ---------------------------------------------------------------------------
const proofFrames = (proof?.split('=')[1]?.split(',').map(Number) ?? checks).map((x) => Math.round(x * FPS));
const sequence = proof ? proofFrames : Array.from({ length: frames }, (_, i) => i);
let encoder, webpRawEncoder, received = 0;
const bytes = W * H * 4;
const webpRawDir = join(scratch, 'webp_rgb_direct');
mkdirSync(webpRawDir, { recursive: true });

function png(data, name) {
  execFileSync(
    'ffmpeg',
    ['-loglevel', 'error', '-y', '-f', 'rawvideo', '-video_size', W + 'x' + H, '-pixel_format', 'rgba', '-i', 'pipe:0', '-frames:v', '1', '-pix_fmt', 'rgb24', name],
    { input: data, cwd: scratch },
  );
}

const job = Promise.withResolvers();
let finished;

function startEncoder() {
  encoder = spawn(
    'ffmpeg',
    [
      '-loglevel', 'error', '-y',
      '-f', 'rawvideo', '-s', W + 'x' + H, '-pixel_format', 'rgba', '-framerate', String(FPS), '-i', 'pipe:0',
      '-an',
      '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p',
      '-c:v', 'libx264', '-profile:v', 'high', '-level:v', '4.2', '-crf', '16', '-preset', 'slow',
      '-maxrate', '4800k', '-bufsize', '19200k',
      '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
      'raw-master.mp4',
    ],
    { cwd: scratch, stdio: ['pipe', 'ignore', 'inherit'] },
  );
  finished = once(encoder, 'exit');
  encoder.on('error', job.reject);
  encoder.stdin.on('error', job.reject);

  // Clean direct full-range RGB stream (15 fps) straight from WebGL2 to avoid
  // double lossy H.264 -> WebP compression and dark chroma smudges.
  for (const old of execFileSync('sh', ['-c', `ls "${webpRawDir}" 2>/dev/null || true`], { encoding: 'utf8' }).split('\n').filter(Boolean)) {
    try { execFileSync('rm', ['-f', join(webpRawDir, old)]); } catch {}
  }
  webpRawEncoder = spawn(
    'ffmpeg',
    [
      '-loglevel', 'error', '-y',
      '-f', 'rawvideo', '-s', W + 'x' + H, '-pixel_format', 'rgba', '-framerate', String(FPS / WEBP_STRIDE), '-i', 'pipe:0',
      '-pix_fmt', 'rgb24',
      '-compression_level', '2',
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
  // Encode directly from uncompressed full-range WebGL2 RGB frames (no H.264 double-loss!)
  // using pure full-frame keyframes (minimize_size=False, kmin=0, kmax=1) so libwebp never
  // delta-crops bounding boxes and leaves a black left seam or rectangular smudges.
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

# Pure keyframe (kmin=0, kmax=1) full-frame WebP under 7.5 MB (zero delta seams/smudges)
candidates = [
    (1024, 576, 15.0, 82),
    (960,  540, 15.0, 82),
    (1024, 576, 12.0, 84),
    (960,  540, 12.0, 84),
]

for w, h, target_fps, q in candidates:
    if target_fps < base_fps - 0.1:
        n_out = max(2, round(len(paths) * target_fps / base_fps))
        selected = [paths[round(i * (len(paths) - 1) / (n_out - 1))] for i in range(n_out)]
        dur = round(1000.0 / target_fps)
    else:
        selected = paths
        dur = round(1000.0 / base_fps)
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
    print(f'WebP direct-RGB keyframes ({w}x{h}@{target_fps:.1f}fps q={q}, {len(imgs)}f, kmax=1): {sz / 1048576:.2f} MB', flush=True)
    if sz <= 7.5 * 1024 * 1024:
        sys.exit(0)
print(f'ERROR: WebP still exceeded 7.5 MB ({webp_out.stat().st_size} bytes)', file=sys.stderr)
sys.exit(1)
`;
  const out = execFileSync('python3', ['-c', pyScript, scratch, webpRawDir, webpOut, String(FPS / WEBP_STRIDE)], { encoding: 'utf8' });
  process.stdout.write(out);
}

function verify() {
  const master = join(qcOnly ? qcOut : scratch, movie);
  const { streams, format } = JSON.parse(
    execFileSync('ffprobe', ['-v', 'error', '-show_streams', '-show_format', '-of', 'json', master]),
  );
  const s = streams[0];
  assert.deepEqual(
    [streams.length, s.width, s.height, s.codec_name, s.profile, s.pix_fmt, s.avg_frame_rate, +s.nb_frames, +format.duration],
    [1, W, H, 'h264', 'High', 'yuv420p', '60/1', frames, DURATION],
  );
  assert.deepEqual([s.color_space, s.color_primaries, s.color_transfer, s.sample_aspect_ratio], ['bt709', 'bt709', 'bt709', '1:1']);
  const file = readFileSync(master);
  assert(file.indexOf('moov') > 0 && file.indexOf('moov') < file.indexOf('mdat'));
  console.log(`Verified H.264 High 1080p60 BT.709 faststart, ${DURATION}s, ${(Number(format.size) / 1048576).toFixed(2)} MB`);

  const selection = checks.map((t) => 'eq(n\\,' + Math.round(t * FPS) + ')').join('+');
  const rgb = 'scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24,setparams=color_trc=iec61966-2-1:color_primaries=bt709:colorspace=gbr';
  ff('-xerror', '-i', master, '-vf', 'select=' + selection + ',' + rgb, '-fps_mode', 'passthrough', '-start_number', '0', 'qc%d.png');
  checks.forEach((_, i) => expose('qc' + i + '.png', join(scratch, 'qc' + i + '.png')));
}

const server = createServer(async (req, res) => {
  try {
    if (req.url === '/') {
      res.setHeader('Content-Type', 'text/html');
      return res.end(`<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,">
        <title>Pixelogy Cinema</title><script type="module">
        try {
          console.log = msg => fetch('/log', { method: 'POST', body: msg });
          await (${studio.toString()})(${JSON.stringify({ fonts, W, H, FPS })});
          if (!${qcOnly || encodeOnly}) await window.render(${JSON.stringify(sequence)});
          const r = await fetch('/verify', { method: 'POST' });
          if (!r.ok) throw Error(await r.text());
          const body = await window.contact(${JSON.stringify(checks)});
          await fetch('/complete', { method: 'POST', body });
        } catch (e) { await fetch('/error', { method: 'POST', body: String(e) + ' ' + e.stack }); }
        </script>`);
    }
    if (req.method === 'POST') {
      assert.equal(req.headers.origin, 'http://127.0.0.1:' + server.address().port);
      if (req.url === '/frame/' + sequence[received] && !qcOnly) {
        const data = Buffer.allocUnsafe(bytes);
        let size = 0;
        for await (const chunk of req) { data.set(chunk, size); size += chunk.length; }
        assert.equal(size, bytes);
        const idx = received++;
        const n = sequence[idx];
        if (proof) {
          const fname = 'qc' + idx + '.png';
          png(data, fname);
          expose(fname, join(scratch, fname));
        } else {
          if (n === POSTER_FRAME) png(data, poster);
          if (!encoder.stdin.write(data)) await once(encoder.stdin, 'drain');
          if (n % WEBP_STRIDE === 0 && webpRawEncoder) {
            if (!webpRawEncoder.stdin.write(data)) await once(webpRawEncoder.stdin, 'drain');
          }
        }
        if (received % 120 === 0 || proof) console.log('Rendered', received, '/', sequence.length);
        return res.end('ok');
      }
      let body = '';
      for await (const chunk of req) body += chunk;
      if (req.url === '/log') console.log(body);
      else if (req.url === '/error') throw Error(body);
      else if (req.url === '/verify') {
        if (!qcOnly && !encodeOnly) assert.equal(received, sequence.length);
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
        if (!proof && !qcOnly) encodeReadmeWebp();
        if (!proof) verify();
      } else if (req.url === '/complete') {
        const data = Buffer.from(body, 'base64');
        assert.equal(data.toString('ascii', 1, 4), 'PNG');
        writeFileSync(join(scratch, sheet), data);
        copyFileSync(join(scratch, sheet), join(qcOut, sheet));
        if (!proof && !qcOnly) {
          copyFileSync(join(scratch, movie), join(qcOut, movie));
          copyFileSync(join(scratch, movie), join(qcOut, 'pixelogy-x.mp4'));
          copyFileSync(join(scratch, webpOut), join(assetsOut, webpOut));
          copyFileSync(join(scratch, poster), join(assetsOut, poster));
        }
        job.resolve();
      } else {
        throw Error('Unexpected upload: ' + req.url);
      }
      return res.end('ok');
    }
    const p = assets.get(req.url);
    if (!p) { res.writeHead(404); return res.end(); }
    res.setHeader('Content-Type', p.endsWith('.ttf') ? 'font/ttf' : p.endsWith('.svg') ? 'image/svg+xml' : 'image/png');
    res.end(readFileSync(p));
  } catch (e) {
    res.writeHead(500);
    res.end(String(e));
    job.reject(e);
  }
});

if (!qcOnly && !encodeOnly) sources();
server.listen(0, '127.0.0.1');
await once(server, 'listening');
let browser;
try {
  if (!proof && !qcOnly && !encodeOnly) startEncoder();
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
  console.log(proof ? 'Proof contact sheet ready: ' + join(qcOut, sheet) : '25s Pixelogy cinema master + direct-RGB WebP + poster ready!');
} finally {
  encoder?.stdin.end();
  webpRawEncoder?.stdin.end();
  browser?.kill('SIGTERM');
  server.close();
}
