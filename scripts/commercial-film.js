/**
 * In-page renderer for the Pixelogy flagship commercial ("The Wall").
 *
 * A 3x3 wall of real assays, one full-frame tile each. The camera visits the eight outer tiles
 * clockwise and returns to the exact opening frame. Canvas2D draws images and type, WebGL2 draws
 * the tissue shader and the 3D confocal surfaces. `renderFrame(t)` is a pure function of time, so
 * frames can be rendered in any order by any number of browsers.
 *
 * All measurements and layers are loaded from `commercial-data.mjs` output. This file only draws.
 */
export const W = 1920;
export const H = 1080;
export const FPS = 60;
/** The storyboard is counted in 1/12 s steps so the 60 fps master and 12 fps README cut agree. */
const u = (steps) => steps / 12;
export const LOOP = u(324); // 27.0 s, first frame === last frame
export const FINALE = 2.5; // editorial end card, master only

const GAP = 0.022;
const TILES = {
  ag: [0, 0], blot: [1, 0], cells: [2, 0],
  fig: [0, 1], logo: [1, 1], col: [2, 1],
  brain: [0, 2], slide: [1, 2], vol: [2, 2],
};
/** Beat windows: arrive, leave. The camera travels between them. */
const BEATS = [
  ['blot', u(21), u(61)],
  ['cells', u(66), u(112)],
  ['col', u(117), u(134)],
  ['vol', u(139), u(163)],
  ['slide', u(168), u(232)],
  ['brain', u(237), u(265)],
  ['fig', u(270), u(290)],
  ['ag', u(295), u(313)],
];
const PUSH = [u(15), u(21)];
const PULL = [u(313), u(322)];
/** README segment boundaries (1/12 s steps): every cut in content or camera starts a keyframe. */
export const SEGMENTS = [0, 16, 21, 46, 61, 66, 77, 87, 97, 112, 117, 134, 139, 163, 168, 188, 205, 219, 232, 237, 265, 270, 290, 295, 313, 322];

const C = {
  ink: '#0f172a', white: '#f8fafc', amber: '#f59e0b', porcelain: '#eef3f7', paper: '#fafcfd',
  night: '#080d18', cyan: '#67e8f9', cobalt: '#1d4ed8', red: '#e11d48', magenta: '#ff1c8c',
  slate: '#475569', mist: '#94a3b8', rust: '#a05204', gold: '#fdc85a',
};
const SANS = '"Plus Jakarta Sans"';
const MONO = '"Geist Mono"';

const clamp01 = (x) => Math.max(0, Math.min(1, x));
const ss = (a, b, t) => {
  const x = clamp01((t - a) / (b - a));
  return x * x * (3 - 2 * x);
};
const easeOut = (x) => 1 - (1 - clamp01(x)) ** 3;
const mix = (a, b, k) => a + (b - a) * k;
const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

export const makeCanvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
function context(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

async function bytes(name, Type = Uint8Array) {
  const res = await fetch('/data/' + name);
  if (!res.ok) throw Error('missing layer ' + name);
  return new Type(await res.arrayBuffer());
}
async function picture(url) {
  const im = new Image();
  im.src = url;
  await im.decode();
  return im;
}

/** Build a canvas of size w x h from a per-pixel writer `(i, out, o) => void`. */
function paint(w, h, write) {
  const cv = makeCanvas(w, h);
  const ctx = context(cv);
  const img = ctx.createImageData(w, h);
  for (let i = 0, o = 0; i < w * h; i++, o += 4) {
    img.data[o + 3] = 255;
    write(i, img.data, o);
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

export async function createFilm() {
  const fonts = [[SANS, 500, 'P500'], [SANS, 600, 'P600'], [SANS, 700, 'P700'], [MONO, 500, 'G500']];
  await Promise.all(
    fonts.map(async ([family, weight, file]) => {
      const face = new FontFace(family.replaceAll('"', ''), `url(/fonts/${file}.ttf)`, { weight: String(weight) });
      document.fonts.add(await face.load());
    }),
  );
  await document.fonts.ready;

  const meta = await (await fetch('/data/meta.json')).json();
  const studioMeta = await (await fetch('/data/studio.json')).json();
  const [iconSvg, studio, he] = await Promise.all([
    picture('/icon.svg'),
    picture('/data/studio.png'),
    picture('/data/visium_he.png'),
  ]);
  // One fixed raster of the vector icon, so every size of it resamples from the same pixels.
  const icon = makeCanvas(1024, 1024);
  context(icon).drawImage(iconSvg, 0, 0, 1024, 1024);

  // ---------------------------------------------------------------- type and shared marks
  const font = (weight, size, family = SANS) => `${weight} ${size}px ${family}`;
  function label(ctx, text, x, y, f, color, align = 'left', alpha = 1, base = 'alphabetic') {
    if (alpha <= 0.004) return;
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.font = f;
    ctx.textAlign = align;
    ctx.textBaseline = base;
    ctx.fillStyle = color;
    // U+200C splits a string into separately shaped runs, so "10x" keeps its letter x.
    const runs = text.split('\u200c');
    for (const run of runs) {
      ctx.fillText(run, x, y);
      if (runs.length > 1) x += ctx.measureText(run).width;
    }
    ctx.restore();
  }
  function scrim(ctx, dark, alpha = 1, top = 0.58) {
    if (alpha <= 0.004) return;
    const g = ctx.createLinearGradient(0, H * top, 0, H);
    const c = dark ? [7, 11, 20] : [250, 252, 253];
    for (let k = 0; k <= 8; k++) {
      const x = k / 8;
      g.addColorStop(x, rgb(c, alpha * (dark ? 0.94 : 0.965) * ss(0, 0.72, x)));
    }
    ctx.fillStyle = g;
    ctx.fillRect(0, H * top, W, H * (1 - top));
  }
  /** Headline, one support line, optional right-hand tag. */
  function caption(ctx, { head, support, dark, a = 1, sa = a, tag }) {
    const rise = (1 - a) * 14;
    label(ctx, head, 84, 922 + rise, font(700, 105), dark ? C.white : C.ink, 'left', a);
    if (support) label(ctx, support, 88, 1008 + rise, font(600, 54), dark ? C.gold : C.rust, 'left', sa);
    if (tag) label(ctx, tag, W - 84, 1008, font(600, 46), dark ? '#cbd5e1' : C.slate, 'right', 1);
  }
  /** The focal click marker from the Pixelogy icon. */
  function focal(ctx, x, y, size, pulse = -1) {
    ctx.save();
    if (pulse >= 0 && pulse < 1) {
      ctx.globalAlpha = (1 - pulse) * 0.9;
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 8 * (1 - pulse) + 2;
      ctx.beginPath();
      ctx.arc(x, y, size * (1 + pulse * 3.4), 0, 7);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    ctx.beginPath();
    ctx.roundRect(x - size, y - size, size * 2, size * 2, size * 0.5);
    ctx.fillStyle = C.amber;
    ctx.fill();
    ctx.lineWidth = size * 0.34;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.restore();
  }

  // ---------------------------------------------------------------- WebGL2 (tissue, volume)
  const glCanvas = makeCanvas(W, H);
  const gl = glCanvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, alpha: false });
  if (!gl) throw Error('WebGL2 is required');
  gl.getExtension('OES_texture_float_linear');
  const VERT = `#version 300 es
    void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }`;
  function program(frag) {
    const pr = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
      gl.attachShader(pr, sh);
    }
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(pr));
    return pr;
  }
  function texture2d(data, w, h, channels) {
    const float = data instanceof Float32Array;
    const internal = float ? gl.R32F : channels === 3 ? gl.RGB8 : gl.R8;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const tx = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tx);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, channels === 3 ? gl.RGB : gl.RED, float ? gl.FLOAT : gl.UNSIGNED_BYTE, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return { target: gl.TEXTURE_2D, tx };
  }
  function texture3d(data, { nx, ny, nz }, filter) {
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const tx = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, tx);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, nx, ny, nz, 0, gl.RED, gl.UNSIGNED_BYTE, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, k, filter);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.CLAMP_TO_EDGE);
    return { target: gl.TEXTURE_3D, tx };
  }
  /** Run one full-screen shader at w x h and hand back the GL canvas region. */
  function shade(ctx, pr, textures, uniforms, w, h) {
    gl.viewport(0, 0, w, h);
    gl.useProgram(pr);
    Object.entries(textures).forEach(([name, { target, tx }], i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(target, tx);
      gl.uniform1i(gl.getUniformLocation(pr, name), i);
    });
    for (const [name, v] of Object.entries({ uSize: [w, h], ...uniforms })) {
      const loc = gl.getUniformLocation(pr, name);
      if (Array.isArray(v)) gl[`uniform${v.length}fv`](loc, v);
      else gl.uniform1f(loc, v);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.finish();
    ctx.drawImage(glCanvas, 0, H - h, w, h, 0, 0, W, H);
  }
  /** Device pixels the current tile covers, so shaders run at the size they are shown. */
  const shownSize = (ctx) => {
    const k = Math.min(1, ctx.getTransform().a);
    return [Math.max(2, Math.round(W * k)), Math.max(2, Math.round(H * k))];
  };

  // ---------------------------------------------------------------- 1. blots
  const blotRaw = await bytes('blot.u16', Uint16Array);
  const BLOT = { x: 58, y: 132, w: 680, h: 383 };
  const LANE = meta.blot.lane1;
  const blotCanvas = makeCanvas(BLOT.w, BLOT.h);
  const blotCtx = context(blotCanvas);
  const blotImg = blotCtx.createImageData(BLOT.w, BLOT.h);
  /** `k` swings the display window and gamma. Raw pixels are only ever read. */
  function renderBlot(k) {
    const lo = 52500 + (k > 0 ? 3900 * k : 1700 * k);
    const hi = 62300 + (k < 0 ? -5200 * k : 0);
    const gamma = 1 + 0.65 * Math.max(k, 0);
    const lut = new Uint8ClampedArray(65536);
    for (let v = 0; v < 65536; v++) lut[v] = clamp01((v - lo) / (hi - lo)) ** gamma * 236 + 14;
    const d = blotImg.data;
    for (let y = 0, o = 0; y < BLOT.h; y++) {
      for (let x = 0; x < BLOT.w; x++, o += 4) {
        d[o] = d[o + 1] = d[o + 2] = lut[blotRaw[(y + BLOT.y) * meta.blot.w + x + BLOT.x]];
        d[o + 3] = 255;
      }
    }
    blotCtx.putImageData(blotImg, 0, 0);
  }
  const demo = await bytes('demo_blot.u16', Uint16Array);
  const demoClip = await bytes('demo_clip.u8');
  const DB = meta.demoBlot;
  const demoCanvas = paint(DB.w, DB.h, (i, d, o) => {
    d[o] = d[o + 1] = d[o + 2] = (1 - clamp01((demo[i] / 65535) * 1.16) ** 0.72) * 228 + 20;
  });
  const demoMargin = (() => {
    const d = context(demoCanvas).getImageData(DB.w - 6, 0, 6, DB.h).data;
    const sum = d.reduce((a, v, i) => a + (i % 4 === 0 ? v : 0), 0);
    return rgb(Array(3).fill(Math.round(sum / (d.length / 4))));
  })();
  const clipCanvas = paint(DB.w, DB.h, (i, d, o) => {
    d[o] = 255;
    d[o + 1] = 28;
    d[o + 2] = 140;
    d[o + 3] = demoClip[i] ? 255 : 0;
  });
  const clipBox = (() => {
    let [x0, y0, x1, y1] = [1e9, 1e9, 0, 0];
    demoClip.forEach((c, i) => {
      if (!c) return;
      const x = i % DB.w;
      const y = (i / DB.w) | 0;
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x + 1);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y + 1);
    });
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 };
  })();
  const DISPLAY_END = u(25);

  function drawBlot(ctx, t) {
    const poster = t < 0;
    if (poster || t < DISPLAY_END) {
      const phase = poster ? 0 : clamp01((t - 0.3) / 1.6);
      const k = Math.sin(phase * 2 * Math.PI) * (phase < 1 ? 1 : 0);
      renderBlot(k);
      const s = W / BLOT.w;
      ctx.drawImage(blotCanvas, 0, 0, W, BLOT.h * s);
      const x0 = (LANE.centerX - LANE.widthPx / 2 - BLOT.x) * s;
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.roundRect(x0, 24, LANE.widthPx * s, 796, 14);
      ctx.stroke();
      if (poster) return;
      const a = ss(0, 0.22, t);
      scrim(ctx, false, a);
      caption(ctx, { head: 'Display \u2260 Quantification', support: 'Contrast moves. The measurement does not.', dark: false, a });
      // Display slider moves, the raw measurement does not.
      const [sx0, sx1, sy] = [W - 84 - 470, W - 84, 820];
      ctx.save();
      ctx.globalAlpha = a;
      ctx.lineCap = 'round';
      ctx.lineWidth = 8;
      ctx.strokeStyle = '#cbd5e1';
      ctx.beginPath();
      ctx.moveTo(sx0, sy);
      ctx.lineTo(sx1, sy);
      ctx.stroke();
      ctx.fillStyle = C.ink;
      ctx.beginPath();
      ctx.arc(mix(sx0, sx1, 0.5 + 0.44 * k), sy, 20, 0, 7);
      ctx.fill();
      ctx.restore();
      label(ctx, LANE.area.toLocaleString('en-US'), sx1, 922, font(500, 78, MONO), C.cobalt, 'right', a);
      label(ctx, 'lane 1, raw pixels', sx1, 1008, font(600, 54), C.slate, 'right', a);
      return;
    }
    const q = t - DISPLAY_END;
    const zoom = mix(2.5, 3.5, easeOut(q / 1.2));
    const cx = mix(clipBox.x - 110, clipBox.x - 44, easeOut(q / 1.2));
    // The blot ends right of its last lane. The label margin beyond it takes the blot background tone.
    ctx.fillStyle = demoMargin;
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.translate(W / 2, 400);
    ctx.scale(zoom, zoom);
    ctx.translate(-cx, -clipBox.y);
    ctx.drawImage(demoCanvas, 0, 0);
    // Clipped pixels are marked on the native grid, before any display interpolation.
    const flash = q < 0.2 ? 0 : q < 0.34 ? 1 : q < 0.46 ? 0 : 1;
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = flash;
    ctx.drawImage(clipCanvas, 0, 0);
    ctx.restore();
    const lx = W / 2 + (clipBox.x + clipBox.w / 2 - cx) * zoom;
    const la = ss(0.46, 0.62, q);
    if (la > 0) {
      ctx.save();
      ctx.globalAlpha = la;
      ctx.strokeStyle = C.magenta;
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(lx + 66, 400);
      ctx.lineTo(lx + 150, 400);
      ctx.stroke();
      ctx.restore();
      label(ctx, `${DB.clipped} px clipped`, lx + 174, 424, font(700, 72), '#c00f67', 'left', la);
    }
    scrim(ctx, false);
    caption(ctx, { head: 'Clipped pixels get flagged.', support: 'HiLo check, before any interpolation', dark: false, a: ss(0, 0.2, q), tag: 'DEMO 16-BIT BLOT' });
  }

  // ---------------------------------------------------------------- 2. single cells
  const U = meta.u2os;
  const [u16, uLab, noisy, clean, samMask] = await Promise.all([
    bytes('u2os.u16', Uint16Array),
    bytes('u2os_labels.u16', Uint16Array),
    bytes('noisy.f32', Float32Array),
    bytes('denoised.f32', Float32Array),
    bytes('sam_mask.u8'),
  ]);
  const fluo = (v, d, o) => {
    d[o] = 10 + v ** 0.85 * 92;
    d[o + 1] = 18 + v ** 0.78 * 205;
    d[o + 2] = 34 + v ** 0.7 * 216;
  };
  const fieldCanvas = paint(U.w, U.h, (i, d, o) => fluo(clamp01((u16[i] - U.lo) / (U.hi - U.lo)), d, o));
  const noisyCanvas = paint(U.w, U.h, (i, d, o) => fluo(clamp01(noisy[i] / 0.92), d, o));
  const cleanScale = (() => {
    const s = Float32Array.from(clean).sort();
    return [s[(s.length * 0.02) | 0], s[(s.length * 0.996) | 0]];
  })();
  const cleanCanvas = paint(U.w, U.h, (i, d, o) => fluo(clamp01((clean[i] - cleanScale[0]) / (cleanScale[1] - cleanScale[0])), d, o));

  /** Smooth outline of one mask, in its own pixel coordinates. */
  function outline(inside, x0, y0, w, h) {
    const at = (x, y) => (x >= 0 && y >= 0 && x < w && y < h && inside(x0 + x, y0 + y) ? 1 : 0);
    const next = new Map();
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (!at(x, y)) continue;
        if (!at(x, y - 1)) next.set(`${x},${y}`, [x + 1, y]);
        if (!at(x + 1, y)) next.set(`${x + 1},${y}`, [x + 1, y + 1]);
        if (!at(x, y + 1)) next.set(`${x + 1},${y + 1}`, [x, y + 1]);
        if (!at(x - 1, y)) next.set(`${x},${y + 1}`, [x, y]);
      }
    }
    let best = [];
    while (next.size) {
      const start = next.keys().next().value;
      const loop = [];
      let key = start;
      while (next.has(key)) {
        const p = next.get(key);
        next.delete(key);
        loop.push(p);
        key = p.join();
      }
      if (loop.length > best.length) best = loop;
    }
    const n = best.length;
    const R = 3;
    return best
      .map((_, i) => {
        let [sx, sy] = [0, 0];
        for (let k = -R; k <= R; k++) {
          const p = best[(i + k + n) % n];
          sx += p[0];
          sy += p[1];
        }
        return [x0 + sx / (2 * R + 1), y0 + sy / (2 * R + 1)];
      })
      .filter((_, i) => i % 2 === 0);
  }
  const FIELD_Y = 64;
  const FS = W / U.w;
  const cells = U.cells.map((c) => {
    const [x0, y0, x1, y1] = c.box;
    const pts = outline((x, y) => uLab[y * U.w + x] === c.id, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    const path = new Path2D();
    pts.forEach(([x, y], i) => path[i ? 'lineTo' : 'moveTo'](x - c.x, y - c.y));
    path.closePath();
    return { ...c, path };
  });
  const samPath = (() => {
    const pts = outline((x, y) => samMask[y * U.w + x], 0, 0, U.w, U.h);
    const path = new Path2D();
    pts.forEach(([x, y], i) => path[i ? 'lineTo' : 'moveTo'](x, y));
    path.closePath();
    return path;
  })();
  const TEAL = [56, 224, 210];
  const GOLD = [251, 176, 36];
  const PLOT = { x: 1010, y: 96, w: 800, h: 590 };
  const INSET = { x: 84, y: 152, w: 850 };
  const plotXY = (a, b) => [PLOT.x + 40 + a * (PLOT.w - 90), PLOT.y + PLOT.h - 36 - b * (PLOT.h - 90)];

  function drawNucleus(ctx, c, x, y, s, color, edge, fill) {
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(s, s);
    if (fill > 0) {
      ctx.fillStyle = rgb(color, fill);
      ctx.fill(c.path);
    }
    ctx.strokeStyle = rgb(color, edge);
    ctx.lineWidth = Math.max(3.2, 4.4 * Math.min(1, s / FS + 0.25)) / s;
    ctx.stroke(c.path);
    ctx.restore();
  }

  function drawCells(ctx, t) {
    const poster = t < 0;
    const full = (canvas) => ctx.drawImage(canvas, 0, FIELD_Y, U.w, H / FS, 0, 0, W, H);
    if (poster) {
      full(fieldCanvas);
      for (const c of cells) {
        drawNucleus(ctx, c, c.x * FS, (c.y - FIELD_Y) * FS, FS, c.gated ? GOLD : TEAL, 1, c.gated ? 0.42 : 0.12);
      }
      return;
    }
    const T = { wipe: [0.12, 0.84], click: 0.98, spread: 1.3, fly: [1.82, 2.52], lasso: [2.58, 3.06], gate: [3.06, 3.2] };
    const fly = ss(...T.fly, t);
    const wipe = ss(...T.wipe, t);
    const [clickX, clickY] = U.sam.click;
    ctx.fillStyle = C.night;
    ctx.fillRect(0, 0, W, H);

    // The field shrinks into the left panel while every nucleus flies to its place in the plot.
    const dock = ss(T.fly[0], T.fly[0] + 0.42, t);
    const s = mix(FS, INSET.w / U.w, dock);
    const fx = mix(0, INSET.x, dock);
    const fy = mix(0, INSET.y, dock);
    const fh = mix(H, (INSET.w * 9) / 16, dock);
    const toField = (x, y) => [fx + x * s, fy + (y - FIELD_Y) * s];
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(fx, fy, U.w * s, fh, 18 * dock);
    ctx.clip();
    const field = (canvas) => ctx.drawImage(canvas, 0, FIELD_Y, U.w, fh / s, fx, fy, U.w * s, fh);
    if (wipe < 1) {
      field(noisyCanvas);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, W * wipe, H);
      ctx.clip();
      field(cleanCanvas);
      ctx.restore();
      if (wipe > 0) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(W * wipe - 3, 0, 6, H);
      }
    } else field(cleanCanvas);
    const gate = ss(...T.gate, t);
    if (gate > 0) {
      ctx.fillStyle = `rgba(8,13,24,${0.45 * gate})`;
      ctx.fillRect(fx, fy, U.w * s, fh);
    }
    for (const c of cells) {
      const r = Math.hypot(c.x - clickX, c.y - clickY) / 430;
      const on = ss(T.spread + r * 0.42, T.spread + 0.1 + r * 0.42, t);
      if (on <= 0) continue;
      const [x, y] = toField(c.x, c.y);
      const lit = c.gated ? gate : 0;
      const col = TEAL.map((v, i) => mix(v, GOLD[i], lit));
      drawNucleus(ctx, c, x, y, s, col, on * mix(1, 0.34, gate * (c.gated ? 0 : 1)), 0.1 * on + 0.5 * lit);
    }
    ctx.restore();

    // SAM 2.1 mask from a single click
    const lock = ss(T.click + 0.06, T.click + 0.16, t) * (1 - ss(1.6, 1.8, t));
    if (lock > 0) {
      ctx.save();
      const [ox, oy] = toField(0, 0);
      ctx.translate(ox, oy);
      ctx.scale(s, s);
      ctx.fillStyle = rgb([245, 158, 11], 0.5 * lock);
      ctx.fill(samPath);
      ctx.strokeStyle = rgb([255, 214, 120], lock);
      ctx.lineWidth = 9 / s;
      ctx.stroke(samPath);
      ctx.restore();
    }
    const mark = ss(0.84, 0.94, t) * (1 - ss(1.6, 1.8, t));
    if (mark > 0) {
      ctx.save();
      ctx.globalAlpha = mark;
      focal(ctx, ...toField(clickX, clickY), 15, (t - T.click) / 0.45);
      ctx.restore();
    }

    if (fly > 0) {
      ctx.save();
      ctx.globalAlpha = ss(0.68, 1, fly);
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 5;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(PLOT.x, PLOT.y);
      ctx.lineTo(PLOT.x, PLOT.y + PLOT.h);
      ctx.lineTo(PLOT.x + PLOT.w, PLOT.y + PLOT.h);
      ctx.stroke();
      ctx.restore();
      const axis = ss(0.68, 1, fly);
      label(ctx, 'Intensity', PLOT.x + 24, PLOT.y + 30, font(600, 46), C.mist, 'left', axis);
      label(ctx, 'Area', PLOT.x + PLOT.w, PLOT.y + PLOT.h + 54, font(600, 46), C.mist, 'right', axis);
      const shrink = mix(FS, 1.0, fly);
      for (const c of cells) {
        const [x0, y0] = toField(c.x, c.y);
        const [x1, y1] = plotXY(c.u, c.v);
        const k = ss(0.15 * c.u, 0.82 + 0.18 * c.u, fly);
        const lift = Math.sin(Math.PI * k) * -60;
        const lit = c.gated ? gate : 0;
        const col = TEAL.map((v, i) => mix(v, GOLD[i], lit));
        drawNucleus(ctx, c, mix(x0, x1, k), mix(y0, y1, k) + lift, shrink, col, mix(1, 0.4, gate * (c.gated ? 0 : 1)), mix(0.3, 0.62, lit));
      }
      const draw = ss(...T.lasso, t);
      if (draw > 0) {
        const pts = [...U.lasso, U.lasso[0]].map(([a, b]) => plotXY(a, b));
        const path = pointsAlong(pts, draw);
        ctx.save();
        ctx.strokeStyle = C.amber;
        ctx.lineWidth = 7;
        ctx.lineJoin = ctx.lineCap = 'round';
        trace(ctx, path);
        if (gate > 0) {
          ctx.fillStyle = rgb([245, 158, 11], 0.13 * gate);
          ctx.fill();
        }
        ctx.stroke();
        ctx.restore();
        label(ctx, `${U.gated} of ${U.count} gated`, PLOT.x + PLOT.w, PLOT.y + 30, font(700, 56), C.gold, 'right', gate);
      }
    }
    scrim(ctx, true);
    const swap = ss(0.9, 1.04, t);
    caption(ctx, { head: 'Every cell is a data point.', dark: true, a: ss(0, 0.2, t) });
    label(ctx, `16 optional model packs`, 88, 1008, font(600, 54), C.gold, 'left', ss(0, 0.2, t) * (1 - swap));
    label(ctx, 'SAM 2.1 click. Linked plot gate.', 88, 1008, font(600, 54), C.gold, 'left', swap);
    label(ctx, 'SIMULATED LOW LIGHT', W - 84, 1008, font(600, 46), '#cbd5e1', 'right', 1 - ss(0.84, 0.94, t));
  }

  function pointsAlong(pts, f) {
    const len = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]));
    let left = len.reduce((a, b) => a + b, 0) * f;
    const out = [pts[0]];
    for (let i = 0; i < len.length; i++) {
      if (left >= len[i]) out.push(pts[i + 1]);
      else {
        const k = left / len[i];
        out.push([mix(pts[i][0], pts[i + 1][0], k), mix(pts[i][1], pts[i + 1][1], k)]);
        break;
      }
      left -= len[i];
    }
    return out;
  }
  function trace(ctx, pts) {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  }

  // ---------------------------------------------------------------- 3. colonies
  const colony = await bytes('colony.u8');
  const K = meta.colony;
  const colonyCanvas = paint(K.w, K.h, (i, d, o) => {
    d[o] = d[o + 1] = d[o + 2] = colony[i];
  });
  const sweep = [...K.items].sort((a, b) => a.x + 0.35 * a.y - (b.x + 0.35 * b.y));
  function drawColonies(ctx, t) {
    const n = Math.round(K.count * (t < 0 ? 1 : ss(0.02, 0.86, t)));
    ctx.fillStyle = C.porcelain;
    ctx.fillRect(0, 0, W, H);
    const s = H / K.w;
    ctx.drawImage(colonyCanvas, 0, 0, K.w, K.w, 0, 0, H, H);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, H, H);
    ctx.clip();
    ctx.strokeStyle = '#e2470f';
    ctx.lineWidth = 5;
    for (const c of sweep.slice(0, n)) {
      ctx.beginPath();
      ctx.arc((c.x + 0.5) * s, (c.y + 0.5) * s, Math.max(10, Math.sqrt(c.area / Math.PI) * s + 6), 0, 7);
      ctx.stroke();
    }
    ctx.restore();
    const mid = (H + W) / 2;
    label(ctx, String(n), mid, 560, font(700, 330), C.ink, 'center');
    label(ctx, 'colonies', mid, 690, font(700, 118), C.ink, 'center');
    if (t >= 0) {
      const a = ss(0, 0.2, t);
      label(ctx, `Size cutoff: ${K.minAreaPx} px`, mid, 812, font(600, 60), C.rust, 'center', a);
      label(ctx, 'Smaller specks are not counted', mid, 884, font(600, 46), C.slate, 'center', a);
    }
  }

  // ---------------------------------------------------------------- 4. 3D confocal nuclei
  const V = meta.volume;
  const vol = {
    uOcc: texture3d(await bytes('volume_occ.u8'), V, gl.LINEAR),
    uRaw: texture3d(await bytes('volume_raw.u8'), V, gl.LINEAR),
    uNear: texture3d(await bytes('volume_near.u8'), V, gl.NEAREST),
  };
  const volumeProgram = program(`#version 300 es
    precision highp float; precision highp sampler3D;
    uniform sampler3D uOcc, uRaw, uNear; uniform vec2 uSize, uAngle; uniform vec3 uDims, uLook; uniform float uSpan, uSweep;
    out vec4 o;
    const float ISO = .46, ZS = 1.115;
    float tri(vec3 p){ return texture(uOcc, p / uDims).r; }
    // Tricubic B-spline from eight trilinear taps keeps the surface smooth between voxels.
    float cubic(vec3 p){
      vec3 q = p - .5, i = floor(q), f = q - i, f2 = f * f, f3 = f2 * f;
      vec3 w0 = (1. - f) * (1. - f) * (1. - f) / 6., w1 = (4. - 6. * f2 + 3. * f3) / 6., w3 = f3 / 6., w2 = 1. - w0 - w1 - w3;
      vec3 g0 = w0 + w1, g1 = w2 + w3, a = i + .5 - 1. + w1 / g0, b = i + .5 + 1. + w3 / g1;
      #define T(x, y, z) texture(uOcc, vec3(x, y, z) / uDims).r
      float z0 = g0.y * (g0.x * T(a.x, a.y, a.z) + g1.x * T(b.x, a.y, a.z)) + g1.y * (g0.x * T(a.x, b.y, a.z) + g1.x * T(b.x, b.y, a.z));
      float z1 = g0.y * (g0.x * T(a.x, a.y, b.z) + g1.x * T(b.x, a.y, b.z)) + g1.y * (g0.x * T(a.x, b.y, b.z) + g1.x * T(b.x, b.y, b.z));
      return g0.z * z0 + g1.z * z1;
    }
    vec3 hue(float id){
      vec3 p[10] = vec3[10](vec3(.98,.64,.10), vec3(.10,.74,.80), vec3(.22,.46,.97), vec3(.95,.31,.43), vec3(.30,.80,.53),
        vec3(.62,.46,.96), vec3(.99,.82,.32), vec3(.22,.64,.99), vec3(.96,.52,.72), vec3(.46,.87,.81));
      return p[int(mod(id * 7. + 3., 10.))];
    }
    void main(){
      vec2 uv = (gl_FragCoord.xy / uSize - .5) * vec2(1., -uSize.y / uSize.x) * uSpan;
      float cy = cos(uAngle.x), sy = sin(uAngle.x), cp = cos(uAngle.y), sp = sin(uAngle.y);
      mat3 R = mat3(cy, 0., -sy, 0., 1., 0., sy, 0., cy) * mat3(1., 0., 0., 0., cp, sp, 0., -sp, cp);
      vec3 S = vec3(1., 1., 1. / ZS);
      vec3 ro = (R * vec3(uv, -190.)) * S + uLook, rd = (R * vec3(0., 0., 1.)) * S;
      vec3 t0 = (vec3(1.) - ro) / rd, t1 = (uDims - 1. - ro) / rd, lo = min(t0, t1), hi = max(t0, t1);
      float a = max(max(lo.x, lo.y), max(lo.z, 0.)), b = min(hi.x, min(hi.y, hi.z));
      vec2 c = gl_FragCoord.xy / uSize;
      vec3 col = mix(vec3(.030, .048, .090), vec3(.055, .085, .150), smoothstep(0., 1., c.y) * (1. - .6 * abs(c.x - .5)));
      float d = a; bool hit = false;
      for (int k = 0; k < 260 && d < b; k++) {
        float v = tri(ro + rd * d);
        if (v > ISO) { hit = true; break; }
        d += v > .04 ? .8 : 1.7;
      }
      if (hit) {
        float l = max(a, d - 1.7), h = d;
        for (int k = 0; k < 6; k++) { float m = .5 * (l + h); if (cubic(ro + rd * m) > ISO) h = m; else l = m; }
        d = .5 * (l + h); vec3 p = ro + rd * d; const float e = 1.1;
        vec3 g = vec3(cubic(p + vec3(e,0,0)) - cubic(p - vec3(e,0,0)), cubic(p + vec3(0,e,0)) - cubic(p - vec3(0,e,0)), (cubic(p + vec3(0,0,e)) - cubic(p - vec3(0,0,e))) / ZS);
        vec3 N = -normalize(transpose(R) * g + 1e-6);
        float diff = clamp(dot(N, normalize(vec3(-.50, -.62, -.66))), 0., 1.), fill = clamp(dot(N, normalize(vec3(.75, .25, -.45))), 0., 1.);
        float spec = pow(clamp(dot(N, normalize(vec3(-.30, -.38, -.90))), 0., 1.), 34.), rim = pow(1. - clamp(-N.z, 0., 1.), 3.);
        vec3 inwardP = p - normalize(g + 1e-6) * -2.0;
        float tex = texture(uRaw, inwardP / uDims).r;
        float ao = 1. - .55 * clamp(tri(p - normalize(g + 1e-6) * 5.) * 1.4, 0., 1.);
        float id = floor(texture(uNear, p / uDims).r * 255. + .5);
        vec3 base = mix(vec3(.60, .68, .79), hue(id), smoothstep(-.012, .012, uSweep - p.x / uDims.x));
        vec3 lit = base * (.20 + .92 * diff + .20 * fill) * (.84 + .42 * tex) * ao;
        lit += spec * .42 + rim * base * .34;
        col = mix(lit, col, clamp((d - 150.) / 260., 0., .42));
      }
      o = vec4(pow(clamp(col, 0., 1.), vec3(.88)), 1.);
    }`);
  function drawVolume(ctx, t) {
    const T = t < 0 ? 1.55 : t;
    const [w, h] = shownSize(ctx);
    const rad = Math.PI / 180;
    shade(ctx, volumeProgram, vol, {
      uDims: [V.nx, V.ny, V.nz],
      uLook: [100, 70, 38],
      uAngle: [(-30 + 25 * T) * rad, (-36 + 5 * T) * rad],
      uSpan: 196 - 7 * T,
      uSweep: t < 0 ? 2 : -0.05 + 1.2 * ss(0.1, 1.05, T),
    }, w, h);
    if (t < 0) return;
    scrim(ctx, true, 1);
    caption(ctx, { head: 'Crowded in 3D. Still separate.', support: 'Real hiPSC confocal stack', dark: true, a: ss(0, 0.2, t) });
  }

  // ---------------------------------------------------------------- 5. whole-slide pathology
  const D = meta.hdab;
  const slideTex = {
    uRgb: texture2d(await bytes('hdab_rgb.u8'), D.w, D.h, 3),
    uHeat: texture2d(await bytes('hdab_heat.f32', Float32Array), ...D.heatGrid, 1),
    uHod: texture2d(await bytes('hdab_h_od.f32', Float32Array), D.w, D.h, 1),
    uDod: texture2d(await bytes('hdab_dab_od.f32', Float32Array), D.w, D.h, 1),
    uSdf: texture2d(await bytes('hdab_sdf.f32', Float32Array), D.w, D.h, 1),
  };
  const sdf = await bytes('hdab_sdf.f32', Float32Array);
  const VIEW = { x: 0, y: 212, w: 512, h: 288 };
  const EDGES = D.marginEdgesPx.filter((e) => e !== 0);
  const EDGE_COLORS = [[56, 189, 248], [103, 232, 249], [251, 191, 36], [249, 115, 22], [225, 60, 100]];
  const slideProgram = program(`#version 300 es
    precision highp float;
    uniform sampler2D uRgb, uHeat, uHod, uDod, uSdf; uniform vec2 uSize, uSrc, uClick, uOdMax; uniform vec4 uView;
    uniform float uFront, uLit, uWipe, uBands; uniform float uEdge[5]; uniform vec3 uTint[5];
    out vec4 o;
    vec4 catmull(sampler2D s, vec2 p, vec2 n){
      vec2 i = floor(p - .5) + .5, f = p - i;
      vec2 w0 = f * (-.5 + f * (1. - .5 * f)), w1 = 1. + f * f * (-2.5 + 1.5 * f), w2 = f * (.5 + f * (2. - 1.5 * f)), w3 = f * f * (-.5 + .5 * f);
      vec2 w12 = w1 + w2, a = (i - 1.) / n, b = (i + w2 / w12) / n, c = (i + 2.) / n;
      vec4 r = texture(s, vec2(b.x, b.y)) * w12.x * w12.y + texture(s, vec2(b.x, a.y)) * w12.x * w0.y + texture(s, vec2(b.x, c.y)) * w12.x * w3.y
        + texture(s, vec2(a.x, b.y)) * w0.x * w12.y + texture(s, vec2(c.x, b.y)) * w3.x * w12.y;
      return r / (w12.x * w12.y + w12.x * w0.y + w12.x * w3.y + w0.x * w12.y + w3.x * w12.y);
    }
    void main(){
      vec2 uv = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y) / uSize, p = uView.xy + uv * uView.zw;
      vec3 c = clamp(catmull(uRgb, p, uSrc).rgb, 0., 1.);
      if (uLit > 0.) {
        float m = clamp((catmull(uHeat, p / 16., uSrc / 16.).r - .36) / .28, 0., 1.);
        m = smoothstep(.12, .78, m);
        vec3 on = clamp(c * vec3(1.10, .99, .74) + vec3(.12, .055, 0.), 0., 1.), off = vec3(.135, .175, .265) + c * .17;
        float front = 1. / (1. + exp((distance(p, uClick) - uFront) / 7.));
        float ring = exp(-pow((distance(p, uClick) - uFront) / 5., 2.)) * step(1., uFront);
        c = mix(c, mix(off, on, m), front * uLit) + ring * vec3(.55, .38, .10) * uLit;
      }
      float sd = texture(uSdf, p / uSrc).r, px = uView.z / uSize.x;
      for (int k = 0; k < 5; k++) {
        float w = 1. - smoothstep(1.9 * 1920. / uSize.x * px * (uSize.x / 1920.), 3.1 * px * (1920. / uSize.x) * (uSize.x / 1920.), abs(sd - uEdge[k]));
        c = mix(c, uTint[k], w * clamp(uBands * 5. - float(k), 0., 1.));
      }
      if (uv.x < uWipe) {
        float h = clamp(catmull(uHod, p, uSrc).r / uOdMax.x, 0., 1.), d = clamp(catmull(uDod, p, uSrc).r / uOdMax.y, 0., 1.);
        c = vec3(.045, .060, .105) + d * vec3(.96, .60, .12) + h * vec3(.10, .17, .62) * (1. - .55 * d);
      }
      o = vec4(clamp(c, 0., 1.), 1.);
    }`);
  const slideScale = W / VIEW.w;
  const toSlide = ([x, y]) => [(x - VIEW.x) * slideScale, (y - VIEW.y) * slideScale];
  const wandPath = [...D.wandPolygon, D.wandPolygon[0]].map(toSlide);
  const glandCenter = (() => {
    const n = D.wandPolygon.length;
    return D.wandPolygon.reduce(([a, b], [x, y]) => [a + x / n, b + y / n], [0, 0]);
  })();
  /** Where a margin edge crosses a ray from the gland center, for its label. */
  function edgePoint(edge, degrees) {
    const [dx, dy] = [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)];
    for (let r = 0; r < 320; r += 0.5) {
      const x = Math.round(glandCenter[0] + dx * r);
      const y = Math.round(glandCenter[1] + dy * r);
      if (x < 0 || y < 0 || x >= D.w || y >= D.h) return null;
      if (sdf[y * D.w + x] >= edge) return toSlide([glandCenter[0] + dx * r, glandCenter[1] + dy * r]);
    }
    return null;
  }
  const EDGE_ANGLES = [-90, -90, 200, 188, 180];
  const edgeLabels = EDGES.map((e, i) => ({ e, at: edgePoint(e, EDGE_ANGLES[i]), color: EDGE_COLORS[i] }));
  const SB = { outline: u(20), stains: u(37), studio: u(51) };
  /** Draw only the part of the frame between two x positions. */
  function strip(ctx, x0, x1, draw) {
    if (x1 <= x0) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, 0, x1 - x0, H);
    ctx.clip();
    draw();
    ctx.restore();
  }

  function tissue(ctx, uniforms) {
    const [w, h] = shownSize(ctx);
    gl.useProgram(slideProgram);
    gl.uniform1fv(gl.getUniformLocation(slideProgram, 'uEdge'), EDGES);
    gl.uniform3fv(gl.getUniformLocation(slideProgram, 'uTint'), EDGE_COLORS.flat().map((v) => v / 255));
    shade(ctx, slideProgram, slideTex, {
      uSrc: [D.w, D.h], uView: [VIEW.x, VIEW.y, VIEW.w, VIEW.h], uClick: D.simClick, uOdMax: [D.hMax, D.dabMax],
      uFront: 0, uLit: 0, uWipe: 0, uBands: 0, ...uniforms,
    }, w, h);
  }
  function wandLine(ctx, f) {
    if (f <= 0) return;
    ctx.save();
    ctx.lineJoin = ctx.lineCap = 'round';
    trace(ctx, pointsAlong(wandPath, f));
    ctx.strokeStyle = '#0891b2';
    ctx.lineWidth = 15;
    ctx.stroke();
    ctx.strokeStyle = C.cyan;
    ctx.lineWidth = 8;
    ctx.stroke();
    ctx.restore();
  }
  const RUO = 'Research use only';
  function ruo(ctx, dark) {
    label(ctx, RUO, W - 84, 1008, font(600, 46), dark ? '#e2e8f0' : '#334155', 'right');
  }

  function drawSlide(ctx, t) {
    if (t < 0) {
      tissue(ctx, { uBands: 1 });
      wandLine(ctx, 1);
      focal(ctx, ...toSlide(D.simClick), 30);
      return;
    }
    if (t < SB.outline) {
      // The similarity map opens out from the click, then closes back onto the clicked gland.
      const [x, y] = toSlide(D.simClick);
      const close = ss(SB.outline - 0.28, SB.outline - 0.03, t);
      const front = Math.min(easeOut((t - 0.3) / 0.95) * 560, close > 0 ? 345 : 1e3) * (1 - close);
      tissue(ctx, { uFront: front, uLit: ss(0, 14, front) });
      focal(ctx, x, y, 26 * (t > 0.24 && t < 0.34 ? 0.84 : 1), (t - 0.28) / 0.5);
      const a = ss(0, 0.18, t);
      for (const lit of [false, true]) {
        ctx.save();
        ctx.beginPath();
        if (!lit) ctx.rect(0, 0, W, H);
        ctx.arc(x, y, front * slideScale, 0, 2 * Math.PI);
        ctx.clip('evenodd');
        scrim(ctx, lit);
        caption(ctx, { head: 'Click one gland. Find the rest.', dark: lit, a });
        ruo(ctx, lit);
        ctx.restore();
      }
      return;
    }
    if (t < SB.studio) {
      // One divider slides across to the unmixed stains, holds, then slides back.
      const q = t - SB.outline;
      const wipe = ss(SB.stains, SB.stains + 0.44, t) * (1 - ss(SB.studio - 0.28, SB.studio - 0.02, t));
      const back = t > SB.studio - 0.28;
      const bands = back ? 0 : clamp01((q - 0.5) / 0.5);
      tissue(ctx, { uBands: bands, uWipe: wipe });
      const edge = W * wipe;
      strip(ctx, edge, W, () => {
        if (!back) {
          wandLine(ctx, easeOut((q - 0.05) / 0.5));
          edgeLabels.forEach(({ e, at, color }, i) => {
            const a = ss(0.62 + i * 0.09, 0.74 + i * 0.09, q);
            if (!at || a <= 0) return;
            const half = Math.abs(e) >= 100 ? 108 : 94;
            ctx.save();
            ctx.globalAlpha *= a;
            ctx.beginPath();
            ctx.roundRect(at[0] - half, at[1] - 33, half * 2, 66, 33);
            ctx.fillStyle = '#ffffff';
            ctx.fill();
            ctx.lineWidth = 5;
            ctx.strokeStyle = rgb(color);
            ctx.stroke();
            label(ctx, `${e > 0 ? '+' : '\u2212'}${Math.abs(e)} px`, at[0], at[1] + 3, font(700, 46), C.ink, 'center', 1, 'middle');
            ctx.restore();
          });
        }
        scrim(ctx, false);
        if (back) caption(ctx, { ...STUDIO_COPY, dark: false });
        else caption(ctx, { head: 'Outline it. Measure outward.', support: '5 margin bands, in px until you calibrate', dark: false, a: ss(0, 0.16, q) });
        ruo(ctx, false);
      });
      strip(ctx, 0, edge, () => {
        scrim(ctx, true);
        caption(ctx, { head: 'Separate the stains.', support: 'Brown from blue, by optical density', dark: true });
        ruo(ctx, true);
      });
      if (wipe > 0 && wipe < 1) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(edge - 4, 0, 8, H);
      }
      return;
    }
    // Pull back from the tissue into a live capture of the v0.3.0 Studio showing the same slide.
    const q = t - SB.studio;
    const k = ss(0, 0.62, q);
    const r = studioMeta.tissue;
    const px = r.w / D.w;
    const near = { x: r.x + VIEW.x * px, y: r.y + VIEW.y * px, w: VIEW.w * px };
    const w = near.w * (studioMeta.width / near.w) ** k;
    const f = (w - near.w) / (studioMeta.width - near.w);
    const cam = { x: near.x * (1 - f), y: near.y * (1 - f), w, h: (w * 9) / 16 };
    const m = 1 - 0.27 * k;
    const box = { w: W * m, h: H * m };
    box.x = (W - box.w) / 2;
    box.y = 18 * k;
    ctx.fillStyle = C.porcelain;
    ctx.fillRect(0, 0, W, H);
    const dpr = studio.naturalWidth / studioMeta.width;
    const shrink = (cam.w * dpr) / (box.w * ctx.getTransform().a);
    const src = shrink > 1.6 ? studioHalf : studio;
    const sk = src.width / studioMeta.width;
    ctx.drawImage(src, cam.x * sk, cam.y * sk, cam.w * sk, cam.h * sk, box.x, box.y, box.w, box.h);
    const handoff = 1 - ss(0, 0.2, q);
    if (handoff > 0) {
      // Same pixels, sharper resampling, so the hand-off to the capture has no focus jump.
      const z = box.w / cam.w;
      ctx.globalAlpha = handoff;
      ctx.drawImage(tissueNear, box.x + (near.x - cam.x) * z, box.y + (near.y - cam.y) * z, near.w * z, (near.w * 9 * z) / 16);
      ctx.globalAlpha = 1;
    }
    if (k > 0.02) {
      ctx.strokeStyle = `rgba(100,116,139,${0.8 * k})`;
      ctx.lineWidth = 3;
      ctx.strokeRect(box.x - 1, box.y - 1, box.w + 2, box.h + 2);
    }
    const ring = ss(0.66, 0.8, q);
    if (ring > 0) {
      const n = studioMeta.modes;
      const z = box.w / studioMeta.width;
      ctx.save();
      ctx.globalAlpha = ring;
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.roundRect(box.x + n.x * z - 6, box.y + n.y * z - 6, n.w * z + 12, n.h * z + 12, 14);
      ctx.stroke();
      ctx.restore();
    }
    scrim(ctx, false, 1 - ss(0.86, 1, k));
    caption(ctx, { ...STUDIO_COPY, dark: false });
    ruo(ctx, false);
  }
  const STUDIO_COPY = { head: 'One app. Eight modes.', support: 'Desktop, browser and command line' };
  const studioHalf = makeCanvas(studio.naturalWidth / 2, studio.naturalHeight / 2);
  context(studioHalf).drawImage(studio, 0, 0, studioHalf.width, studioHalf.height);
  const tissueNear = makeCanvas(W, H);
  tissue(context(tissueNear), {});

  // ---------------------------------------------------------------- 6. spatial omics
  const S = meta.visium;
  const GENES = [
    { name: 'Hpca', where: 'hippocampus', color: [253, 191, 36], lo: 0.72, at: [0.1, 0.5] },
    { name: 'Prkcd', where: 'thalamus', color: [246, 104, 178], lo: 0.72, at: [0.72, 1.12] },
    { name: 'Mbp', where: 'white matter', color: [45, 220, 198], lo: 0.6, at: [1.34, 1.74] },
  ];
  for (const g of GENES) {
    const logged = S.umi[g.name].map(Math.log1p);
    const sorted = [...logged].sort((a, b) => a - b);
    const q = (p) => sorted[Math.round((sorted.length - 1) * p)];
    const [lo, hi] = [q(g.lo), q(0.99)];
    g.level = logged.map((v) => clamp01((v - lo) / (hi - lo)));
  }
  /** H&E with the slide glass dropped to black, so only tissue stays lit. */
  const tissueCanvas = (() => {
    const [w, h] = S.image_wh;
    const cv = makeCanvas(w, h);
    const ctx = context(cv);
    ctx.drawImage(he, 0, 0);
    const img = ctx.getImageData(0, 0, w, h);
    const small = makeCanvas(w >> 3, h >> 3);
    const sc = context(small);
    sc.drawImage(he, 0, 0, small.width, small.height);
    const px = sc.getImageData(0, 0, small.width, small.height).data;
    const near = new Float32Array(small.width * small.height);
    for (const [x, y] of S.xy) {
      const [cx, cy] = [x / 8, y / 8];
      for (let j = Math.floor(cy - 4); j <= cy + 4; j++) for (let i = Math.floor(cx - 4); i <= cx + 4; i++) {
        if (i >= 0 && j >= 0 && i < small.width && j < small.height) near[j * small.width + i] = 1;
      }
    }
    const mask = sc.createImageData(small.width, small.height);
    for (let i = 0; i < near.length; i++) {
      const [r, g, b] = [px[i * 4], px[i * 4 + 1], px[i * 4 + 2]];
      const pink = (r + b) / 2 - g;
      mask.data[i * 4 + 3] = 255 * Math.max(near[i], 0) * ss(2, 14, pink + 6 * near[i]);
    }
    sc.putImageData(mask, 0, 0);
    for (let i = 0; i < img.data.length; i += 4) {
      img.data[i] = Math.min(255, img.data[i] * 1.14);
      img.data[i + 1] = img.data[i + 1] * 0.98;
      img.data[i + 2] = Math.min(255, img.data[i + 2] * 1.14);
    }
    ctx.putImageData(img, 0, 0);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(small, 0, 0, w, h);
    return cv;
  })();

  function drawBrain(ctx, t) {
    const poster = t < 0;
    const T = poster ? 9 : t;
    const s = 0.98;
    const [ox, oy] = poster ? [W / 2 - 920 * s, 30 - 190 * s] : [1856 - 1470 * s, 36 - 190 * s];
    ctx.fillStyle = C.night;
    ctx.fillRect(0, 0, W, H);
    const first = ss(0.02, 0.4, T);
    ctx.globalAlpha = mix(1, 0.58, first);
    ctx.drawImage(tissueCanvas, ox, oy, S.image_wh[0] * s, S.image_wh[1] * s);
    ctx.globalAlpha = 1;
    const radius = S.spot_radius_px * s * 1.52;
    GENES.forEach((g, gi) => {
      const on = ss(...g.at, T);
      if (on <= 0) return;
      // While a newer gene lights up, earlier ones step back. All three return at the end.
      const later = GENES.slice(gi + 1).reduce((a, n) => Math.max(a, ss(...n.at, T)), 0);
      const back = mix(1, 0.42, later * (1 - ss(1.86, 2.1, T)));
      S.xy.forEach(([x, y], i) => {
        const v = g.level[i] * clamp01(on * 1.9 - ((y - 212) / 1490) * 0.9) * back;
        if (v < 0.04) return;
        const [X, Y] = [ox + x * s, oy + y * s];
        if (Y < -12 || Y > H + 12) return;
        ctx.fillStyle = rgb(g.color, 0.96 * v);
        ctx.beginPath();
        ctx.arc(X, Y, radius, 0, 7);
        ctx.fill();
      });
    });
    if (poster) return;
    scrim(ctx, true);
    GENES.forEach((g, i) => {
      const a = ss(g.at[0], g.at[0] + 0.18, T);
      label(ctx, g.name, 84, 170 + i * 196, font(700, 112), rgb(g.color), 'left', a);
      label(ctx, g.where, 88, 232 + i * 196, font(600, 50), '#cbd5e1', 'left', a);
    });
    caption(ctx, { head: 'Read genes on the tissue.', support: 'Real 10\u200cx Visium section, mouse brain', dark: true, a: ss(0, 0.2, t) });
  }

  // ---------------------------------------------------------------- 7. manuscript forensics
  const bpae = await bytes('bpae_rgb.u8');
  const hdabRgb = await bytes('hdab_rgb.u8');
  const rgbCanvas = (px, w, h) => paint(w, h, (i, d, o) => {
    for (let c = 0; c < 3; c++) d[o + c] = px[i * 3 + c];
  });
  const panelSource = {
    bpae: rgbCanvas(bpae, meta.scan.w, meta.scan.h),
    hdab: rgbCanvas(hdabRgb, D.w, D.h),
    u2os: fieldCanvas,
    blot: paint(meta.blot.w, meta.blot.h, (i, d, o) => {
      d[o] = d[o + 1] = d[o + 2] = clamp01((blotRaw[i] - 52500) / 9800) * 236 + 14;
    }),
  };
  function drawFigure(ctx, t) {
    const T = t < 0 ? 9 : t;
    ctx.fillStyle = '#fcfdfe';
    ctx.fillRect(0, 0, W, H);
    const [size, gx, gy, top] = [330, 72, 42, t < 0 ? 180 : 42];
    const left = (W - 4 * size - 3 * gx) / 2;
    const lock = ss(0.66, 0.8, T);
    const turn = ss(0.8, 1.14, T);
    const hit = new Set(meta.scan.match);
    const box = (i) => [left + (i % 4) * (size + gx), top + Math.floor(i / 4) * (size + gy)];
    meta.scan.figure.forEach((f, i) => {
      const [x, y] = box(i);
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, y, size, size);
      ctx.clip();
      ctx.translate(x + size / 2, y + size / 2);
      // The copy is stored rotated by 90 degrees. Aligning it turns it back onto the original.
      if (f.rotate) ctx.rotate(((f.rotate * Math.PI) / 180) * (1 - turn));
      const [sx, sy, sw] = f.at;
      ctx.drawImage(panelSource[f.src], sx, sy, sw, sw, -size / 2, -size / 2, size, size);
      ctx.restore();
      label(ctx, f.id, x - 14, y + 40, font(700, 48), C.ink, 'right');
      if (!hit.has(f.id) && lock > 0) {
        ctx.fillStyle = `rgba(252,253,254,${0.66 * lock})`;
        ctx.fillRect(x, y, size, size);
      }
    });
    const scan = ss(0.06, 0.66, T);
    if (scan > 0 && scan < 1) {
      const y = top - 6 + scan * (2 * size + gy + 12);
      const g = ctx.createLinearGradient(0, y - 90, 0, y);
      g.addColorStop(0, 'rgba(29,78,216,0)');
      g.addColorStop(1, 'rgba(29,78,216,.22)');
      ctx.fillStyle = g;
      ctx.fillRect(left - 40, y - 90, W - 2 * left + 80, 90);
      ctx.fillStyle = C.cobalt;
      ctx.fillRect(left - 40, y - 3, W - 2 * left + 80, 6);
    }
    if (lock > 0) {
      const ids = meta.scan.figure.map((f) => f.id);
      const [a, b] = meta.scan.match.map((id) => box(ids.indexOf(id)));
      ctx.save();
      ctx.globalAlpha = lock;
      ctx.strokeStyle = C.red;
      ctx.lineWidth = 11;
      ctx.beginPath();
      ctx.moveTo(a[0] + size, a[1] + size);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
      for (const [x, y] of [a, b]) ctx.strokeRect(x - 6, y - 6, size + 12, size + 12);
      const badge = ss(0.8, 0.94, T);
      if (badge > 0) {
        ctx.globalAlpha = badge;
        ctx.fillStyle = C.red;
        ctx.beginPath();
        ctx.roundRect(b[0] + size - 148, b[1] + 14, 134, 72, 14);
        ctx.fill();
        label(ctx, '90\u00b0', b[0] + size - 78, b[1] + 53, font(700, 54), '#ffffff', 'center', 1, 'middle');
      }
      ctx.restore();
    }
    if (t < 0) return;
    caption(ctx, { head: 'Catch the reused panel.', support: '0 false flags on 238 clean figures', dark: false, a: ss(0, 0.18, t), tag: 'DEMO DUPLICATE' });
  }

  // ---------------------------------------------------------------- 8. local agent
  const M = meta.mcp;
  const LINES = [
    [`> ${M.tool}`, C.cyan],
    ['{', C.mist],
    [`  "privacyTier": "${M.privacyTier}",`, '#34d399'],
    [`  "pixelDataEmitted": ${M.pixelDataEmitted},`, '#34d399'],
    [`  "topMatches": ${M.topMatches}`, '#fbbf24'],
    ['}', C.mist],
  ];
  /** `out` fades the caption away while the camera pulls back to the wall. */
  function drawAgent(ctx, t, out = 0) {
    const poster = t < 0;
    ctx.fillStyle = C.night;
    ctx.fillRect(0, 0, W, H);
    LINES.forEach(([text, color], i) => {
      const n = poster ? text.length : Math.round(clamp01((t - 0.04 - i * 0.13) / 0.2) * text.length);
      label(ctx, text.slice(0, n), 84, mix(166, 300, poster ? 1 : out) + i * 104, font(500, 68, MONO), color);
    });
    if (poster) return;
    const a = ss(0, 0.18, t) * (1 - out);
    caption(ctx, { head: 'Your agent can run it too.', support: `${M.tools} local MCP tools. Slurm ready.`, dark: true, a });
  }

  // ---------------------------------------------------------------- center tile and end card
  /** `e` morphs the center tile (0) into the end card (1): one icon and one wordmark throughout. */
  function drawLogo(ctx, e = 0) {
    const at = (a, b) => mix(a, b, e);
    ctx.fillStyle = C.paper;
    ctx.fillRect(0, 0, W, H);
    const size = at(340, 210);
    ctx.drawImage(icon, W / 2 - size / 2, at(66, 150), size, size);
    const f = font(700, at(272, 148));
    ctx.font = f;
    const version = ' v0.3.0';
    const named = ss(0.15, 0.75, e);
    const shift = (named * (ctx.measureText('Pixelogy' + version).width - ctx.measureText('Pixelogy').width)) / 2;
    label(ctx, 'Pixelogy', W / 2 - shift, at(634, 530), f, C.ink, 'center');
    if (e > 0) {
      const half = ctx.measureText('Pixelogy').width / 2;
      label(ctx, version, W / 2 - shift + half, at(634, 530), f, C.ink, 'left', named ** 2);
    }
    const tag = 1 - ss(0, 0.35, e);
    label(ctx, 'Blots. Cells. Slides. Figures.', W / 2, 838, font(700, 114), '#334155', 'center', tag);
    label(ctx, 'One app.', W / 2, 986, font(700, 114), '#b45c06', 'center', tag);
  }
  function drawEndCard(ctx, q) {
    drawLogo(ctx, ss(0.5, 0.86, q));
    const step = (i) => ss(0.8 + i * 0.1, 1 + i * 0.1, q);
    label(ctx, '31.9 MiB \u00b7 36 formats \u00b7 16 models \u00b7 58 MCP tools \u00b7 MIT', W / 2, 648, font(600, 56), '#334155', 'center', step(0));
    label(ctx, 'github.com/jameshyojaelee/Pixelogy', W / 2, 776, font(700, 66), '#b45c06', 'center', step(1));
    label(ctx, 'Research use only. Not for clinical diagnosis.', W / 2, 976, font(600, 46), C.slate, 'center', step(2));
  }

  const DRAW = {
    blot: drawBlot, cells: drawCells, col: drawColonies, vol: drawVolume,
    slide: drawSlide, brain: drawBrain, fig: drawFigure, ag: drawAgent, logo: (ctx) => drawLogo(ctx),
  };

  // ---------------------------------------------------------------- camera
  const WALL = { x: 1 + GAP, y: 1 + GAP, z: 1 / (3 + 4 * GAP) };
  const center = (name) => TILES[name].map((v) => v * (1 + GAP));
  function between(name, k) {
    const [cx, cy] = center(name);
    const z = Math.exp(Math.log(WALL.z) * (1 - k));
    const f = (1 / z - 1 / WALL.z) / (1 - 1 / WALL.z);
    return { x: mix(WALL.x, cx, f), y: mix(WALL.y, cy, f), z };
  }
  function camera(t) {
    if (t <= PUSH[0] || (t >= PULL[1] && t < LOOP)) return WALL;
    if (t < PUSH[1]) return between('blot', ss(...PUSH, t));
    if (t >= LOOP) return between('logo', ss(LOOP, LOOP + 0.5, t));
    if (t >= PULL[0]) return between('ag', 1 - ss(...PULL, t));
    for (let i = 0; i < BEATS.length; i++) {
      const [name, a, b] = BEATS[i];
      const here = center(name);
      if (t >= a && t < b) return { x: here[0], y: here[1], z: 1 };
      const next = BEATS[i + 1];
      if (next && t >= b && t < next[1]) {
        const e = ss(b, next[1], t);
        const there = center(next[0]);
        return { x: mix(here[0], there[0], e), y: mix(here[1], there[1], e), z: 1 - 0.14 * Math.sin(Math.PI * e) };
      }
    }
    throw Error('no camera at ' + t);
  }
  /** Tile state at film time t: -1 is the wall poster, otherwise local seconds. */
  function stateOf(name, t) {
    if (name === 'logo' || t < PUSH[0] || t >= PULL[1]) return -1;
    const beat = BEATS.find(([n]) => n === name);
    if (name === 'blot' && t < beat[1]) return -1;
    if (t >= PULL[0]) return name === 'ag' ? beat[2] - beat[1] : -1;
    if (t < PUSH[1]) return -1;
    return Math.max(0, Math.min(beat[2] - beat[1] - 1 / 240, t - beat[1]));
  }

  const main = makeCanvas(W, H);
  const mctx = context(main);
  const bitmaps = new Map();
  function tileBitmap(name, state, out, w) {
    const key = `${name}|${state}|${out}|${w}`;
    let cv = bitmaps.get(key);
    if (!cv) {
      cv = makeCanvas(w, Math.round((w * H) / W));
      const ctx = context(cv);
      ctx.scale(w / W, cv.height / H);
      DRAW[name](ctx, state, out);
      if (bitmaps.size > 40) bitmaps.delete(bitmaps.keys().next().value);
      bitmaps.set(key, cv);
    }
    return cv;
  }
  const RASTERS = [624, 800, 1080, 1440, 1920];

  function compose(ctx, cam, t) {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = C.porcelain;
    ctx.fillRect(0, 0, W, H);
    const out = t >= PULL[0] && t < PULL[1] ? ss(PULL[0], PULL[0] + 0.34, t) : 0;
    for (const name of Object.keys(TILES)) {
      const [cx, cy] = center(name);
      const [w, h] = [W * cam.z, H * cam.z];
      const x = W / 2 + (cx - cam.x) * W * cam.z - w / 2;
      const y = H / 2 + (cy - cam.y) * H * cam.z - h / 2;
      if (x >= W || y >= H || x + w <= 0 || y + h <= 0) continue;
      const state = stateOf(name, t);
      const still = cam === WALL;
      const raster = still ? Math.round(w) : RASTERS.find((r) => r >= w - 0.5) ?? 1920;
      const quant = state < 0 ? -1 : Math.round(state * 240) / 240;
      const cv = tileBitmap(name, quant, name === 'ag' ? Math.round(out * 50) / 50 : 0, raster);
      if (still) ctx.drawImage(cv, Math.round(x), Math.round(y));
      else ctx.drawImage(cv, x, y, w, h);
    }
  }

  /**
   * Draw film time `t` into the returned canvas. `shutter` is the exposure in seconds, used for
   * motion blur while the camera moves (180 degrees at either frame rate). Holds are never blurred,
   * so the closing wall is pixel for pixel the opening one.
   */
  function renderFrame(t, shutter = 1 / 120) {
    if (t >= LOOP + 0.5) {
      mctx.setTransform(1, 0, 0, 1, 0, 0);
      mctx.globalAlpha = 1;
      drawEndCard(mctx, t - LOOP);
      return main;
    }
    const still = camera(t) === WALL;
    const beat = BEATS.find(([, s, e]) => t >= s && t < e);
    if (beat) {
      mctx.setTransform(1, 0, 0, 1, 0, 0);
      mctx.globalAlpha = 1;
      mctx.fillStyle = C.porcelain;
      mctx.fillRect(0, 0, W, H);
      DRAW[beat[0]](mctx, t - beat[1], 0);
      return main;
    }
    const last = t < LOOP ? LOOP - 1e-6 : LOOP + 0.5;
    const a = camera(Math.max(0, t - shutter / 2));
    const b = camera(Math.min(last, t + shutter / 2));
    const travel = Math.max(Math.abs(a.x - b.x) * W, Math.abs(a.y - b.y) * H, Math.abs(Math.log(a.z / b.z)) * W * 0.5);
    if (still || travel < 0.4) {
      compose(mctx, camera(t), t);
      return main;
    }
    const n = Math.max(6, Math.min(80, Math.ceil(travel / 4)));
    const sum = new Uint32Array(W * H * 4);
    for (let k = 0; k < n; k++) {
      compose(mctx, camera(Math.max(0, Math.min(last, t + ((k + 0.5) / n - 0.5) * shutter))), t);
      const d = mctx.getImageData(0, 0, W, H).data;
      for (let i = 0; i < sum.length; i++) sum[i] += d[i];
    }
    const img = mctx.createImageData(W, H);
    for (let i = 0; i < sum.length; i++) img.data[i] = (sum[i] + n / 2) / n;
    mctx.setTransform(1, 0, 0, 1, 0, 0);
    mctx.putImageData(img, 0, 0);
    return main;
  }

  /** Packed RGB bytes of one frame. */
  function frameRgb(t, shutter) {
    renderFrame(t, shutter);
    const d = mctx.getImageData(0, 0, W, H).data;
    const out = new Uint8Array(W * H * 3);
    for (let i = 0, o = 0; i < d.length; i += 4) {
      out[o++] = d[i];
      out[o++] = d[i + 1];
      out[o++] = d[i + 2];
    }
    return out;
  }
  return { meta, renderFrame, frameRgb };
}
