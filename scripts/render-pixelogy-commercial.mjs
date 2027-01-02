#!/usr/bin/env node
/**
 * Render the Pixelogy flagship commercial ("The Wall").
 *
 * Headless Chromium draws every frame with scripts/commercial-film.js (Canvas2D + WebGL2) from the
 * real engine layers written by scripts/commercial-data.mjs. Frames are independent, so several
 * browsers render in parallel. ffmpeg encodes the master and scripts/assemble_commercial_webp.py
 * builds the README animation.
 *
 * Outputs
 *   --mp4 FILE      1920x1080, 60 fps, H.264 High, BT.709, faststart: 27.0 s loop + 2.5 s end card
 *   --webp FILE     1280x720, 12 fps README loop whose last frame is byte-identical to its first
 *   --poster FILE   1920x1080 PNG of frame 0
 *
 * Usage
 *   node scripts/render-pixelogy-commercial.mjs --data DIR --work DIR --chrome PATH \
 *     [--studio-dist apps/web/dist] [--shards 8] [--python python3] \
 *     [--proof 0,2.4,7 | --mp4 FILE --webp FILE --poster FILE]
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const { values: opt } = parseArgs({
  options: {
    data: { type: 'string' },
    work: { type: 'string' },
    chrome: { type: 'string', default: process.env.CHROME_BIN ?? '' },
    'studio-dist': { type: 'string' },
    shards: { type: 'string', default: '8' },
    python: { type: 'string', default: 'python3' },
    proof: { type: 'string' },
    mp4: { type: 'string' },
    webp: { type: 'string' },
    poster: { type: 'string' },
    reuse: { type: 'boolean', default: false },
  },
});
assert(opt.data && opt.work, '--data and --work are required');
const data = resolve(opt.data);
const work = resolve(opt.work);
const fontsDir = join(work, 'fonts');
for (const d of [work, fontsDir]) mkdirSync(d, { recursive: true });

const FONTS = {
  P500: 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_m07NSg.ttf',
  P600: 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_d0nNSg.ttf',
  P700: 'plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_TknNSg.ttf',
  G500: 'geistmono/v6/or3yQ6H-1_WfwkMZI_qYPLs1a-t7PU0AbeEPKJ5T.ttf',
  // The Studio interface stack names Inter and JetBrains Mono, so the capture provides them.
  I400: 'inter/v21/UcCO3FwrK3iLTeHuS_nVMrMxCp50SjIw2boKoduKmMEVuLyfMZg.ttf',
  I500: 'inter/v21/UcCO3FwrK3iLTeHuS_nVMrMxCp50SjIw2boKoduKmMEVuI6fMZg.ttf',
  I600: 'inter/v21/UcCO3FwrK3iLTeHuS_nVMrMxCp50SjIw2boKoduKmMEVuGKYMZg.ttf',
  I700: 'inter/v21/UcCO3FwrK3iLTeHuS_nVMrMxCp50SjIw2boKoduKmMEVuFuYMZg.ttf',
  J400: 'jetbrainsmono/v24/tDbY2o-flEEny0FZhsfKu5WU4zr3E_BX0PnT8RD8yKxjPQ.ttf',
  J500: 'jetbrainsmono/v24/tDbY2o-flEEny0FZhsfKu5WU4zr3E_BX0PnT8RD8-qxjPQ.ttf',
};
await Promise.all(
  Object.entries(FONTS).map(async ([name, path]) => {
    const file = join(fontsDir, name + '.ttf');
    if (existsSync(file)) return;
    const res = await fetch('https://fonts.gstatic.com/s/' + path);
    assert(res.ok, `font ${name}: HTTP ${res.status}`);
    writeFileSync(file, Buffer.from(await res.arrayBuffer()));
  }),
);

// ------------------------------------------------------------------------------ local server
const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.ttf': 'font/ttf', '.wasm': 'application/wasm',
};
const sinks = new Map();
const dist = opt['studio-dist'] ? resolve(opt['studio-dist']) : null;
function fileFor(path) {
  if (path === '/icon.svg') return join(root, 'assets/icon.svg');
  if (path === '/film.js') return join(root, 'scripts/commercial-film.js');
  for (const [prefix, dir] of [['/data/', data], ['/fonts/', fontsDir], ['/studio/', dist]]) {
    if (!dir || !path.startsWith(prefix)) continue;
    const file = resolve(dir, '.' + path.slice(prefix.length - 1));
    if (!file.startsWith(dir)) return null;
    return existsSync(file) && statSync(file).isDirectory() ? join(file, 'index.html') : file;
  }
  return null;
}
const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    const path = decodeURIComponent(url.pathname);
    if (req.method === 'POST') {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      await sinks.get(path)(Buffer.concat(chunks), url.searchParams);
      return res.end('ok');
    }
    if (path === '/') {
      res.setHeader('content-type', 'text/html');
      return res.end('<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,"><title>Pixelogy</title>');
    }
    const file = fileFor(path);
    if (!file || !existsSync(file)) return res.writeHead(404).end();
    res.setHeader('content-type', TYPES[extname(file)] ?? 'application/octet-stream');
    res.end(readFileSync(file));
  } catch (e) {
    console.error(e);
    res.writeHead(500).end(String(e));
  }
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const origin = `http://127.0.0.1:${server.address().port}`;

const launch = () =>
  chromium.launch({
    executablePath: opt.chrome || undefined,
    args: [
      '--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
      '--force-color-profile=srgb', '--font-render-hinting=none', '--disable-lcd-text',
    ],
  });

// ------------------------------------------------------------------------------ Studio capture
/** Photograph the built Studio with the bundled H-DAB sample open, and note where things are. */
async function captureStudio() {
  assert(dist, '--studio-dist is required to capture the Studio');
  const browser = await launch();
  const page = await browser.newPage({ viewport: { width: 1536, height: 864 }, deviceScaleFactor: 2.5 });
  await page.route('**/*', (r) => (/^(http:\/\/127\.0\.0\.1|blob:|data:)/.test(r.request().url()) ? r.continue() : r.abort()));
  await page.goto(origin + '/studio/');
  const face = (family, weight, file) =>
    `@font-face{font-family:'${family}';font-weight:${weight};src:url(${origin}/fonts/${file}.ttf)}`;
  await page.addStyleTag({
    content: [
      face('Inter', 400, 'I400'), face('Inter', 500, 'I500'), face('Inter', 600, 'I600'), face('Inter', 700, 'I700'),
      face('JetBrains Mono', 400, 'J400'), face('JetBrains Mono', 500, 'J500'),
    ].join(''),
  });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(2500);
  await page.getByRole('button', { name: /Colonic Glands H-DAB/ }).first().click();
  await page.getByText('UNCALIBRATED (px only)').waitFor({ timeout: 30_000 });
  await page.evaluate(() => Promise.all([...document.fonts].map((f) => f.load())));
  await page.waitForTimeout(3500);
  const shot = await page.screenshot({ path: join(data, 'studio.png') });
  const layout = await page.evaluate(async (b64) => {
    const im = new Image();
    im.src = 'data:image/png;base64,' + b64;
    await im.decode();
    const k = im.naturalWidth / innerWidth;
    const cv = new OffscreenCanvas(im.naturalWidth, im.naturalHeight);
    const g = cv.getContext('2d');
    g.drawImage(im, 0, 0);
    const names = ['Blot & Gel', 'Preclinical 3D & Integrity'];
    const nav = [...document.querySelectorAll('button')].filter((b) => names.includes(b.textContent.trim()));
    const first = nav[0].getBoundingClientRect();
    const last = nav[nav.length - 1].getBoundingClientRect();
    const modes = { x: first.x, y: first.y, w: first.width, h: last.bottom - first.y };
    // The image sits centered in the largest canvas. Walk outwards until flat background starts.
    const rect = [...document.querySelectorAll('canvas')].map((c) => c.getBoundingClientRect()).sort((a, b) => b.width * b.height - a.width * a.height)[0];
    const [cx, cy] = [(rect.x + rect.width / 2) * k, (rect.y + rect.height / 2) * k].map(Math.round);
    const px = (x, y) => g.getImageData(x, y, 1, 1).data;
    const bg = px(Math.round((rect.x + 6) * k), cy);
    const flat = (x, y) => px(x, y).slice(0, 3).every((v, i) => Math.abs(v - bg[i]) <= 1);
    const walk = (dx, dy) => {
      let run = 0;
      for (let n = 1; n < 4000; n++) {
        run = flat(cx + dx * n, cy + dy * n) ? run + 1 : 0;
        if (run === 14) return n - 14;
      }
      throw Error('no image edge found');
    };
    const [l, r, t, b] = [walk(-1, 0), walk(1, 0), walk(0, -1), walk(0, 1)];
    return {
      width: innerWidth, height: innerHeight, modes,
      tissue: { x: (cx - l) / k, y: (cy - t) / k, w: (l + r + 1) / k, h: (t + b + 1) / k },
      text: document.body.innerText,
    };
  }, shot.toString('base64'));
  assert(!/\b\d+ (mm|cm)\b/.test(layout.text), 'no physical scale may be shown for an uncalibrated image');
  delete layout.text;
  assert(Math.abs(layout.tissue.w - layout.tissue.h) < 2, `tissue must be square: ${JSON.stringify(layout.tissue)}`);
  writeFileSync(join(data, 'studio.json'), JSON.stringify(layout));
  await browser.close();
  console.log('Studio capture', JSON.stringify(layout));
}

// ------------------------------------------------------------------------------ parallel frames
async function renderAll(jobs, shards) {
  const queue = [...jobs];
  const started = Date.now();
  let done = 0;
  const total = jobs.reduce((a, j) => a + j.frames.length, 0);
  await Promise.all(
    Array.from({ length: Math.min(shards, jobs.length) }, async (_, shard) => {
      const browser = await launch();
      const page = await browser.newPage();
      page.on('pageerror', (e) => console.error('page:', e.message));
      await page.goto(origin + '/');
      await page.evaluate(async () => {
        window.film = await (await import('/film.js')).createFilm();
      });
      for (let job = queue.shift(); job; job = queue.shift()) {
        const sink = `/frame/${shard}`;
        sinks.set(sink, job.write);
        for (const f of job.frames) {
          await page.evaluate(
            async ([url, t, shutter]) => {
              const r = await fetch(url, { method: 'POST', body: window.film.frameRgb(t, shutter) });
              if (!r.ok) throw Error(await r.text());
            },
            [`${sink}?n=${f.n}`, f.t, job.shutter],
          );
          done++;
        }
        await job.close?.();
        console.log(`${done}/${total} frames, ${((Date.now() - started) / 1000).toFixed(0)} s`);
      }
      await browser.close();
    }),
  );
}

const run = (cmd, args) => execFileSync(cmd, args, { stdio: ['ignore', 'inherit', 'inherit'] });
function writePng(rgb, file) {
  const ff = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-i', '-', '-frames:v', '1', '-update', '1', file], { stdio: ['pipe', 'inherit', 'inherit'] });
  ff.stdin.end(rgb);
  return once(ff, 'exit').then(([code]) => assert.equal(code, 0));
}

try {
  if (!existsSync(join(data, 'studio.json'))) await captureStudio();
  const shards = Number(opt.shards);
  const { FPS, LOOP, FINALE } = await import('./commercial-film.js');

  if (opt.proof !== undefined) {
    const dir = join(work, 'proof');
    mkdirSync(dir, { recursive: true });
    const jobs = opt.proof.split(',').map((t) => ({
      shutter: 0.5 / 12,
      frames: [{ n: 0, t: Number(t) }],
      write: (rgb) => writePng(rgb, join(dir, `t_${Number(t).toFixed(3).padStart(6, '0')}.png`)),
    }));
    await renderAll(jobs, shards);
  }

  if (opt.mp4) {
    const dir = join(work, 'master');
    mkdirSync(dir, { recursive: true });
    const total = Math.round((LOOP + FINALE) * FPS);
    const size = 45;
    const parts = [];
    const jobs = [];
    for (let a = 0; a < total; a += size) {
      const file = join(dir, `part_${String(a).padStart(5, '0')}.mkv`);
      parts.push(file);
      if (opt.reuse && existsSync(file)) continue;
      let ff;
      jobs.push({
        shutter: 1 / 120,
        frames: Array.from({ length: Math.min(size, total - a) }, (_, i) => ({ n: a + i, t: (a + i) / FPS })),
        write: async (rgb) => {
          ff ??= spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', String(FPS), '-i', '-', '-c:v', 'libx264rgb', '-qp', '0', '-preset', 'ultrafast', '-threads', '2', file + '.tmp.mkv'], { stdio: ['pipe', 'inherit', 'inherit'] });
          if (!ff.stdin.write(rgb)) await once(ff.stdin, 'drain');
        },
        close: async () => {
          const exited = once(ff, 'exit');
          ff.stdin.end();
          assert.equal((await exited)[0], 0);
          execFileSync('mv', [file + '.tmp.mkv', file]);
        },
      });
    }
    await renderAll(jobs, shards);
    const list = join(dir, 'parts.txt');
    writeFileSync(list, parts.map((p) => `file '${p}'\n`).join(''));
    run('ffmpeg', [
      '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-r', String(FPS), '-i', list,
      '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
      '-c:v', 'libx264', '-profile:v', 'high', '-level', '4.2', '-preset', 'slow', '-b:v', '15M', '-maxrate', '24M', '-bufsize', '30M',
      '-g', '60', '-bf', '2', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
      '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', '-movflags', '+faststart', '-an', opt.mp4,
    ]);
    const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_packets', '-show_streams', '-of', 'json', opt.mp4]));
    const s = probe.streams[0];
    assert.deepEqual(
      [s.width, s.height, s.codec_name, s.profile, s.pix_fmt, s.avg_frame_rate, +s.nb_read_packets, s.color_space, s.color_primaries, s.color_transfer],
      [1920, 1080, 'h264', 'High', 'yuv420p', '60/1', total, 'bt709', 'bt709', 'bt709'],
    );
    console.log(`master: ${total} frames, ${(statSync(opt.mp4).size / 1048576).toFixed(1)} MiB, ${(s.bit_rate / 1e6).toFixed(1)} Mbps`);
  }

  if (opt.webp || opt.poster) {
    const dir = join(work, 'readme');
    if (!opt.reuse) rmSync(dir, { recursive: true, force: true });
    mkdirSync(dir, { recursive: true });
    const n = Math.round(LOOP * 12);
    const wanted = opt.webp ? Array.from({ length: n }, (_, i) => i) : [0];
    const missing = wanted.filter((i) => !existsSync(join(dir, `f_${String(i).padStart(4, '0')}.rgb`)));
    const jobs = [];
    for (let a = 0; a < missing.length; a += 12) {
      jobs.push({
        shutter: 0.5 / 12,
        frames: missing.slice(a, a + 12).map((i) => ({ n: i, t: i / 12 })),
        write: (rgb, q) => writeFileSync(join(dir, `f_${q.get('n').padStart(4, '0')}.rgb`), rgb),
      });
    }
    await renderAll(jobs, shards);
    if (opt.poster) {
      run(opt.python, ['-c', `
import sys
from PIL import Image
Image.frombytes('RGB', (1920, 1080), open(sys.argv[1], 'rb').read()).save(sys.argv[2], optimize=True)
`, join(dir, 'f_0000.rgb'), opt.poster]);
    }
    if (opt.webp) run(opt.python, [join(root, 'scripts/assemble_commercial_webp.py'), '--frames', dir, '--out', opt.webp]);
  }
} finally {
  server.close();
}
