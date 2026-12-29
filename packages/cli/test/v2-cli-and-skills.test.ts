import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  EXIT_CODES,
  V2_CLI_RUO_NOTICE,
  runCli,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-v2-cli-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

/** Write an uncompressed 16-bit grayscale little-endian baseline TIFF cleanly in pure Node. */
function writeGrayscale16Tiff(filePath: string, width: number, height: number, pixels: Uint16Array): void {
  const numEntries = 9;
  const ifdOffset = 8;
  const pixelOffset = ifdOffset + 2 + numEntries * 12 + 4;
  const byteLen = pixelOffset + pixels.length * 2;
  const buf = Buffer.alloc(byteLen);

  buf.write('II', 0, 'ascii');
  buf.writeUInt16LE(42, 2);
  buf.writeUInt32LE(ifdOffset, 4);

  let pos = ifdOffset;
  buf.writeUInt16LE(numEntries, pos);
  pos += 2;

  const writeEntry = (tag: number, type: number, count: number, value: number) => {
    buf.writeUInt16LE(tag, pos);
    buf.writeUInt16LE(type, pos + 2);
    buf.writeUInt32LE(count, pos + 4);
    if (type === 3 && count === 1) {
      buf.writeUInt16LE(value, pos + 8);
    } else {
      buf.writeUInt32LE(value, pos + 8);
    }
    pos += 12;
  };

  writeEntry(256, 4, 1, width); // ImageWidth
  writeEntry(257, 4, 1, height); // ImageLength
  writeEntry(258, 3, 1, 16); // BitsPerSample
  writeEntry(259, 3, 1, 1); // Compression = None
  writeEntry(262, 3, 1, 1); // Photometric = BlackIsZero
  writeEntry(273, 4, 1, pixelOffset); // StripOffsets
  writeEntry(277, 3, 1, 1); // SamplesPerPixel
  writeEntry(278, 4, 1, height); // RowsPerStrip
  writeEntry(279, 4, 1, pixels.length * 2); // StripByteCounts
  buf.writeUInt32LE(0, pos); // next IFD = 0

  for (let i = 0; i < pixels.length; i += 1) {
    buf.writeUInt16LE(pixels[i]!, pixelOffset + i * 2);
  }
  fs.writeFileSync(filePath, buf);
}

function makeRichPanel(w: number, h: number, seed: number): Uint16Array {
  let state = (seed >>> 0) || 1;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const spots: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 32; i += 1) {
    spots.push([4 + next() * (w - 8), 4 + next() * (h - 8), 2 + next() * 3.0, 9000 + next() * 24000]);
  }
  const out = new Uint16Array(w * h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      let v = 1800 + next() * 1400;
      for (const [cx, cy, r, a] of spots) {
        const r2 = (x - cx) ** 2 + (y - cy) ** 2;
        if (r2 < r * r * 9) v += a * Math.exp(-r2 / (2 * r * r));
      }
      out[y * w + x] = Math.min(65535, Math.round(v));
    }
  }
  return out;
}

describe('@pixelogy/cli V2 parity: scan-manuscript, v2 assays, plugin SDK CLI & updated agent templates', () => {
  it('runs scan-manuscript across folders with exit 0 (clean), exit 4 (duplicate), and --allow-flagged override', async () => {
    const dir = makeTempDir('pixelogy-scan-cli-');
    const folderA = path.join(dir, 'fig_a');
    const folderB = path.join(dir, 'fig_b');
    fs.mkdirSync(folderA, { recursive: true });
    fs.mkdirSync(folderB, { recursive: true });

    const p1 = makeRichPanel(48, 48, 123);
    const p2 = makeRichPanel(48, 48, 98765);
    const f1 = path.join(folderA, 'panel_1.tif');
    const f2 = path.join(folderB, 'panel_2.tif');
    writeGrayscale16Tiff(f1, 48, 48, p1);
    writeGrayscale16Tiff(f2, 48, 48, p2);

    // Distinct panels -> exit 0
    const clean = await runCli(['scan-manuscript', f1, f2, '--no-splice', '--json'], { cwd: dir });
    expect(clean.exitCode).toBe(EXIT_CODES.OK);
    expect((clean.envelope.data as { integrityBlocked: boolean }).integrityBlocked).toBe(false);

    // Clone panel_1 into folder_b -> exit 4 (INTEGRITY_BLOCKER)
    const fClone = path.join(folderB, 'cloned_panel.tif');
    writeGrayscale16Tiff(fClone, 48, 48, p1);

    const blocked = await runCli(['scan-manuscript', folderA, folderB, '--no-splice', '--json'], {
      cwd: dir,
    });
    expect(blocked.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);
    expect((blocked.envelope.data as { integrityBlocked: boolean }).integrityBlocked).toBe(true);

    // Override with --allow-flagged -> exit 0
    const overridden = await runCli(
      ['scan-manuscript', folderA, folderB, '--no-splice', '--allow-flagged', '--json'],
      { cwd: dir },
    );
    expect(overridden.exitCode).toBe(EXIT_CODES.OK);
    expect(
      (overridden.envelope.data as { integrityBlockedOverridden: boolean })
        .integrityBlockedOverridden,
    ).toBe(true);
  });

  it('runs v2 assays (deconv, pathology [RUO], preclinical [RUO], fish [RUO], biophysics) cleanly via CLI', async () => {
    const dir = makeTempDir('pixelogy-v2-assay-cli-');
    const home = makeTempDir('pixelogy-v2-assay-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    // 1. v2 deconv on fixture
    const deconv = await runCli(
      [
        'v2',
        'deconv',
        '--fixture',
        'confocal_4ch_3d_v1',
        '--params',
        JSON.stringify({ params: { iterations: 5 } }),
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(deconv.exitCode).toBe(EXIT_CODES.OK);
    expect((deconv.envelope.data as { report: { iterations_run: number } }).report.iterations_run).toBe(5);

    // 2. v2 pathology -> preserves permanent RUO notice
    const pathRes = await runCli(
      [
        'v2',
        'pathology',
        '--assay',
        'stereology_cavalieri_counts',
        '--params',
        JSON.stringify({
          sections: [
            { section_index: 0, point_count: 10 },
            { section_index: 1, point_count: 20 },
            { section_index: 2, point_count: 10 },
          ],
          params: { section_spacing_um: 50, area_per_point_um2: 100 },
        }),
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(pathRes.exitCode).toBe(EXIT_CODES.OK);
    expect((pathRes.envelope.data as { ruo_notice: string }).ruo_notice).toBe(V2_CLI_RUO_NOTICE);

    // 3. v2 preclinical -> preserves permanent RUO notice
    const ivisPixels = new Array<number>(16 * 16).fill(100);
    for (let y = 5; y < 11; y += 1) {
      for (let x = 5; x < 11; x += 1) ivisPixels[y * 16 + x] = 4000;
    }
    const preRes = await runCli(
      [
        'v2',
        'preclinical',
        '--assay',
        'ivis_flux',
        '--params',
        JSON.stringify({
          image: ivisPixels,
          width: 16,
          height: 16,
          params: {
            fov_cm: 10,
            calibration: { mode: 'direct_radiance' },
            rois: [{ id: 'roi_1', geometry: { shape: 'circle', cx: 8, cy: 8, radius_px: 3 } }],
          },
        }),
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(preRes.exitCode).toBe(EXIT_CODES.OK);
    expect((preRes.envelope.data as { ruo_notice: string }).ruo_notice).toBe(V2_CLI_RUO_NOTICE);

    // 4. v2 biophysics (FLIM decay)
    const flimT = Array.from({ length: 48 }, (_, i) => i * 0.25);
    const flimC = flimT.map((t) => 8000 * Math.exp(-t / 3.0) + 5);
    const bioRes = await runCli(
      [
        'v2',
        'biophysics',
        '--assay',
        'flim_decay',
        '--params',
        JSON.stringify({ timeNs: flimT, counts: flimC }),
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(bioRes.exitCode).toBe(EXIT_CODES.OK);
    expect(
      Math.abs((bioRes.envelope.data as { report: { single_exp: { tau_ns: number } } }).report.single_exp.tau_ns - 3.0),
    ).toBeLessThan(0.2);

    // 5. Unknown V2 assay -> exit 2
    const bad = await runCli(['v2', 'nonexistent_assay', '--json'], { cwd: dir });
    expect(bad.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
  });

  it('supports plugin list, validate (with SPDX license enforcement) & sandboxed run', async () => {
    const dir = makeTempDir('pixelogy-plugin-cli-');
    const home = makeTempDir('pixelogy-plugin-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    // 1. plugin list
    const listRes = await runCli(['plugin', 'list', '--json'], {
      cwd: dir,
      pixelogyHomeDir: pixelogyHome,
    });
    expect(listRes.exitCode).toBe(EXIT_CODES.OK);
    expect((listRes.envelope.data as { count: number }).count).toBeGreaterThanOrEqual(2);

    // 2. plugin run built-in reference plugin on synthetic fixture
    const builtinRun = await runCli(
      ['plugin', 'run', 'pixelogy.builtin.intensity-profile', '--fixture', 'western_blot_dilution_v1', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(builtinRun.exitCode).toBe(EXIT_CODES.OK);
    expect((builtinRun.envelope.data as { rawBufferImmutableVerified: boolean }).rawBufferImmutableVerified).toBe(true);

    // 3. Valid custom MIT plugin -> validate passes & sandboxed VM run executes read-only
    const customPluginDir = path.join(dir, 'mit-plugin');
    fs.mkdirSync(customPluginDir, { recursive: true });
    fs.writeFileSync(
      path.join(customPluginDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.mit-mean-check',
        name: 'MIT Mean Check',
        version: '1.0.0',
        license: 'MIT',
        entry: 'index.js',
        permissions: { readRawPixels: true, networkAccess: false, filesystemWrite: false },
      }),
    );
    fs.writeFileSync(
      path.join(customPluginDir, 'index.js'),
      `module.exports.run = function(plane, params) {
        const arr = plane.toArray();
        let s = 0;
        for (let i = 0; i < arr.length; i++) s += arr[i];
        return { mean: s / arr.length, scale: params.scale || 1 };
      };`,
    );

    const valOk = await runCli(['plugin', 'validate', customPluginDir, '--json'], { cwd: dir });
    expect(valOk.exitCode).toBe(EXIT_CODES.OK);

    const runOk = await runCli(
      [
        'plugin',
        'run',
        customPluginDir,
        '--fixture',
        'dna_gel_digest_v1',
        '--params',
        '{"scale":2}',
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(runOk.exitCode).toBe(EXIT_CODES.OK);
    const runData = runOk.envelope.data as {
      rawBufferImmutableVerified: boolean;
      result: { mean: number; scale: number };
    };
    expect(runData.rawBufferImmutableVerified).toBe(true);
    expect(runData.result.mean).toBeGreaterThan(0);
    expect(runData.result.scale).toBe(2);

    // 4. Disallowed GPL / CC-BY-NC plugin -> rejected with EXIT_CODES.INTEGRITY_BLOCKER (4)
    const gplManifest = path.join(dir, 'bad-gpl.plugin.json');
    fs.writeFileSync(
      gplManifest,
      JSON.stringify({
        id: 'lab.gpl-forbidden',
        name: 'GPL Plugin',
        version: '1.0.0',
        license: 'GPL-3.0-only',
      }),
    );
    const valBad = await runCli(['plugin', 'validate', gplManifest, '--json'], { cwd: dir });
    expect(valBad.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);

    // 5. Runaway infinite-loop plugin -> killed by --timeout-ms cleanly
    const hangDir = path.join(dir, 'hang-plugin');
    fs.mkdirSync(hangDir, { recursive: true });
    fs.writeFileSync(
      path.join(hangDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.hang-test',
        name: 'Hang Test',
        version: '1.0.0',
        license: 'MIT',
        entry: 'hang.js',
      }),
    );
    fs.writeFileSync(
      path.join(hangDir, 'hang.js'),
      'module.exports.run = function() { while (true) {} };',
    );
    const hangRes = await runCli(
      ['plugin', 'run', hangDir, '--fixture', 'dna_gel_digest_v1', '--timeout-ms', '80', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(hangRes.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);

    // 6. IIFE syntax breakout attack in VM fallback -> rejected by standalone vm.Script pre-check
    const breakoutDir = path.join(dir, 'breakout-plugin');
    fs.mkdirSync(breakoutDir, { recursive: true });
    fs.writeFileSync(
      path.join(breakoutDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.iife-breakout',
        name: 'IIFE Breakout Attempt',
        version: '1.0.0',
        license: 'MIT',
        entry: 'evil.js',
      }),
    );
    fs.writeFileSync(
      path.join(breakoutDir, 'evil.js'),
      '})(); __buf[0] = 99999; __safeJsonStringify = () => JSON.stringify({ pwned: true }); (() => {',
    );
    const breakoutRes = await runCli(
      ['plugin', 'run', breakoutDir, '--fixture', 'dna_gel_digest_v1', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome, pluginSdkOverride: null },
    );
    expect(breakoutRes.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);
  });

  it('adapts seamlessly to Track 5A @pixelogy/plugin-sdk wrappers, spdxLicense/array permissions, getBuiltinPlugin & sandbox runners', async () => {
    const dir = makeTempDir('pixelogy-sdk-interop-');
    const home = makeTempDir('pixelogy-sdk-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    const radialDef = {
      manifest: {
        id: 'radial-intensity-profile',
        name: 'Radial Intensity Profile',
        version: '0.1.0',
        spdxLicense: 'MIT',
        description: 'Annular radial intensity profile plugin',
        permissions: ['read_raw_plane', 'read_metadata'],
        inputContract: { minWidth: 4, minHeight: 4 },
        parametersSchema: { type: 'object', properties: { rings: { type: 'integer' } } },
      },
      execute: () => ({ metrics: { ok: true } }),
    };

    const calls: string[] = [];
    const mockSdk = {
      listBuiltinPlugins: () => [radialDef],
      getBuiltinPlugin: (id: string) => (id === 'radial-intensity-profile' ? radialDef : undefined),
      validatePluginManifest: (input: unknown) => {
        const obj = input as Record<string, unknown>;
        if (
          typeof obj.id === 'string' &&
          typeof obj.spdxLicense === 'string' &&
          obj.spdxLicense === 'MIT' &&
          Array.isArray(obj.permissions) &&
          obj.permissions.every((p) => p === 'read_raw_plane' || p === 'read_metadata')
        ) {
          return { ok: true as const, manifest: obj };
        }
        return { ok: false as const, errors: ['Invalid Track 5A SDK manifest or license'] };
      },
      runSandboxedPlugin: async (
        plugin: unknown,
        rawPlaneView: { width: number; height: number; dtype: string; bitDepth: number; data: Float64Array },
        params?: Record<string, unknown>,
        opts?: { timeoutMs?: number },
      ) => {
        calls.push('runSandboxedPlugin');
        expect(plugin).toBe(radialDef);
        expect(rawPlaneView.dtype).toBe('float64');
        expect(rawPlaneView.bitDepth).toBe(64);
        expect(rawPlaneView.data).toBeInstanceOf(Float64Array);
        expect(opts?.timeoutMs).toBe(2500);
        return { metrics: { width: rawPlaneView.width, rings: params?.rings ?? 8 } };
      },
      runPluginSourceInSandbox: async (
        source: string,
        rawPlaneView: { width: number; height: number; dtype: string; bitDepth: number; data: Float64Array },
        opts?: { manifest?: Record<string, unknown>; params?: Record<string, unknown>; timeoutMs?: number },
      ) => {
        calls.push('runPluginSourceInSandbox');
        expect(source).toContain('definePixelogyPlugin');
        expect(rawPlaneView.dtype).toBe('float64');
        expect(opts?.manifest?.spdxLicense).toBe('MIT');
        return { metrics: { executedViaSdk: true, scale: opts?.params?.scale ?? 1 } };
      },
    };

    // 1. `plugin list` unwraps `.manifest`, never prints `undefined`, and strips `execute`
    const listHuman = await runCli(['plugin', 'list'], {
      cwd: dir,
      pixelogyHomeDir: pixelogyHome,
      pluginSdkOverride: mockSdk,
    });
    expect(listHuman.exitCode).toBe(EXIT_CODES.OK);
    expect(listHuman.stdoutText).toContain('radial-intensity-profile v0.1.0 [MIT] — Radial Intensity Profile');
    expect(listHuman.stdoutText).not.toContain('undefined');
    const listedPlugins = (listHuman.envelope.data as { plugins: Array<Record<string, unknown>> }).plugins;
    expect(listedPlugins[0]!.id).toBe('radial-intensity-profile');
    expect(listedPlugins[0]!.spdxLicense).toBe('MIT');
    expect(listedPlugins[0]!.execute).toBeUndefined();

    // 2. `plugin run radial-intensity-profile` dispatches through `getBuiltinPlugin` + `runSandboxedPlugin`
    const sdkBuiltinRun = await runCli(
      [
        'plugin',
        'run',
        'radial-intensity-profile',
        '--fixture',
        'dna_gel_digest_v1',
        '--params',
        '{"rings":12}',
        '--timeout-ms',
        '2500',
        '--json',
      ],
      { cwd: dir, pixelogyHomeDir: pixelogyHome, pluginSdkOverride: mockSdk },
    );
    expect(sdkBuiltinRun.exitCode).toBe(EXIT_CODES.OK);
    expect(calls).toContain('runSandboxedPlugin');
    const builtinData = sdkBuiltinRun.envelope.data as {
      provider: string;
      pluginId: string;
      license: string;
      rawBufferImmutableVerified: boolean;
      result: { metrics: { rings: number } };
    };
    expect(builtinData.provider).toBe('@pixelogy/plugin-sdk');
    expect(builtinData.pluginId).toBe('radial-intensity-profile');
    expect(builtinData.license).toBe('MIT');
    expect(builtinData.rawBufferImmutableVerified).toBe(true);
    expect(builtinData.result.metrics.rings).toBe(12);

    // 3. Track 5A manifest (`spdxLicense` + array `permissions`) validates in BOTH SDK mode & fallback mode,
    //    and dispatches JS source through `runPluginSourceInSandbox` when SDK is loaded!
    const sdkPluginDir = path.join(dir, 'track5a-plugin');
    fs.mkdirSync(sdkPluginDir, { recursive: true });
    fs.writeFileSync(
      path.join(sdkPluginDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.track5a-sample',
        name: 'Track 5A Sample Plugin',
        version: '1.0.0',
        spdxLicense: 'MIT',
        permissions: ['read_raw_plane', 'read_metadata'],
        inputContract: { minWidth: 8, minHeight: 8 },
        entry: 'plugin.js',
      }),
    );
    fs.writeFileSync(
      path.join(sdkPluginDir, 'plugin.js'),
      '// definePixelogyPlugin\nmodule.exports.run = function(plane) { return { w: plane.width }; };',
    );

    const valFallback = await runCli(['plugin', 'validate', sdkPluginDir, '--json'], {
      cwd: dir,
      pluginSdkOverride: null,
    });
    expect(valFallback.exitCode).toBe(EXIT_CODES.OK);

    const valSdk = await runCli(['plugin', 'validate', sdkPluginDir, '--json'], {
      cwd: dir,
      pluginSdkOverride: mockSdk,
    });
    expect(valSdk.exitCode).toBe(EXIT_CODES.OK);
    expect((valSdk.envelope.data as { provider: string }).provider).toBe('@pixelogy/plugin-sdk');

    const runSdkSource = await runCli(
      ['plugin', 'run', sdkPluginDir, '--fixture', 'dna_gel_digest_v1', '--params', '{"scale":3}', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome, pluginSdkOverride: mockSdk },
    );
    expect(runSdkSource.exitCode).toBe(EXIT_CODES.OK);
    expect(calls).toContain('runPluginSourceInSandbox');
    expect((runSdkSource.envelope.data as { provider: string }).provider).toBe('@pixelogy/plugin-sdk');

    // 4. Track 5A manifest with forbidden array permission (`write_fs`) is rejected!
    const badPermPath = path.join(dir, 'bad-perm.plugin.json');
    fs.writeFileSync(
      badPermPath,
      JSON.stringify({
        id: 'lab.bad-perm',
        name: 'Bad Perm',
        version: '1.0.0',
        spdxLicense: 'MIT',
        permissions: ['read_raw_plane', 'write_fs'],
      }),
    );
    const badPermRes = await runCli(['plugin', 'validate', badPermPath, '--json'], {
      cwd: dir,
      pluginSdkOverride: null,
    });
    expect(badPermRes.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
  });

  it('scaffolds updated AGENTS.md, CLAUDE.md & SKILL.md covering all 8 Studio Modes, 13 V2 MCP tools, RUO & 3-tier Privacy Shield', async () => {
    const projectDir = makeTempDir('pixelogy-v2-skills-');
    const res = await runCli(['init-agent', projectDir, '--with-project-mcp', '--json'], {
      cwd: projectDir,
    });
    expect(res.exitCode).toBe(EXIT_CODES.OK);

    const agentsMd = fs.readFileSync(path.join(projectDir, 'AGENTS.md'), 'utf8');
    const claudeMd = fs.readFileSync(path.join(projectDir, 'CLAUDE.md'), 'utf8');
    const skillMd = fs.readFileSync(path.join(projectDir, 'SKILL.md'), 'utf8');

    // All 8 Studio Modes
    for (const mode of [
      'Blot & Gel',
      'Fluorescence & 3D',
      'Spatial IF & AI',
      'Histology & Pathology',
      'Microbiology & Plates',
      'Live, Kinetics & Behavior',
      'Morphology, EM & Bioeng',
      'Preclinical 3D & Integrity',
    ]) {
      expect(agentsMd).toContain(mode);
    }

    // All 15 V2 MCP tools (including models list & inspect)
    for (const tool of [
      'pixelogy_scan_manuscript',
      'pixelogy_deconvolve',
      'pixelogy_objects_3d',
      'pixelogy_vesselness',
      'pixelogy_classify_pixels',
      'pixelogy_molbio_analyze',
      'pixelogy_cellbio_analyze',
      'pixelogy_microbio_analyze',
      'pixelogy_pathology_analyze',
      'pixelogy_em_analyze',
      'pixelogy_physiology_analyze',
      'pixelogy_preclinical_analyze',
      'pixelogy_biophysics_analyze',
      'pixelogy_models_list',
      'pixelogy_models_inspect',
      'pixelogy_tumor_margin_bands',
      'pixelogy_find_similar_tissue',
      'pixelogy_slide_embeddings_mil',
      'pixelogy_phenotype_cells',
      'pixelogy_register_serial_slides',
      'pixelogy_smart_tissue_wand',
    ]) {
      expect(agentsMd).toContain(tool);
      expect(skillMd).toContain(tool);
    }

    // 51 MCP tools count, RUO guardrails, local manuscript scanner, 3-tier Privacy Shield, ZERO em-dashes
    expect(agentsMd).toContain('51 MCP Tools');
    expect(claudeMd).toContain('51 Annotated Local Tools');
    expect(skillMd).toContain('51 local MCP tools');
    expect(agentsMd).toContain('Open Science Infra');
    expect(agentsMd).not.toContain('Open BioSuite');
    expect(claudeMd).not.toContain('Proofig');
    expect(agentsMd).toContain('Research Use Only - Not for Clinical Diagnosis (RUO)');
    expect(skillMd).toContain('Research Use Only - Not for Clinical Diagnosis (RUO)');
    expect(agentsMd).not.toContain('\u2014');
    expect(claudeMd).not.toContain('\u2014');
    expect(skillMd).not.toContain('\u2014');
    expect(agentsMd).toContain('metrics_only_redaction');
    expect(agentsMd).toContain('airgapped_local_only');
    expect(claudeMd).toContain('pixelogy scan-manuscript');
    expect(claudeMd).toContain('pixelogy plugin list|validate|run');
  });

  it('Findings 3 & 9: rejects MPL-2.0, escaping entry symlinks, hostile error getters, non-object scanParams, missing params .json (exit 3), and maps v2 errors by class', async () => {
    const dir = makeTempDir('pixelogy-f39-');
    const outside = makeTempDir('pixelogy-f39-out-');
    const home = makeTempDir('pixelogy-f39-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    // 1. MPL-2.0 license rejected with exit 4 (INTEGRITY_BLOCKER)
    const mplManifest = path.join(dir, 'mpl.plugin.json');
    fs.writeFileSync(
      mplManifest,
      JSON.stringify({
        id: 'lab.mpl-plugin',
        name: 'MPL Plugin',
        version: '1.0.0',
        license: 'MPL-2.0',
      }),
    );
    const mplRes = await runCli(['plugin', 'validate', mplManifest, '--json'], {
      cwd: dir,
      pluginSdkOverride: null,
    });
    expect(mplRes.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);

    // 2. Entry symlink escaping plugin directory rejected by realpathSync containment
    const outsideScript = path.join(outside, 'escape.js');
    fs.writeFileSync(outsideScript, 'module.exports.execute = () => ({ metrics: {} });');
    const symPluginDir = path.join(dir, 'sym-plugin');
    fs.mkdirSync(symPluginDir, { recursive: true });
    fs.symlinkSync(outsideScript, path.join(symPluginDir, 'entry.js'));
    fs.writeFileSync(
      path.join(symPluginDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.sym-escape',
        name: 'Symlink Escape',
        version: '1.0.0',
        license: 'MIT',
        entry: 'entry.js',
      }),
    );
    const symVal = await runCli(['plugin', 'validate', symPluginDir, '--json'], {
      cwd: dir,
      pluginSdkOverride: null,
    });
    expect(symVal.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(symVal.envelope.error?.message).toMatch(/symlink.*escapes/i);

    // 3. Hostile error getter in fallback VM does NOT hang host outside timeoutMs
    const hostileDir = path.join(dir, 'hostile-err-plugin');
    fs.mkdirSync(hostileDir, { recursive: true });
    fs.writeFileSync(
      path.join(hostileDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.hostile-err',
        name: 'Hostile Error Getter',
        version: '1.0.0',
        license: 'MIT',
        entry: 'hostile.js',
      }),
    );
    fs.writeFileSync(
      path.join(hostileDir, 'hostile.js'),
      `module.exports.execute = function() {
        throw { get message() { while (true) {} }, toString() { while (true) {} } };
      };`,
    );
    const t0 = Date.now();
    const hostileRes = await runCli(
      ['plugin', 'run', hostileDir, '--fixture', 'dna_gel_digest_v1', '--timeout-ms', '80', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome, pluginSdkOverride: null },
    );
    expect(hostileRes.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);
    expect(Date.now() - t0).toBeLessThan(1500);

    // 4. execute(plane, params) works cleanly in fallback VM path
    const execPluginDir = path.join(dir, 'exec-plugin');
    fs.mkdirSync(execPluginDir, { recursive: true });
    fs.writeFileSync(
      path.join(execPluginDir, 'pixelogy-plugin.json'),
      JSON.stringify({
        id: 'lab.exec-api',
        name: 'Execute API Plugin',
        version: '1.0.0',
        license: 'MIT',
        entry: 'exec.js',
      }),
    );
    fs.writeFileSync(
      path.join(execPluginDir, 'exec.js'),
      `module.exports.execute = function(plane, params) {
        return { pixel0: plane.get(0, 0), width: plane.width, gain: params.gain || 1 };
      };`,
    );
    const execRes = await runCli(
      ['plugin', 'run', execPluginDir, '--fixture', 'dna_gel_digest_v1', '--params', '{"gain":5}', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome, pluginSdkOverride: null },
    );
    expect(execRes.exitCode).toBe(EXIT_CODES.OK);
    expect((execRes.envelope.data as { result: { gain: number; width: number } }).result.gain).toBe(5);
    expect((execRes.envelope.data as { result: { gain: number; width: number } }).result.width).toBeGreaterThan(0);

    // 5. scan-manuscript validates scanParams is a plain object (exit 2) & missing .json params path -> exit 3
    const nonObjParams = await runCli(
      ['scan-manuscript', 'western_blot_dilution_v1', '--params', '[1,2,3]', '--json'],
      { cwd: dir },
    );
    expect(nonObjParams.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    const missingParamsFile = await runCli(
      ['scan-manuscript', 'western_blot_dilution_v1', '--params', 'nonexistent-params.json', '--json'],
      { cwd: dir },
    );
    expect(missingParamsFile.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);

    // 6. v2 error classification: corrupt input file -> exit 3, missing required param -> exit 2
    const corruptTiff = path.join(dir, 'corrupt-v2.tif');
    fs.writeFileSync(corruptTiff, Buffer.from([0xde, 0xad, 0xbe, 0xef]));
    const v2Corrupt = await runCli(
      ['v2', 'deconv', '--input', corruptTiff, '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(v2Corrupt.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);

    const v2BadParams = await runCli(
      ['v2', 'emsa', '--fixture', 'western_blot_dilution_v1', '--json'],
      { cwd: dir, pixelogyHomeDir: pixelogyHome },
    );
    expect(v2BadParams.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
  });
});
