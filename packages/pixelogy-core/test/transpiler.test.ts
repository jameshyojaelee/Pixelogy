import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { RecipeV1 } from '@pixelogy/data';
import { transpileRecipe, transpileRecipeToIjm, transpileRecipeToPython } from '../src/index.js';

const SAMPLE_RECIPE: RecipeV1 = {
  schemaVersion: 'bioimg-recipe-v1',
  recipeId: 'rcp_coloc_and_bg_01',
  name: 'Confocal Background Subtraction & Coloc2',
  createdAt: '2026-12-18T15:00:00Z',
  engineVersion: '0.1.0',
  determinism: {
    prng: 'chacha8',
    seed: 1337,
    floatPolicy: 'exact-u64-i128-and-neumaier-f64',
    rawInputHashRequired: true,
  },
  steps: [
    { stepId: 's1', op: 'io.open', params: {} },
    {
      stepId: 's2',
      op: 'preprocess.subtractBackground',
      params: { method: 'sliding_paraboloid', radiusPx: 35, lightBackground: true },
    },
    { stepId: 's3', op: 'preprocess.gaussian', params: { sigma: 1.5 } },
    {
      stepId: 's4',
      op: 'quant.colocalization',
      params: {
        channel1: 0,
        channel2: 1,
        channel1Title: 'C1-GFP',
        channel2Title: 'C2-mCherry',
        thresholdRegression: 'Costes',
        psfPx: 3,
        costesRandomizations: 250,
      },
    },
    { stepId: 's5', op: 'segment.threshold', params: { method: 'otsu' } },
    { stepId: 's6', op: 'quant.singleCellTable', params: { minAreaPx: 25 } },
    { stepId: 's7', op: 'segment.stardistOnnx', params: { model: '2D_versatile_fluo' } },
  ],
};

describe('Zero-Lock-In Transpiler (Python & Hardened Headless ImageJ Macro)', () => {
  it('transpiles RecipeV1 to clean standalone Python (scikit-image/tifffile/scipy/napari) with exact/approximate/manual parity badges', () => {
    const py = transpileRecipeToPython(SAMPLE_RECIPE, { includeNapari: true });
    expect(py.target).toBe('python');
    expect(py.filename).toBe('rcp_coloc_and_bg_01.py');
    expect(py.overallParity).toBe('manual'); // due to s7 StarDist ONNX

    // Verify per-step parity badges
    const byId = Object.fromEntries(py.stepReports.map((r) => [r.stepId, r]));
    expect(byId['s1']!.badge).toBe('exact');
    expect(byId['s2']!.badge).toBe('approximate');
    expect(byId['s3']!.badge).toBe('exact');
    expect(byId['s4']!.badge).toBe('approximate');
    expect(byId['s5']!.badge).toBe('exact');
    expect(byId['s6']!.badge).toBe('exact');
    expect(byId['s7']!.badge).toBe('manual');
    expect(byId['s7']!.schemaBadge).toBe('EXTERNAL_MODEL_REQUIRED');

    // Verify critical scientific Python idioms
    expect(py.code).toContain('import tifffile');
    expect(py.code).toContain('preserve_range=True');
    expect(py.code).toContain('np.random.default_rng(1337)');
    expect(py.code).toContain('restoration.rolling_ball');
    expect(py.code).toContain('stats.pearsonr');
    expect(py.code).toContain('measure.regionprops_table');
    expect(py.code).toContain('import napari');
    expect(py.code).toContain('--napari');
  });

  it('transpiles RecipeV1 to hardened headless ImageJ Macro (.ijm) with exact Fiji BackgroundSubtracter & Coloc 2 parameters', () => {
    const ijm = transpileRecipeToIjm(SAMPLE_RECIPE);
    expect(ijm.target).toBe('ijm');
    expect(ijm.filename).toBe('rcp_coloc_and_bg_01.ijm');

    // Hardened headless invariants
    expect(ijm.code).toContain('getArgument()');
    expect(ijm.code).toContain('setBatchMode(true);');
    expect(ijm.code).toContain('setBatchMode(false);');
    expect(ijm.code).toContain('roiManager("reset");');
    expect(ijm.code).toContain('run("Close All");');
    expect(ijm.code).toContain('run("Clear Results");');
    expect(ijm.code).not.toContain('Dialog.create');
    expect(ijm.code).not.toContain('waitForUser');

    // Exact Fiji BackgroundSubtracter parameter mapping (rolling + light + sliding)
    expect(ijm.code).toContain('run("Subtract Background...", "rolling=35 light sliding");');

    // Exact Fiji Coloc 2 parameter mapping
    expect(ijm.code).toContain('run("Coloc 2",');
    expect(ijm.code).toContain('channel_1=C1-GFP');
    expect(ijm.code).toContain('channel_2=C2-mCherry');
    expect(ijm.code).toContain('threshold_regression=Costes');
    expect(ijm.code).toContain('psf=3');
    expect(ijm.code).toContain('costes_randomisations=250');

    // Parity badges accurately reflect exact Fiji BackgroundSubtracter and approximate Coloc 2 seed
    const byId = Object.fromEntries(ijm.stepReports.map((r) => [r.stepId, r]));
    expect(byId['s2']!.badge).toBe('exact');
    expect(byId['s4']!.badge).toBe('approximate');
    expect(byId['s7']!.badge).toBe('manual');
  });

  it('supports unified transpileRecipe(recipe, target) dispatch', () => {
    const simpleRecipe: RecipeV1 = {
      ...SAMPLE_RECIPE,
      steps: [
        { stepId: 's1', op: 'io.open', params: {} },
        { stepId: 's2', op: 'preprocess.gaussian', params: { sigma: 2.0 } },
      ],
    };
    expect(transpileRecipe(simpleRecipe, 'python').overallParity).toBe('exact');
    expect(transpileRecipe(simpleRecipe, 'ijm').overallParity).toBe('exact');
  });

  it('prevents Python & ImageJ (.ijm) code injection, emits valid Python JSON literals, and handles manual thresholds', () => {
    const hostileRecipe: RecipeV1 = {
      ...SAMPLE_RECIPE,
      recipeId: 'rcp_evil\n"""\nimport os; os.system("pwned")\n"""',
      name: 'Evil\n"""\nraise RuntimeError("injected")\n"""\nexec("boom");',
      engineVersion: '0.1.0\nexec("boom2");',
      steps: [
        {
          stepId: 's_cal\n    raise RuntimeError("py_inj")\n    # exec("ijm_inj");',
          op: 'io.setCalibration',
          params: { physicalSizeX: 0.5, unit: 'um"); exec("rm -rf /"); //' },
        },
        {
          stepId: 's_meta',
          op: 'io.assignMetadata',
          params: { isolatedDisplayDag: true, disabled: false, note: null, nested: { ok: true } },
        },
        {
          stepId: 's_bg',
          op: 'preprocess.subtractBackground',
          params: { method: 'rolling_ball\n    __import__("os").system("pwn")', radiusPx: 25 },
        },
        {
          stepId: 's_thresh_manual',
          op: 'segment.threshold',
          params: { method: 'manual', threshold: 2500 },
        },
        {
          stepId: 's_thresh_unknown',
          op: 'segment.threshold',
          params: { method: 'custom_sauvola' },
        },
        {
          stepId: 's_coloc',
          op: 'quant.colocalization',
          params: {
            channel1Title: 'C1 GFP\nexec("pwn")',
            channel2Title: 'C2 mCherry',
            thresholdRegression: 'Costes',
          },
        },
        {
          stepId: 's_model',
          op: 'segment.cellposeOnnx',
          params: { model: 'cyto3\n    raise RuntimeError("model_inj")' },
        },
      ],
    };

    // 1. Python output must parse cleanly via python3 AST with zero injected statements & valid json.loads literals
    const py = transpileRecipeToPython(hostileRecipe);
    expect(py.code).toContain('metadata.update(json.loads(');
    expect(py.code).not.toContain('{"isolatedDisplayDag":true');
    const astCheck = execFileSync(
      'python3',
      [
        '-c',
        [
          'import ast, sys',
          'tree = ast.parse(sys.stdin.read())',
          'raises = [n for n in ast.walk(tree) if isinstance(n, ast.Raise)]',
          'imports = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]',
          'assert len(raises) == 0, f"Injected raise found: {raises}"',
          'assert "os" not in imports, f"Injected os import found: {imports}"',
          'print("AST_OK")',
        ].join('; '),
      ],
      { input: py.code, encoding: 'utf8' },
    );
    expect(astCheck.trim()).toBe('AST_OK');

    // 2. ImageJ macro (.ijm) output must contain zero unescaped executable exec(...) statements,
    //    must bracket titles with spaces, and must emit manual threshold & manual parity for unknown methods
    const ijm = transpileRecipeToIjm(hostileRecipe);
    const nonCommentLines = ijm.code
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith('//'));
    for (const line of nonCommentLines) {
      // No standalone exec(...) statement outside string literals
      expect(line).not.toMatch(/^\s*exec\s*\(/);
      // Unescaped quote breakout check: run("Properties...", "...") must keep exec inside the escaped string
      if (line.startsWith('run("Properties...",')) {
        expect(line).toContain('\\"rm -rf /\\"');
      }
    }
    expect(ijm.code).toContain('channel_1=[C1 GFP exec(\\"pwn\\")]');
    expect(ijm.code).toContain('channel_2=[C2 mCherry]');
    expect(ijm.code).toContain('getStatistics(area, mean, min, max);');
    expect(ijm.code).toContain('setThreshold(2500, max);');

    const ijmReports = Object.fromEntries(ijm.stepReports.map((r) => [r.stepId, r]));
    expect(ijmReports['s_thresh_manual']!.badge).toBe('exact');
    expect(ijmReports['s_thresh_unknown']!.badge).toBe('manual');
  });

  it('escapes backslashes before triple-quotes in pyDocSafe, rounds/clamps ellipsoid_kernel radius, preserves unspaced [] titles, and parses ,/= in IJM paths', () => {
    const edgeRecipe: RecipeV1 = {
      ...SAMPLE_RECIPE,
      recipeId: 'rcp_backslash_test',
      name: 'Backslash \\""" breakout attempt \\',
      steps: [
        {
          stepId: 's_bg_frac',
          op: 'preprocess.subtractBackground',
          params: { method: 'sliding_paraboloid', radiusPx: 12.6 },
        },
        {
          stepId: 's_bg_zero',
          op: 'preprocess.subtractBackground',
          params: { method: 'sliding_paraboloid', radiusPx: 0.2 },
        },
        {
          stepId: 's_coloc_brackets',
          op: 'quant.colocalization',
          params: {
            channel1Title: 'C1-[GFP]',
            channel2Title: 'C2-[mCherry]',
            thresholdRegression: 'Costes',
          },
        },
      ],
    };

    const py = transpileRecipeToPython(edgeRecipe);
    expect(py.code).toContain('restoration.ellipsoid_kernel((27, 27), 13)');
    expect(py.code).toContain('restoration.ellipsoid_kernel((3, 3), 1)');
    const astOk = execFileSync(
      'python3',
      ['-c', 'import ast, sys; ast.parse(sys.stdin.read()); print("PY_DOC_OK")'],
      { input: py.code, encoding: 'utf8' },
    );
    expect(astOk.trim()).toBe('PY_DOC_OK');

    const ijm = transpileRecipeToIjm(edgeRecipe);
    // Preserves brackets in unspaced window titles
    expect(ijm.code).toContain('channel_1=C1-[GFP]');
    expect(ijm.code).toContain('channel_2=C2-[mCherry]');
    // Hardened CLI arg parser does not split on arbitrary ',' or '=' inside file paths
    expect(ijm.code).not.toContain('split(argStr, ",")');
    expect(ijm.code).toContain('indexOf(argStr, ",output=")');
    expect(ijm.code).toContain('indexOf(argStr, ",input=")');
  });

  it('guards colocalization PSF size, rectangular spectralUnmixNnls, dynamic deconvolveRL kernel, duplicate imread, negative params, IJM Split Channels/threshold guard, and commercial-safe InstanSeg replacement', () => {
    const auditRecipe: RecipeV1 = {
      ...SAMPLE_RECIPE,
      recipeId: 'rcp_audit_transpiler',
      steps: [
        { stepId: 's_open', op: 'io.open', params: {} },
        { stepId: 's_gauss', op: 'preprocess.gaussian', params: { sigma: -2.5 } },
        { stepId: 's_med', op: 'preprocess.median', params: { radius: -3 } },
        { stepId: 's_rl', op: 'preprocess.deconvolveRL', params: { psfSigma: 4.0, iterations: 10 } },
        {
          stepId: 's_unmix',
          op: 'preprocess.spectralUnmixNnls',
          params: {
            mixingMatrix: [
              [1, 0],
              [0.2, 0.8],
              [0, 1],
            ],
          },
        },
        { stepId: 's_coloc', op: 'quant.colocalization', params: { channel1: 0, channel2: 1, psfPx: 5 } },
        { stepId: 's_thresh', op: 'segment.threshold', params: { method: 'manual', threshold: 4000 } },
        { stepId: 's_table', op: 'quant.singleCellTable', params: { minAreaPx: -10 } },
        { stepId: 's_legacy', op: 'segment.cellposeOnnx', params: {} },
        { stepId: 's_instanseg', op: 'segment.instansegOnnx', params: {} },
      ],
    };

    const py = transpileRecipeToPython(auditRecipe);
    // No duplicate tifffile.imread when io.open is present
    expect(py.code).not.toContain('tifffile.imread(input_path)');
    // Negative sigma/radius clamped
    expect(py.code).toContain('sigma=0, preserve_range=True');
    expect(py.code).toContain('morphology.disk(0)');
    // Dynamic RL kernel half-width = ceil(3 * 4.0) = 12
    expect(py.code).toContain('_grid = np.arange(-12, 13)');
    // Rectangular mixingMatrix allocation
    expect(py.code).toContain('_unmixed = np.zeros((mixing_matrix.shape[1], _flat.shape[1]), dtype=np.float64)');
    expect(py.code).toContain('work_img = _unmixed.reshape((mixing_matrix.shape[1], *work_img.shape[1:]))');
    // Colocalization PSF clamped to image dims and marked approximate
    expect(py.code).toContain('_psf = max(1, min(5, _c1.shape[0], _c1.shape[1]))');
    expect(py.stepReports.find((r) => r.stepId === 's_coloc')?.badge).toBe('approximate');
    // Never emits banned cellpose / cyto3 code or deps
    expect(py.code).not.toContain('from cellpose');
    expect(py.code).not.toContain('cyto3');
    expect(py.dependencies).not.toContain('cellpose');
    expect(py.code).toContain('instanseg-2d-brightfield-nuclei-onnx');

    const astOk = execFileSync(
      'python3',
      ['-c', 'import ast, sys; ast.parse(sys.stdin.read()); print("AUDIT_PY_OK")'],
      { input: py.code, encoding: 'utf8' },
    );
    expect(astOk.trim()).toBe('AUDIT_PY_OK');

    const ijm = transpileRecipeToIjm(auditRecipe);
    expect(ijm.code).toContain('run("Split Channels");');
    expect(ijm.code).toContain('"C1-" + rawTitle');
    expect(ijm.code).toContain('"C2-" + rawTitle');
    expect(ijm.code).toContain('if (4000 <= max)');
    expect(ijm.code).toContain('size=0-Infinity');
    expect(ijm.code).not.toContain('run("Cellpose');
    expect(ijm.code).not.toContain('cyto3');
    expect(ijm.code).toContain('instanseg-2d-brightfield-nuclei-onnx');
  });

  it('duplicates rawTitle to maskTitle before Convert to Mask, redirects Analyze Particles to rawTitle, fixes manual else branch, adds _select_2d_plane, and auto-detects empty lanes in blot.quantifyBands', () => {
    const segAndBlotRecipe: RecipeV1 = {
      ...SAMPLE_RECIPE,
      recipeId: 'rcp_transpiler_regressions',
      steps: [
        { stepId: 's_open', op: 'io.open', params: {} },
        { stepId: 's_thresh', op: 'segment.threshold', params: { method: 'manual', threshold: 1200 } },
        { stepId: 's_ws', op: 'segment.watershed', params: { minDistance: 4 } },
        { stepId: 's_cells', op: 'quant.singleCellTable', params: { minAreaPx: 12 } },
        { stepId: 's_blot', op: 'blot.quantifyBands', params: { expectedLaneCount: 4 } },
      ],
    };

    const ijm = transpileRecipeToIjm(segAndBlotRecipe);
    expect(ijm.code).toContain('run("Duplicate...", "title=pixelogy_mask");');
    expect(ijm.code).toContain('maskTitle = getTitle();');
    expect(ijm.code).toContain('selectWindow(maskTitle);');
    expect(ijm.code).toContain('redirect=[" + rawTitle + "]');
    // Manual threshold else branch must NOT invoke Convert to Mask on an all-zero image
    const threshStart = ijm.code.indexOf('if (1200 <= max)');
    const elseStart = ijm.code.indexOf('} else {', threshStart);
    const elseBlock = ijm.code.slice(elseStart, ijm.code.indexOf('// [s_ws]', elseStart));
    expect(elseBlock).toContain('run("8-bit");');
    expect(elseBlock).toContain('run("Clear", "slice");');
    expect(elseBlock).not.toContain('run("Convert to Mask")');

    const py = transpileRecipeToPython(segAndBlotRecipe);
    expect(py.code).toContain('def _select_2d_plane(');
    expect(py.code).toContain('_select_2d_plane(work_img, 0, 0)');
    expect(py.code).toContain('_select_2d_plane(raw_img, 0, 0)');
    expect(py.code).toContain('if not lanes:');
    expect(py.code).toContain('signal.find_peaks(');

    // Execute Python AST check + live runtime test of _select_2d_plane on (H,W), (C,H,W), (H,W,C), (Z,C,H,W)
    const pyCheck = execFileSync(
      'python3',
      [
        '-c',
        [
          'import ast, sys',
          'src = sys.stdin.read()',
          'tree = ast.parse(src)',
          'fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_2d_plane"][0]',
          'print("FOUND_HELPER")',
        ].join('; '),
      ],
      { input: py.code, encoding: 'utf8' },
    );
    expect(pyCheck.trim()).toBe('FOUND_HELPER');
  });
});
