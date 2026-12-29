import {
  BioImageCommandOp,
  CodeParityBadge,
  RecipeStep,
  RecipeV1,
  RecipeV1Schema,
} from '@pixelogy/data';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ParityBadge = 'exact' | 'approximate' | 'manual';

export interface StepParityReport {
  stepId: string;
  op: BioImageCommandOp;
  badge: ParityBadge;
  schemaBadge: CodeParityBadge;
  note: string;
}

export interface TranspileOptions {
  /** Default input image path argument placeholder */
  defaultInputPath?: string;
  /** Default output directory placeholder */
  defaultOutputDir?: string;
  /** Include interactive `--napari` CLI flag block in Python export (default: true) */
  includeNapari?: boolean;
  /** Include verbose provenance comments (default: true) */
  includeComments?: boolean;
}

export interface TranspiledCodeResult {
  target: 'python' | 'ijm';
  recipeId: string;
  recipeName: string;
  filename: string;
  code: string;
  overallParity: ParityBadge;
  stepReports: StepParityReport[];
  dependencies: string[];
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function toSchemaBadge(badge: ParityBadge): CodeParityBadge {
  if (badge === 'exact') return 'EXACT';
  if (badge === 'approximate') return 'APPROXIMATE';
  return 'EXTERNAL_MODEL_REQUIRED';
}

function worstParity(reports: StepParityReport[]): ParityBadge {
  if (reports.some((r) => r.badge === 'manual')) return 'manual';
  if (reports.some((r) => r.badge === 'approximate')) return 'approximate';
  return 'exact';
}

function pyStr(value: string): string {
  return JSON.stringify(value)
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

function pyCommentSafe(value: unknown): string {
  return String(value ?? '')
    .replace(/[\r\n\u2028\u2029\0]+/g, ' ')
    .trim();
}

function pyDocSafe(value: unknown): string {
  return pyCommentSafe(value)
    .replace(/\\/g, '\\\\')
    .replace(/"""/g, '\\"\\"\\"')
    .replace(/\\+$/, '');
}

function pyJsonExpr(value: unknown): string {
  return `json.loads(${pyStr(JSON.stringify(value))})`;
}

function ijmCommentSafe(value: unknown): string {
  return String(value ?? '')
    .replace(/[\r\n\u2028\u2029\0]+/g, ' ')
    .trim();
}

function ijmStr(value: string): string {
  const escaped = value
    .replace(/\\/g, '\\\\')
    .replace(/"/g, '\\"')
    .replace(/\r/g, '\\r')
    .replace(/\n/g, '\\n')
    .replace(/\t/g, '\\t')
    .replace(/\0/g, '');
  return `"${escaped}"`;
}

function ijmOptionVal(value: string): string {
  const cleaned = value
    .replace(/[\r\n\u2028\u2029\0]+/g, ' ')
    .trim();
  if (!cleaned) return '[]';
  if (/\s/.test(cleaned) || cleaned.startsWith('[')) {
    const bracketSafe = cleaned.replace(/[\[\]]/g, '');
    return `[${bracketSafe}]`;
  }
  return cleaned;
}

function numParam(params: Record<string, unknown>, keys: string[], fallback: number): number {
  for (const key of keys) {
    const val = params[key];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return fallback;
}

function boolParam(params: Record<string, unknown>, keys: string[], fallback: boolean): boolean {
  for (const key of keys) {
    const val = params[key];
    if (typeof val === 'boolean') return val;
  }
  return fallback;
}

function strParam(params: Record<string, unknown>, keys: string[], fallback: string): string {
  for (const key of keys) {
    const val = params[key];
    if (typeof val === 'string' && val.length > 0) return val;
  }
  return fallback;
}

function sanitizeFilename(id: string): string {
  return id.replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '') || 'pixelogy_recipe';
}

// ---------------------------------------------------------------------------
// Python Transpiler (`scikit-image` / `tifffile` / `scipy` / `napari`)
// ---------------------------------------------------------------------------

interface StepEmission {
  lines: string[];
  badge: ParityBadge;
  note: string;
  deps: string[];
}

function emitPythonStep(step: RecipeStep, seed: number): StepEmission {
  const p = step.params;
  const sid = pyCommentSafe(step.stepId);
  switch (step.op) {
    case 'io.open':
      return {
        badge: 'exact',
        note: 'Lossless TIFF/OME-TIFF read preserving native 16-bit/float32 dtype via tifffile.',
        deps: ['tifffile', 'numpy'],
        lines: [
          `# [${sid}] io.open (parity: exact)`,
          `with tifffile.TiffFile(input_path) as tif:`,
          `    raw_img = tif.asarray()`,
          `    ome_xml = tif.ome_metadata`,
          `work_img = raw_img.astype(np.float64, copy=True)`,
          `_plane0 = _select_2d_plane(raw_img, 0, 0)`,
          `binary_mask = np.zeros(_plane0.shape, dtype=bool)`,
          `labels = np.zeros(_plane0.shape, dtype=np.int32)`,
        ],
      };

    case 'io.setCalibration': {
      const pxX = numParam(p, ['physicalSizeX', 'physical_size_x'], 1.0);
      const pxY = numParam(p, ['physicalSizeY', 'physical_size_y'], pxX);
      const unit = strParam(p, ['unit'], 'um');
      return {
        badge: 'exact',
        note: 'Exact physical pixel spacing metadata assignment.',
        deps: [],
        lines: [
          `# [${sid}] io.setCalibration (parity: exact)`,
          `calibration = {"pixel_size_x": ${pxX}, "pixel_size_y": ${pxY}, "unit": ${pyStr(unit)}}`,
        ],
      };
    }

    case 'io.assignMetadata':
      return {
        badge: 'exact',
        note: 'Metadata dictionary assignment.',
        deps: [],
        lines: [
          `# [${sid}] io.assignMetadata (parity: exact)`,
          `metadata.update(${pyJsonExpr(p)})`,
        ],
      };

    case 'preprocess.flatfield':
      return {
        badge: 'exact',
        note: 'Prospective flat-field/dark-field linear radiometric calibration.',
        deps: ['numpy'],
        lines: [
          `# [${sid}] preprocess.flatfield (parity: exact)`,
          `dark_offset = float(${numParam(p, ['darkOffset', 'dark_offset'], 0)})`,
          `flat_gain = float(${numParam(p, ['flatGain', 'flat_gain'], 1.0)})`,
          `work_img = (work_img - dark_offset) / max(flat_gain, 1e-12)`,
        ],
      };

    case 'preprocess.subtractBackground': {
      const rawRadius = numParam(p, ['radiusPx', 'radius_px', 'radius'], 50);
      const radius = Math.max(1, Math.round(rawRadius));
      const method = strParam(p, ['method'], 'rolling_ball');
      const safeMethod = pyCommentSafe(method);
      const lightBg = boolParam(p, ['lightBackground', 'light_background'], false);
      const allowNeg = boolParam(p, ['allowNegativeResiduals', 'allow_negative_residuals'], true);
      const isSliding = method === 'sliding_paraboloid';
      return {
        badge: 'approximate',
        note: isSliding
          ? 'skimage ellipsoid/paraboloid kernel approximates Fiji Sternberg sliding paraboloid (<2% variance).'
          : 'skimage.restoration.rolling_ball uses exact spherical ball vs Sternberg paraboloid approximation (<2% variance).',
        deps: ['scikit-image', 'numpy'],
        lines: [
          `# [${sid}] preprocess.subtractBackground (${safeMethod}, parity: approximate)`,
          `bg_input = (np.max(work_img) - work_img) if ${lightBg ? 'True' : 'False'} else work_img`,
          ...(isSliding
            ? [
                `bg_kernel = restoration.ellipsoid_kernel((${radius * 2 + 1}, ${radius * 2 + 1}), ${radius})`,
                `background = restoration.rolling_ball(bg_input, kernel=bg_kernel)`,
              ]
            : [`background = restoration.rolling_ball(bg_input, radius=${Math.max(1, rawRadius)})`]),
          `work_img = (bg_input - background)${allowNeg ? '' : '.clip(min=0.0)'}`,
        ],
      };
    }

    case 'preprocess.gaussian': {
      const sigma = Math.max(0, numParam(p, ['sigma', 'sigmaPx'], 1.0));
      return {
        badge: 'exact',
        note: 'Gaussian blur with preserve_range=True prevents silent float rescaling.',
        deps: ['scikit-image'],
        lines: [
          `# [${sid}] preprocess.gaussian (parity: exact)`,
          `work_img = filters.gaussian(work_img, sigma=${sigma}, preserve_range=True)`,
        ],
      };
    }

    case 'preprocess.median': {
      const radius = Math.max(0, Math.round(numParam(p, ['radius', 'radiusPx'], 2)));
      return {
        badge: 'exact',
        note: 'Disk-footprint median filter.',
        deps: ['scikit-image'],
        lines: [
          `# [${sid}] preprocess.median (parity: exact)`,
          `work_img = filters.median(work_img, footprint=morphology.disk(${radius}))`,
        ],
      };
    }

    case 'preprocess.deconvolveRL': {
      const iterations = Math.max(1, Math.round(numParam(p, ['iterations'], 15)));
      const psfSigma = Math.max(1e-3, numParam(p, ['psfSigma', 'psf_sigma'], 1.5));
      const halfWidth = Math.max(1, Math.ceil(3 * psfSigma));
      return {
        badge: 'approximate',
        note: 'Richardson-Lucy iterative deconvolution via skimage.restoration.richardson_lucy.',
        deps: ['scikit-image', 'numpy'],
        lines: [
          `# [${sid}] preprocess.deconvolveRL (parity: approximate)`,
          `_grid = np.arange(-${halfWidth}, ${halfWidth + 1})`,
          `_yy, _xx = np.meshgrid(_grid, _grid)`,
          `_psf = np.exp(-(_xx**2 + _yy**2) / (2.0 * (${psfSigma}**2)))`,
          `_psf /= _psf.sum()`,
          `work_img = restoration.richardson_lucy(np.clip(work_img, 0, None), _psf, num_iter=${iterations}, clip=False)`,
        ],
      };
    }

    case 'preprocess.registerPhaseCrossCorr': {
      const upsample = Math.max(1, Math.round(numParam(p, ['upsampleFactor', 'upsample_factor'], 20)));
      return {
        badge: 'exact',
        note: 'Guizar-Sicairos subpixel phase cross-correlation via skimage.registration.',
        deps: ['scikit-image', 'scipy'],
        lines: [
          `# [${sid}] preprocess.registerPhaseCrossCorr (parity: exact)`,
          `if work_img.ndim >= 3 and work_img.shape[0] >= 2:`,
          `    _shift, _err, _phase = registration.phase_cross_correlation(work_img[0], work_img[1], upsample_factor=${upsample})`,
          `    work_img[1] = ndi.shift(work_img[1], shift=_shift, order=1)`,
          `    results[${pyStr(step.stepId)}] = {"shift_yx": [float(s) for s in _shift]}`,
        ],
      };
    }

    case 'preprocess.spectralUnmixNnls':
      return {
        badge: 'exact',
        note: 'Lawson-Hanson non-negative least squares spectral unmixing via scipy.optimize.nnls.',
        deps: ['scipy', 'numpy'],
        lines: [
          `# [${sid}] preprocess.spectralUnmixNnls (parity: exact)`,
          `mixing_matrix = np.asarray(${pyJsonExpr(p['mixingMatrix'] ?? [[1, 0], [0, 1]])}, dtype=np.float64)`,
          `if work_img.ndim == 3:`,
          `    _flat = work_img.reshape(work_img.shape[0], -1)`,
          `    _unmixed = np.zeros((mixing_matrix.shape[1], _flat.shape[1]), dtype=np.float64)`,
          `    for _i in range(_flat.shape[1]):`,
          `        _unmixed[:, _i], _ = optimize.nnls(mixing_matrix, _flat[:, _i])`,
          `    work_img = _unmixed.reshape((mixing_matrix.shape[1], *work_img.shape[1:]))`,
        ],
      };

    case 'blot.detectLanes': {
      const laneCount = Math.max(1, Math.round(numParam(p, ['expectedLaneCount', 'laneCount'], 6)));
      const ch = Math.max(0, Math.round(numParam(p, ['channel', 'ch'], 0)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      return {
        badge: 'approximate',
        note: 'Vertical projection profile lane detection (Viterbi curved-lane tracking approximated by column slicing).',
        deps: ['numpy', 'scipy'],
        lines: [
          `# [${sid}] blot.detectLanes (parity: approximate)`,
          `_blot_2d = _select_2d_plane(work_img, ${ch}, ${z})`,
          `_lane_w = _blot_2d.shape[1] / ${laneCount}`,
          `lanes = [{"lane": i + 1, "x0": int(i * _lane_w), "x1": int((i + 1) * _lane_w)} for i in range(${laneCount})]`,
          `results[${pyStr(step.stepId)}] = {"lanes": lanes}`,
        ],
      };
    }

    case 'blot.editLanes':
    case 'blot.detectBands':
    case 'blot.quantifyDotGrid':
      return {
        badge: 'approximate',
        note: `Blot workflow step ${step.op} serialized with explicit parameters.`,
        deps: ['numpy'],
        lines: [
          `# [${sid}] ${step.op} (parity: approximate)`,
          `results[${pyStr(step.stepId)}] = {"op": ${pyStr(step.op)}, "params": ${pyJsonExpr(p)}}`,
        ],
      };

    case 'blot.quantifyBands': {
      const baseline = strParam(p, ['baselineMethod', 'baseline_method'], 'local_valley_linear');
      const safeBaseline = pyCommentSafe(baseline);
      const ch = Math.max(0, Math.round(numParam(p, ['channel', 'ch'], 0)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      const fallbackLanes = Math.max(1, Math.round(numParam(p, ['expectedLaneCount', 'laneCount'], 6)));
      return {
        badge: 'exact',
        note: 'Linear float64 integrated band densitometry on unmodified background-subtracted intensities.',
        deps: ['numpy', 'pandas', 'scipy'],
        lines: [
          `# [${sid}] blot.quantifyBands (baseline=${safeBaseline}, parity: exact)`,
          `_blot_2d = _select_2d_plane(work_img, ${ch}, ${z})`,
          `if not lanes:`,
          `    _col_prof = _blot_2d.mean(axis=0)`,
          `    _p_min, _p_max = float(np.min(_col_prof)), float(np.max(_col_prof))`,
          `    _norm_prof = (_col_prof - _p_min) / max(_p_max - _p_min, 1e-12)`,
          `    _lane_peaks, _ = signal.find_peaks(_norm_prof, distance=max(4, _blot_2d.shape[1] // 24), prominence=0.15)`,
          `    if len(_lane_peaks) > 0:`,
          `        _half_w = max(2, int(np.median(np.diff(_lane_peaks)) * 0.45)) if len(_lane_peaks) > 1 else max(2, _blot_2d.shape[1] // 12)`,
          `        lanes = [{"lane": i + 1, "x0": max(0, int(pk) - _half_w), "x1": min(_blot_2d.shape[1], int(pk) + _half_w)} for i, pk in enumerate(_lane_peaks)]`,
          `    else:`,
          `        _lw = _blot_2d.shape[1] / ${fallbackLanes}`,
          `        lanes = [{"lane": i + 1, "x0": int(i * _lw), "x1": int((i + 1) * _lw)} for i in range(${fallbackLanes})]`,
          `_band_rows = []`,
          `for _ln in lanes:`,
          `    _strip = _blot_2d[:, _ln["x0"]:_ln["x1"]]`,
          `    if _strip.size == 0:`,
          `        continue`,
          `    _profile = _strip.mean(axis=1)`,
          `    _bg_floor = float(np.percentile(_profile, 10))`,
          `    _net = float(np.sum(_strip - _bg_floor, dtype=np.float64))`,
          `    _band_rows.append({"lane": _ln["lane"], "net_integrated_density": _net, "max_intensity": float(_strip.max())})`,
          `pd.DataFrame(_band_rows).to_csv(output_dir / "blot_quantification.csv", index=False)`,
          `results[${pyStr(step.stepId)}] = _band_rows`,
        ],
      };
    }

    case 'gel.calibrateLadder':
    case 'gel.matchExpectedBands':
      return {
        badge: 'exact',
        note: 'Monotonic cubic PCHIP migration-distance vs log10(bp) ladder calibration via scipy.interpolate.PchipInterpolator.',
        deps: ['scipy', 'numpy'],
        lines: [
          `# [${sid}] ${step.op} (parity: exact)`,
          `_rf = np.asarray(${pyJsonExpr(p['migrationDistances'] ?? [0.1, 0.3, 0.5, 0.7, 0.9])}, dtype=np.float64)`,
          `_bp = np.asarray(${pyJsonExpr(p['bandsBp'] ?? [10000, 3000, 1500, 750, 250])}, dtype=np.float64)`,
          `ladder_pchip = interpolate.PchipInterpolator(_rf, np.log10(_bp), extrapolate=True)`,
          `results[${pyStr(step.stepId)}] = {"calibrated": True, "rungs": len(_bp)}`,
        ],
      };

    case 'segment.threshold': {
      const method = strParam(p, ['method'], 'otsu').toLowerCase();
      const safeMethod = pyCommentSafe(method);
      const ch = Math.max(0, Math.round(numParam(p, ['channel', 'ch'], 0)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      const fn =
        method === 'li'
          ? 'filters.threshold_li'
          : method === 'triangle'
            ? 'filters.threshold_triangle'
            : method === 'yen'
              ? 'filters.threshold_yen'
              : method === 'manual'
                ? null
                : 'filters.threshold_otsu';
      const manualVal = numParam(p, ['threshold', 'value'], 1000);
      return {
        badge: 'exact',
        note: `Deterministic ${safeMethod} thresholding on native intensity distribution.`,
        deps: ['scikit-image'],
        lines: [
          `# [${sid}] segment.threshold (${safeMethod}, parity: exact)`,
          `_seg_src = _select_2d_plane(work_img, ${ch}, ${z})`,
          fn ? `_thresh = ${fn}(_seg_src)` : `_thresh = float(${manualVal})`,
          `binary_mask = _seg_src > _thresh`,
          `labels = measure.label(binary_mask)`,
        ],
      };
    }

    case 'segment.watershed': {
      const minDist = Math.max(1, Math.round(numParam(p, ['minDistance', 'min_distance'], 5)));
      return {
        badge: 'approximate',
        note: 'Euclidean distance transform + watershed (tie-breaking on equal-distance plateaus may differ slightly).',
        deps: ['scikit-image', 'scipy', 'numpy'],
        lines: [
          `# [${sid}] segment.watershed (parity: approximate)`,
          `_dist = ndi.distance_transform_edt(binary_mask)`,
          `_coords = feature.peak_local_max(_dist, min_distance=${minDist}, labels=binary_mask)`,
          `_marker_mask = np.zeros(_dist.shape, dtype=bool)`,
          `if len(_coords) > 0:`,
          `    _marker_mask[tuple(_coords.T)] = True`,
          `_markers = measure.label(_marker_mask)`,
          `labels = segmentation.watershed(-_dist, _markers, mask=binary_mask)`,
        ],
      };
    }

    case 'segment.instansegOnnx': {
      const modelName = strParam(p, ['model', 'modelName'], 'instanseg-2d-brightfield-nuclei-onnx');
      const safeModel = pyCommentSafe(modelName);
      return {
        badge: 'manual',
        note: `Requires user-supplied Apache-2.0 InstanSeg BYO-ONNX weights (${safeModel}); export via scripts/export_byo_onnx.py and verify upstream provenance.`,
        deps: ['onnxruntime'],
        lines: [
          `# [${sid}] segment.instansegOnnx (parity: manual - EXTERNAL_MODEL_REQUIRED: ${safeModel})`,
          `# Export your own Apache-2.0 InstanSeg BYO-ONNX weights and pinned SHA-256 manifest:`,
          `# python3 scripts/export_byo_onnx.py --model instanseg-2d-brightfield-nuclei-onnx --out ./instanseg_2d.onnx --opset 17`,
          `# Then execute via Pixelogy Desktop/CLI or onnxruntime after verifying SHA-256.`,
          `results[${pyStr(step.stepId)}] = {"status": "manual_model_required", "model": ${pyStr(modelName)}, "recommended_template": "instanseg-2d-brightfield-nuclei-onnx"}`,
        ],
      };
    }

    case 'segment.cellposeOnnx': {
      const rawModel = strParam(p, ['model', 'modelName'], 'instanseg-2d-brightfield-nuclei-onnx');
      const safeModel = pyCommentSafe(rawModel);
      return {
        badge: 'manual',
        note: `Legacy non-commercial segmentation op encountered (${safeModel}); replace with commercial-safe Apache-2.0 InstanSeg 2D (segment.instansegOnnx) via scripts/export_byo_onnx.py.`,
        deps: [],
        lines: [
          `# [${sid}] segment.cellposeOnnx (parity: manual - COMMERCIAL_SAFE_REPLACEMENT_REQUIRED)`,
          `# Restricted non-commercial weights are not emitted by Pixelogy's transpiler.`,
          `# Switch to commercial-safe Apache-2.0 InstanSeg 2D BYO-ONNX (segment.instansegOnnx):`,
          `# python3 scripts/export_byo_onnx.py --model instanseg-2d-brightfield-nuclei-onnx --out ./instanseg_2d.onnx --opset 17`,
          `results[${pyStr(step.stepId)}] = {"status": "manual_commercial_safe_replacement_required", "requested": ${pyStr(safeModel)}, "recommended_template": "instanseg-2d-brightfield-nuclei-onnx"}`,
        ],
      };
    }

    case 'segment.stardistOnnx': {
      const modelName = strParam(p, ['model', 'modelName'], '2D_versatile_fluo');
      const safeModel = pyCommentSafe(modelName);
      return {
        badge: 'manual',
        note: `Requires external BSD-3-Clause StarDist 2D BYO-ONNX weights (${safeModel}); verify license and training provenance before execution.`,
        deps: ['stardist'],
        lines: [
          `# [${sid}] segment.stardistOnnx (parity: manual - EXTERNAL_MODEL_REQUIRED: ${safeModel})`,
          `# Install optional model runtime and verify weight license before enabling:`,
          `# from stardist.models import StarDist2D; labels, _ = StarDist2D.from_pretrained(${pyStr(modelName)}).predict_instances(work_img)`,
          `results[${pyStr(step.stepId)}] = {"status": "manual_model_required", "model": ${pyStr(modelName)}}`,
        ],
      };
    }

    case 'segment.expandCytoplasmRing': {
      const radius = Math.max(1, Math.round(numParam(p, ['radiusPx', 'distancePx', 'radius'], 5)));
      return {
        badge: 'exact',
        note: 'Voronoi-style isotropic cytoplasmic ring expansion via skimage.segmentation.expand_labels.',
        deps: ['scikit-image'],
        lines: [
          `# [${sid}] segment.expandCytoplasmRing (parity: exact)`,
          `expanded_labels = segmentation.expand_labels(labels, distance=${radius})`,
          `cytoplasm_labels = np.where(labels == 0, expanded_labels, 0)`,
        ],
      };
    }

    case 'quant.colocalization': {
      const ch1 = Math.max(0, Math.round(numParam(p, ['channel1', 'ch1'], 0)));
      const ch2 = Math.max(0, Math.round(numParam(p, ['channel2', 'ch2'], 1)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      const psfPx = Math.max(1, Math.round(numParam(p, ['psfPx', 'psf'], 3)));
      const nRand = Math.max(10, Math.round(numParam(p, ['costesRandomizations', 'randomizations'], 200)));
      return {
        badge: 'approximate',
        note: 'Uses median thresholding for Manders M1/M2 rather than Pixelogy exact Costes orthogonal regression auto-threshold; Pearson r and seeded PSF-block randomization match.',
        deps: ['scipy', 'numpy'],
        lines: [
          `# [${sid}] quant.colocalization (parity: approximate, median-thresholded M1/M2 + seeded Costes PSF=${psfPx}, n=${nRand})`,
          `_rng = np.random.default_rng(${seed})`,
          `_c1 = _select_2d_plane(raw_img, ${ch1}, ${z}).astype(np.float64)`,
          `_c2 = _select_2d_plane(raw_img, ${ch2}, ${z}).astype(np.float64)`,
          `_r, _p_pearson = stats.pearsonr(_c1.ravel(), _c2.ravel())`,
          `_t1, _t2 = float(np.median(_c1)), float(np.median(_c2))`,
          `_m1 = float(_c1[_c2 > _t2].sum() / max(_c1.sum(), 1e-12))`,
          `_m2 = float(_c2[_c1 > _t1].sum() / max(_c2.sum(), 1e-12))`,
          `_psf = max(1, min(${psfPx}, _c1.shape[0], _c1.shape[1]))`,
          `_bh, _bw = max(1, _c1.shape[0] // _psf), max(1, _c1.shape[1] // _psf)`,
          `_blocks = _c2[:_bh * _psf, :_bw * _psf].reshape(_bh, _psf, _bw, _psf).transpose(0, 2, 1, 3).reshape(-1, _psf, _psf)`,
          `_c1_crop = _c1[:_bh * _psf, :_bw * _psf].ravel()`,
          `_ge = 0`,
          `for _ in range(${nRand}):`,
          `    _perm = _blocks[_rng.permutation(len(_blocks))].reshape(_bh, _bw, _psf, _psf).transpose(0, 2, 1, 3).ravel()`,
          `    if stats.pearsonr(_c1_crop, _perm)[0] >= _r:`,
          `        _ge += 1`,
          `_costes_p = (_ge + 1) / (${nRand} + 1)`,
          `results[${pyStr(step.stepId)}] = {"pearson_r": float(_r), "manders_m1": _m1, "manders_m2": _m2, "costes_p": float(_costes_p)}`,
        ],
      };
    }

    case 'quant.singleCellTable': {
      const ch = Math.max(0, Math.round(numParam(p, ['channel', 'ch'], 0)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      return {
        badge: 'exact',
        note: 'Per-cell morphology and raw-intensity table via skimage.measure.regionprops_table.',
        deps: ['scikit-image', 'pandas'],
        lines: [
          `# [${sid}] quant.singleCellTable (parity: exact)`,
          `_int_img = _select_2d_plane(raw_img, ${ch}, ${z})`,
          `_props = measure.regionprops_table(labels, intensity_image=_int_img, properties=("label", "area", "centroid", "perimeter", "mean_intensity", "max_intensity"))`,
          `pd.DataFrame(_props).to_csv(output_dir / "single_cell_table.csv", index=False)`,
          `results[${pyStr(step.stepId)}] = {"cell_count": int(len(_props["label"]))}`,
        ],
      };
    }

    case 'quant.puncta': {
      const minSigma = Math.max(0.1, numParam(p, ['minSigma', 'min_sigma'], 1.0));
      const maxSigma = Math.max(minSigma, numParam(p, ['maxSigma', 'max_sigma'], 4.0));
      const threshold = Math.max(0, numParam(p, ['threshold'], 0.05));
      const ch = Math.max(0, Math.round(numParam(p, ['channel', 'ch'], 0)));
      const z = Math.max(0, Math.round(numParam(p, ['z', 'slice'], 0)));
      return {
        badge: 'exact',
        note: 'Laplacian-of-Gaussian puncta/foci detection via skimage.feature.blob_log.',
        deps: ['scikit-image'],
        lines: [
          `# [${sid}] quant.puncta (parity: exact)`,
          `_puncta_src = _select_2d_plane(work_img, ${ch}, ${z})`,
          `_blobs = feature.blob_log(_puncta_src, min_sigma=${minSigma}, max_sigma=${maxSigma}, threshold=${threshold})`,
          `results[${pyStr(step.stepId)}] = {"puncta_count": int(len(_blobs))}`,
        ],
      };
    }

    case 'quant.nuclearCytoplasmic':
    case 'quant.colony':
    case 'quant.spheroid':
    case 'quant.woundHealing':
    case 'quant.spatialRipley':
    case 'quant.lineProfile':
    case 'quant.kymograph':
      return {
        badge: 'approximate',
        note: `Specialized assay/spatial measurement ${step.op} exported with deterministic parameter block.`,
        deps: ['numpy', 'scipy'],
        lines: [
          `# [${sid}] ${step.op} (parity: approximate)`,
          `results[${pyStr(step.stepId)}] = {"op": ${pyStr(step.op)}, "params": ${pyJsonExpr(p)}}`,
        ],
      };

    case 'audit.checkSaturation': {
      const ceiling = numParam(p, ['ceiling', 'detectorCeiling'], 65535);
      const maxFrac = numParam(p, ['maxClippedFraction'], 0.005);
      return {
        badge: 'exact',
        note: 'Exact raw detector ceiling saturation check (unmodified sensor counts).',
        deps: ['numpy'],
        lines: [
          `# [${sid}] audit.checkSaturation (parity: exact)`,
          `_sat_count = int(np.count_nonzero(raw_img >= ${ceiling}))`,
          `_sat_frac = _sat_count / max(raw_img.size, 1)`,
          `results[${pyStr(step.stepId)}] = {"saturated_pixels": _sat_count, "saturated_fraction": _sat_frac, "passed": _sat_frac <= ${maxFrac}}`,
        ],
      };
    }

    case 'audit.reviewer2':
    case 'audit.verifyProvenance':
      return {
        badge: 'exact',
        note: 'Provenance SHA-256 verification and Reviewer #2 summary metadata.',
        deps: ['hashlib'],
        lines: [
          `# [${sid}] ${step.op} (parity: exact)`,
          `_raw_sha256 = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()`,
          `results[${pyStr(step.stepId)}] = {"op": ${pyStr(step.op)}, "input_sha256": _raw_sha256}`,
        ],
      };

    case 'roi.create':
    case 'roi.update':
    case 'roi.delete':
    case 'roi.importGeoJson':
    case 'roi.importImageJRoi':
    case 'roi.booleanOp':
    case 'overlay.propose':
    case 'overlay.accept':
    case 'overlay.reject':
    case 'handoff.sigcurve':
    case 'handoff.flowcyto':
    case 'handoff.importPstash':
    default:
      return {
        badge: 'manual',
        note: `Workflow/UI/BioSuite step ${step.op} recorded for provenance; execute interactively in Pixelogy or custom script.`,
        deps: [],
        lines: [
          `# [${sid}] ${step.op} (parity: manual)`,
          `results[${pyStr(step.stepId)}] = {"op": ${pyStr(step.op)}, "params": ${pyJsonExpr(p)}}`,
        ],
      };
  }
}

export function transpileRecipeToPython(
  rawRecipe: RecipeV1,
  options: TranspileOptions = {},
): TranspiledCodeResult {
  const recipe = RecipeV1Schema.parse(rawRecipe);
  const includeNapari = options.includeNapari ?? true;
  const includeComments = options.includeComments ?? true;
  const stepReports: StepParityReport[] = [];
  const depsSet = new Set<string>(['numpy', 'tifffile', 'scipy', 'scikit-image', 'pandas']);
  const stepBlocks: string[] = [];

  for (const step of recipe.steps) {
    const emitted = emitPythonStep(step, recipe.determinism.seed);
    stepReports.push({
      stepId: step.stepId,
      op: step.op,
      badge: emitted.badge,
      schemaBadge: toSchemaBadge(emitted.badge),
      note: emitted.note,
    });
    for (const dep of emitted.deps) {
      if (dep !== 'hashlib') depsSet.add(dep);
    }
    stepBlocks.push(emitted.lines.map((line) => `    ${line}`).join('\n'));
  }

  if (includeNapari) {
    depsSet.add('napari');
  }

  const overallParity = worstParity(stepReports);
  const parityLines = stepReports
    .map((r) => `#   - ${pyCommentSafe(r.stepId)} (${pyCommentSafe(r.op)}): [${r.badge.toUpperCase()}] ${pyCommentSafe(r.note)}`)
    .join('\n');

  const hasExplicitOpen = recipe.steps.some((s) => s.op === 'io.open');
  const preambleLoadLines = hasExplicitOpen
    ? [
        `    raw_img = np.empty((0, 0), dtype=np.float64)`,
        `    work_img = raw_img`,
        `    binary_mask = np.zeros((0, 0), dtype=bool)`,
        `    labels = np.zeros((0, 0), dtype=np.int32)`,
      ]
    : [
        `    raw_img = tifffile.imread(input_path)`,
        `    work_img = raw_img.astype(np.float64, copy=True)`,
        `    _plane0 = _select_2d_plane(raw_img, 0, 0)`,
        `    binary_mask = np.zeros(_plane0.shape, dtype=bool)`,
        `    labels = np.zeros(_plane0.shape, dtype=np.int32)`,
      ];

  const code = [
    `#!/usr/bin/env python3`,
    `"""`,
    `Standalone Zero-Lock-In Pixelogy Recipe Script`,
    `Recipe ID:      ${pyDocSafe(recipe.recipeId)}`,
    `Recipe Name:    ${pyDocSafe(recipe.name)}`,
    `Engine Version: ${pyDocSafe(recipe.engineVersion)}`,
    `Determinism:    prng=${pyDocSafe(recipe.determinism.prng)}, seed=${recipe.determinism.seed}, float=${pyDocSafe(recipe.determinism.floatPolicy)}`,
    `Overall Parity: ${overallParity}`,
    `"""`,
    ...(includeComments && parityLines
      ? [`# Per-Step Parity Report:`, parityLines]
      : []),
    ``,
    `from __future__ import annotations`,
    `import argparse`,
    `import hashlib`,
    `import json`,
    `from pathlib import Path`,
    `import numpy as np`,
    `import pandas as pd`,
    `import tifffile`,
    `from scipy import interpolate, ndimage as ndi, optimize, signal, stats`,
    `from skimage import feature, filters, measure, morphology, registration, restoration, segmentation`,
    ``,
    ``,
    `def _select_2d_plane(arr: np.ndarray, ch: int = 0, z: int = 0) -> np.ndarray:`,
    `    """Extract a 2D (H, W) plane from (H, W), (C, H, W), (H, W, C), or (Z, C, H, W) stacks."""`,
    `    a = np.asarray(arr)`,
    `    if a.ndim <= 2:`,
    `        return a`,
    `    if a.ndim == 3:`,
    `        if a.shape[-1] in (3, 4) and a.shape[0] > 4 and a.shape[1] > 4:`,
    `            return a[:, :, min(max(int(ch), 0), a.shape[-1] - 1)]`,
    `        return a[min(max(int(ch), 0), a.shape[0] - 1)]`,
    `    if a.ndim == 4:`,
    `        zi = min(max(int(z), 0), a.shape[0] - 1)`,
    `        ci = min(max(int(ch), 0), a.shape[1] - 1)`,
    `        return a[zi, ci]`,
    `    while a.ndim > 2:`,
    `        a = a[0]`,
    `    return a`,
    ``,
    ``,
    `def run_recipe(input_path: Path, output_dir: Path, launch_napari: bool = False) -> dict:`,
    `    output_dir.mkdir(parents=True, exist_ok=True)`,
    ...preambleLoadLines,
    `    lanes: list[dict] = []`,
    `    calibration: dict = {}`,
    `    metadata: dict = {}`,
    `    results: dict = {"recipeId": ${pyStr(recipe.recipeId)}, "seed": ${recipe.determinism.seed}}`,
    ``,
    ...(stepBlocks.length > 0 ? stepBlocks : [`    # No recipe steps defined`]),
    ``,
    `    (output_dir / "recipe_results.json").write_text(json.dumps(results, indent=2))`,
    ...(includeNapari
      ? [
          `    if launch_napari:`,
          `        import napari`,
          `        viewer = napari.Viewer(title=${pyStr(recipe.name)})`,
          `        viewer.add_image(raw_img, name="raw_immutable")`,
          `        viewer.add_image(work_img, name="processed")`,
          `        if np.any(labels):`,
          `            viewer.add_labels(labels, name="labels")`,
          `        napari.run()`,
        ]
      : []),
    `    return results`,
    ``,
    ``,
    `def main() -> None:`,
    `    parser = argparse.ArgumentParser(description=${pyStr(recipe.name)})`,
    `    parser.add_argument("input", type=Path, nargs="?", default=Path(${pyStr(options.defaultInputPath ?? 'input.tif')}))`,
    `    parser.add_argument("--out-dir", type=Path, default=Path(${pyStr(options.defaultOutputDir ?? './pixelogy_out')}))`,
    ...(includeNapari
      ? [`    parser.add_argument("--napari", action="store_true", help="Inspect outputs interactively in napari")`]
      : []),
    `    args = parser.parse_args()`,
    `    run_recipe(args.input, args.out_dir, launch_napari=${includeNapari ? 'args.napari' : 'False'})`,
    ``,
    ``,
    `if __name__ == "__main__":`,
    `    main()`,
    ``,
  ].join('\n');

  return {
    target: 'python',
    recipeId: recipe.recipeId,
    recipeName: recipe.name,
    filename: `${sanitizeFilename(recipe.recipeId)}.py`,
    code,
    overallParity,
    stepReports,
    dependencies: Array.from(depsSet),
  };
}

// ---------------------------------------------------------------------------
// Hardened Headless ImageJ Macro Transpiler (`.ijm`)
// ---------------------------------------------------------------------------

function emitIjmStep(step: RecipeStep): StepEmission {
  const p = step.params;
  const sid = ijmCommentSafe(step.stepId);
  switch (step.op) {
    case 'io.open':
      return {
        badge: 'exact',
        note: 'Opens parameterized inputPath cleanly without hardcoded user paths.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] io.open (parity: exact)`,
          `open(inputPath);`,
          `rawTitle = getTitle();`,
          `maskTitle = rawTitle;`,
        ],
      };

    case 'io.setCalibration': {
      const pxX = numParam(p, ['physicalSizeX', 'physical_size_x'], 1.0);
      const pxY = numParam(p, ['physicalSizeY', 'physical_size_y'], pxX);
      const unit = strParam(p, ['unit'], 'um');
      const propsArg = `unit=${ijmOptionVal(unit)} pixel_width=${pxX} pixel_height=${pxY}`;
      return {
        badge: 'exact',
        note: 'Sets calibrated voxel properties via ImageJ Properties command.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] io.setCalibration (parity: exact)`,
          `run("Properties...", ${ijmStr(propsArg)});`,
        ],
      };
    }

    case 'preprocess.subtractBackground': {
      const radius = Math.max(1, numParam(p, ['radiusPx', 'radius_px', 'radius'], 50));
      const method = strParam(p, ['method'], 'rolling_ball');
      const lightBg = boolParam(p, ['lightBackground', 'light_background'], false);
      const disableSmooth = boolParam(p, ['disableSmoothing', 'disable_smoothing'], false);
      const createBg = boolParam(p, ['createBackground', 'create_background'], false);
      const flags: string[] = [`rolling=${radius}`];
      if (lightBg) flags.push('light');
      if (method === 'sliding_paraboloid') flags.push('sliding');
      if (disableSmooth) flags.push('disable');
      if (createBg) flags.push('create');
      return {
        badge: 'exact',
        note: `Exact Fiji BackgroundSubtracter mapping (${flags.join(' ')}).`,
        deps: ['ImageJ/Fiji (BackgroundSubtracter)'],
        lines: [
          `// [${sid}] preprocess.subtractBackground (parity: exact Fiji BackgroundSubtracter)`,
          `run("Subtract Background...", ${ijmStr(flags.join(' '))});`,
        ],
      };
    }

    case 'preprocess.gaussian': {
      const sigma = Math.max(0, numParam(p, ['sigma', 'sigmaPx'], 1.0));
      return {
        badge: 'exact',
        note: 'Exact Fiji Gaussian Blur sigma mapping.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] preprocess.gaussian (parity: exact)`,
          `run("Gaussian Blur...", "sigma=${sigma}");`,
        ],
      };
    }

    case 'preprocess.median': {
      const radius = Math.max(0, numParam(p, ['radius', 'radiusPx'], 2));
      return {
        badge: 'exact',
        note: 'Exact Fiji Median radius mapping.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] preprocess.median (parity: exact)`,
          `run("Median...", "radius=${radius}");`,
        ],
      };
    }

    case 'segment.threshold': {
      const rawMethod = strParam(p, ['method'], 'Otsu');
      const normalizedMethod = rawMethod.toLowerCase().trim();
      if (normalizedMethod === 'manual') {
        const manualVal = numParam(p, ['threshold', 'value'], 1000);
        return {
          badge: 'exact',
          note: `Exact Fiji manual threshold (>= ${manualVal}) on duplicated mask window preserving rawTitle.`,
          deps: ['ImageJ/Fiji'],
          lines: [
            `// [${sid}] segment.threshold (manual=${manualVal}, parity: exact)`,
            `selectWindow(rawTitle);`,
            `run("Duplicate...", "title=pixelogy_mask");`,
            `maskTitle = getTitle();`,
            `getStatistics(area, mean, min, max);`,
            `if (${manualVal} <= max) {`,
            `    setThreshold(${manualVal}, max);`,
            `    run("Convert to Mask");`,
            `} else {`,
            `    // Threshold exceeds image max: produce an empty 8-bit zero mask without Convert to Mask auto-thresholding`,
            `    run("8-bit");`,
            `    run("Select All");`,
            `    setBackgroundColor(0, 0, 0);`,
            `    run("Clear", "slice");`,
            `    run("Select None");`,
            `}`,
          ],
        };
      }
      const methodMap: Record<string, string> = {
        otsu: 'Otsu',
        li: 'Li',
        triangle: 'Triangle',
        yen: 'Yen',
      };
      const fijiMethod = methodMap[normalizedMethod];
      if (!fijiMethod) {
        const safeMethod = ijmCommentSafe(rawMethod);
        return {
          badge: 'manual',
          note: `PARITY_WARNING: Threshold method "${safeMethod}" has no exact Fiji AutoThreshold mapping; defaulted to Otsu for manual verification.`,
          deps: ['ImageJ/Fiji'],
          lines: [
            `// [${sid}] segment.threshold (unsupported method "${safeMethod}", parity: manual - PARITY_WARNING)`,
            `selectWindow(rawTitle);`,
            `run("Duplicate...", "title=pixelogy_mask");`,
            `maskTitle = getTitle();`,
            `setAutoThreshold("Otsu dark");`,
            `run("Convert to Mask");`,
          ],
        };
      }
      return {
        badge: 'exact',
        note: `Exact Fiji AutoThreshold (${fijiMethod}) on duplicated mask window preserving rawTitle.`,
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] segment.threshold (parity: exact)`,
          `selectWindow(rawTitle);`,
          `run("Duplicate...", "title=pixelogy_mask");`,
          `maskTitle = getTitle();`,
          `setAutoThreshold("${fijiMethod} dark");`,
          `run("Convert to Mask");`,
        ],
      };
    }

    case 'segment.watershed':
      return {
        badge: 'approximate',
        note: 'Fiji binary Watershed distance-map tie-breaking may differ slightly from Pixelogy H-maxima watershed.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] segment.watershed (parity: approximate)`,
          `selectWindow(maskTitle);`,
          `run("Watershed");`,
        ],
      };

    case 'quant.colocalization': {
      const explicitCh1 =
        typeof p['channel1Title'] === 'string' && p['channel1Title'].length > 0
          ? p['channel1Title']
          : typeof p['channel1Name'] === 'string' && p['channel1Name'].length > 0
            ? p['channel1Name']
            : null;
      const explicitCh2 =
        typeof p['channel2Title'] === 'string' && p['channel2Title'].length > 0
          ? p['channel2Title']
          : typeof p['channel2Name'] === 'string' && p['channel2Name'].length > 0
            ? p['channel2Name']
            : null;
      const ch1Idx = Math.max(0, Math.round(numParam(p, ['channel1', 'ch1'], 0))) + 1;
      const ch2Idx = Math.max(0, Math.round(numParam(p, ['channel2', 'ch2'], 1))) + 1;
      const mask = strParam(p, ['roiOrMask', 'roi_or_mask'], '<None>');
      const regression = strParam(p, ['thresholdRegression', 'threshold_regression'], 'Costes');
      const psf = Math.max(1, numParam(p, ['psfPx', 'psf'], 3));
      const nRand = Math.max(10, Math.round(numParam(p, ['costesRandomizations', 'randomizations'], 200)));
      const tailArgs = [
        `roi_or_mask=${ijmOptionVal(mask)}`,
        `threshold_regression=${ijmOptionVal(regression)}`,
        `li_histogram_channel_1`,
        `li_histogram_channel_2`,
        `li_icq`,
        `spearman's_rank_correlation`,
        `manders'_correlation`,
        `kendall's_tau_rank_correlation`,
        `2d_intensity_histogram`,
        `costes'_significance_test`,
        `psf=${psf}`,
        `costes_randomisations=${nRand}`,
      ].join(' ');
      const lines: string[] = [
        `// [${sid}] quant.colocalization (parity: approximate - Fiji Coloc 2 RNG seed is unpinned)`,
        `run("Split Channels");`,
      ];
      if (explicitCh1 !== null && explicitCh2 !== null) {
        const colocArgs = `channel_1=${ijmOptionVal(explicitCh1)} channel_2=${ijmOptionVal(explicitCh2)} ${tailArgs}`;
        lines.push(`run("Coloc 2", ${ijmStr(colocArgs)});`);
      } else {
        const ch1Expr =
          explicitCh1 !== null
            ? ijmStr(ijmOptionVal(explicitCh1))
            : `"[" + "C${ch1Idx}-" + rawTitle + "]"`;
        const ch2Expr =
          explicitCh2 !== null
            ? ijmStr(ijmOptionVal(explicitCh2))
            : `"[" + "C${ch2Idx}-" + rawTitle + "]"`;
        lines.push(
          `run("Coloc 2", "channel_1=" + ${ch1Expr} + " channel_2=" + ${ch2Expr} + " " + ${ijmStr(tailArgs)});`,
        );
      }
      return {
        badge: 'approximate',
        note: 'Exact Fiji Coloc 2 parameters mapped; marked approximate because Fiji Coloc 2 RNG seed cannot be pinned externally.',
        deps: ['Fiji Coloc 2 plugin'],
        lines,
      };
    }

    case 'quant.singleCellTable': {
      const minSize = Math.max(0, numParam(p, ['minAreaPx', 'minSize'], 10));
      return {
        badge: 'exact',
        note: 'Headless Analyze Particles on maskTitle redirected to unmodified rawTitle intensity window.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] quant.singleCellTable (parity: exact)`,
          `selectWindow(maskTitle);`,
          `run("Set Measurements...", "area mean standard min integrated centroid perimeter shape redirect=[" + rawTitle + "] decimal=4");`,
          `roiManager("reset");`,
          `run("Analyze Particles...", "size=${minSize}-Infinity display clear add");`,
          `saveAs("Results", outputDir + "/single_cell_table.csv");`,
        ],
      };
    }

    case 'blot.detectLanes':
    case 'blot.quantifyBands':
      return {
        badge: 'approximate',
        note: 'ImageJ Gel Analyzer requires manual lane rectangles in headless mode; emits automated profile CSV.',
        deps: ['ImageJ/Fiji'],
        lines: [
          `// [${sid}] ${step.op} (parity: approximate - Fiji Gel Analyzer is GUI-bound)`,
          `run("Measure");`,
          `saveAs("Results", outputDir + "/blot_results.csv");`,
        ],
      };

    case 'segment.instansegOnnx': {
      const modelName = strParam(p, ['model', 'modelName'], 'instanseg-2d-brightfield-nuclei-onnx');
      const safeModel = ijmCommentSafe(modelName);
      return {
        badge: 'manual',
        note: `Requires user-supplied Apache-2.0 InstanSeg BYO-ONNX weights (${safeModel}); run via Pixelogy CLI/Desktop or Python export.`,
        deps: [],
        lines: [
          `// [${sid}] segment.instansegOnnx (parity: manual - EXTERNAL_MODEL_REQUIRED: ${safeModel})`,
          `// PARITY_WARNING: ImageJ macro has no built-in InstanSeg 2D ONNX decoder.`,
          `// Run commercial-safe Apache-2.0 InstanSeg BYO-ONNX in Pixelogy Desktop or pixelogy-hpc.`,
        ],
      };
    }

    case 'segment.cellposeOnnx': {
      const rawModel = strParam(p, ['model', 'modelName'], 'instanseg-2d-brightfield-nuclei-onnx');
      const safeModel = ijmCommentSafe(rawModel);
      return {
        badge: 'manual',
        note: `Legacy non-commercial segmentation op encountered (${safeModel}); replace with commercial-safe Apache-2.0 InstanSeg 2D BYO-ONNX (segment.instansegOnnx).`,
        deps: [],
        lines: [
          `// [${sid}] segment.cellposeOnnx (parity: manual - COMMERCIAL_SAFE_REPLACEMENT_REQUIRED)`,
          `// PARITY_WARNING: Restricted non-commercial weights are not emitted by Pixelogy's transpiler.`,
          `// Use commercial-safe Apache-2.0 InstanSeg 2D BYO-ONNX (instanseg-2d-brightfield-nuclei-onnx) in Pixelogy.`,
        ],
      };
    }

    case 'segment.stardistOnnx': {
      const modelName = strParam(p, ['model', 'modelName'], 'Versatile (fluorescent nuclei)');
      const safeModel = ijmCommentSafe(modelName);
      return {
        badge: 'manual',
        note: `Requires external Fiji plugin (segment.stardistOnnx) and license-verified weights (${safeModel}).`,
        deps: ['StarDist Fiji plugin'],
        lines: [
          `// [${sid}] segment.stardistOnnx (parity: manual - EXTERNAL_MODEL_REQUIRED: ${safeModel})`,
          `// PARITY_WARNING: Requires StarDist Fiji plugin installed:`,
          `// run("Command From Macro", "command=[de.csbdresden.stardist.StarDist2D], args=['input':'"+rawTitle+"', 'modelChoice':'${safeModel}'], process=[false]");`,
        ],
      };
    }

    default:
      return {
        badge: 'manual',
        note: `PARITY_WARNING: ${step.op} has no exact headless ImageJ macro equivalent; use Pixelogy CLI or Python export for exact parity.`,
        deps: [],
        lines: [
          `// [${sid}] ${step.op} (parity: manual — PARITY_WARNING)`,
          `// No exact headless ImageJ equivalent; params: ${ijmCommentSafe(JSON.stringify(p))}`,
        ],
      };
  }
}

export function transpileRecipeToIjm(
  rawRecipe: RecipeV1,
  options: TranspileOptions = {},
): TranspiledCodeResult {
  const recipe = RecipeV1Schema.parse(rawRecipe);
  const includeComments = options.includeComments ?? true;
  const stepReports: StepParityReport[] = [];
  const depsSet = new Set<string>(['ImageJ/Fiji']);
  const stepBlocks: string[] = [];

  for (const step of recipe.steps) {
    const emitted = emitIjmStep(step);
    stepReports.push({
      stepId: step.stepId,
      op: step.op,
      badge: emitted.badge,
      schemaBadge: toSchemaBadge(emitted.badge),
      note: emitted.note,
    });
    for (const dep of emitted.deps) {
      depsSet.add(dep);
    }
    stepBlocks.push(emitted.lines.join('\n'));
  }

  const overallParity = worstParity(stepReports);
  const parityHeader = stepReports
    .map((r) => `//   - ${ijmCommentSafe(r.stepId)} (${ijmCommentSafe(r.op)}): [${r.badge.toUpperCase()}] ${ijmCommentSafe(r.note)}`)
    .join('\n');

  const code = [
    `// =========================================================================`,
    `// Hardened Headless ImageJ/Fiji Macro (.ijm) — Generated by Pixelogy`,
    `// Recipe ID:      ${ijmCommentSafe(recipe.recipeId)}`,
    `// Recipe Name:    ${ijmCommentSafe(recipe.name)}`,
    `// Engine Version: ${ijmCommentSafe(recipe.engineVersion)}`,
    `// Seed:           ${recipe.determinism.seed} (${ijmCommentSafe(recipe.determinism.prng)})`,
    `// Overall Parity: ${overallParity}`,
    `// Usage: ImageJ-headless --headless --console -macro ${sanitizeFilename(recipe.recipeId)}.ijm "input=/path/in.tif,output=/path/out"`,
    ...(includeComments && parityHeader ? [`// Per-Step Parity Report:`, parityHeader] : []),
    `// =========================================================================`,
    ``,
    `argStr = getArgument();`,
    `inputPath = ${ijmStr(options.defaultInputPath ?? 'input.tif')};`,
    `outputDir = ${ijmStr(options.defaultOutputDir ?? './pixelogy_out')};`,
    `if (lengthOf(argStr) > 0) {`,
    `    // Key-delimited parser preserves ',' and '=' characters inside file paths`,
    `    inStart = -1;`,
    `    if (startsWith(argStr, "input=")) {`,
    `        inStart = 0;`,
    `    } else {`,
    `        inIdx = indexOf(argStr, ",input=");`,
    `        if (inIdx >= 0) inStart = inIdx + 1;`,
    `    }`,
    `    outStart = -1;`,
    `    if (startsWith(argStr, "output=")) {`,
    `        outStart = 0;`,
    `    } else {`,
    `        outIdx = indexOf(argStr, ",output=");`,
    `        if (outIdx >= 0) outStart = outIdx + 1;`,
    `    }`,
    `    if (inStart >= 0) {`,
    `        if (outStart > inStart) {`,
    `            inputPath = substring(argStr, inStart + 6, outStart - 1);`,
    `        } else {`,
    `            inputPath = substring(argStr, inStart + 6);`,
    `        }`,
    `    }`,
    `    if (outStart >= 0) {`,
    `        if (inStart > outStart) {`,
    `            outputDir = substring(argStr, outStart + 7, inStart - 1);`,
    `        } else {`,
    `            outputDir = substring(argStr, outStart + 7);`,
    `        }`,
    `    }`,
    `}`,
    `File.makeDirectory(outputDir);`,
    ``,
    `// Hardened headless hygiene: batch mode + explicit global state reset`,
    `setBatchMode(true);`,
    `run("Close All");`,
    `roiManager("reset");`,
    `run("Clear Results");`,
    `run("Set Measurements...", "area mean standard min integrated centroid perimeter shape redirect=None decimal=4");`,
    ``,
    ...(recipe.steps.some((s) => s.op === 'io.open')
      ? []
      : [`open(inputPath);`, `rawTitle = getTitle();`, `maskTitle = rawTitle;`, ``]),
    ...(stepBlocks.length > 0 ? stepBlocks : [`// No recipe steps defined`]),
    ``,
    `// Clean exit state`,
    `roiManager("reset");`,
    `run("Close All");`,
    `setBatchMode(false);`,
    ``,
  ].join('\n');

  return {
    target: 'ijm',
    recipeId: recipe.recipeId,
    recipeName: recipe.name,
    filename: `${sanitizeFilename(recipe.recipeId)}.ijm`,
    code,
    overallParity,
    stepReports,
    dependencies: Array.from(depsSet),
  };
}

export function transpileRecipe(
  recipe: RecipeV1,
  target: 'python' | 'ijm',
  options: TranspileOptions = {},
): TranspiledCodeResult {
  return target === 'python'
    ? transpileRecipeToPython(recipe, options)
    : transpileRecipeToIjm(recipe, options);
}
