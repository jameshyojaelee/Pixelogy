/**
 * Dedicated TypeScript WASM bridge for Wave V2-3 Track 3A:
 * - Local Proofig/ImageTwin-Style Cross-Panel, Cross-Folder & Intra-Panel
 *   Manuscript Integrity Scanner (8-dihedral 2D-DCT pHash + dHash + exact NCC)
 * - 1D Vertical & Horizontal Western Blot / Gel Splice-Seam Detector
 */

import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

export type DihedralTransform =
  | 'identity'
  | 'rot90'
  | 'rot180'
  | 'rot270'
  | 'flip_h'
  | 'flip_v'
  | 'flip_h_rot90'
  | 'flip_v_rot90';

export type MatchKind =
  | 'exact_duplicate'
  | 'transformed_duplicate'
  | 'partial_crop_overlap'
  | 'intra_panel_clone';

export type MatchSeverity = 'medium' | 'high' | 'critical';

export type SeamOrientation = 'vertical' | 'horizontal';

export interface BBox2D {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ManuscriptPanelInput {
  panel_id: string;
  folder_group?: string | null;
  inset_parent_id?: string | null;
  check_splice_seams?: boolean;
  width: number;
  height: number;
  pixels: Float64Array | TypedPixelArray | number[];
}

export interface SpliceSeamParams {
  min_z_score?: number;
  min_bg_step_sigma?: number;
  min_coherence?: number;
  border_margin_px?: number;
  strip_width_px?: number;
  nms_radius_px?: number;
  detect_vertical?: boolean;
  detect_horizontal?: boolean;
}

export interface ManuscriptScanParams {
  tile_sizes?: number[];
  stride_px?: number | null;
  min_ncc?: number;
  min_detrended_ncc?: number;
  min_high_pass_ncc?: number;
  max_phash_hamming?: number;
  max_dhash_hamming?: number;
  min_tile_std?: number;
  min_texture_ratio?: number;
  min_match_size_px?: number;
  detect_intra_panel?: boolean;
  detect_splice_seams?: boolean;
  splice_params?: SpliceSeamParams;
  known_inset_links?: Array<[string, string]>;
}

export interface ManuscriptMatch {
  source_panel_id: string;
  source_bbox: BBox2D;
  target_panel_id: string;
  target_bbox: BBox2D;
  transform: DihedralTransform;
  kind: MatchKind;
  is_cross_folder: boolean;
  ncc: number;
  detrended_ncc: number;
  high_pass_ncc: number;
  phash_hamming: number;
  dhash_hamming: number;
  confidence: number;
  severity: MatchSeverity;
}

export interface SpliceSeamFinding {
  panel_id: string;
  orientation: SeamOrientation;
  coordinate: number;
  z_score: number;
  bg_step_sigma: number;
  mad_ratio: number;
  coherence: number;
  confidence: number;
  severity: MatchSeverity;
  bbox: BBox2D;
}

export interface ManuscriptScanSummary {
  panel_count: number;
  total_tiles_indexed: number;
  uniform_tiles_filtered: number;
  excluded_inset_pairs: number;
  total_matches: number;
  cross_panel_matches: number;
  cross_folder_matches: number;
  intra_panel_matches: number;
  total_splice_seams: number;
  vertical_splice_seams: number;
  horizontal_splice_seams: number;
  critical_count: number;
  high_count: number;
  medium_count: number;
  clean: boolean;
}

export interface ManuscriptScanReport {
  scanner_version: string;
  summary: ManuscriptScanSummary;
  matches: ManuscriptMatch[];
  splice_seams: SpliceSeamFinding[];
  provenance_sha256: string;
}

export interface TransformedPanelResult {
  width: number;
  height: number;
  pixels: Float64Array;
}

interface WasmTransformedPanelHandle {
  width(): number;
  height(): number;
  pixels_f64(): Float64Array;
  free(): void;
}

interface V2IntegrityWasmModule {
  scan_manuscript_panels_wasm(
    flat_pixels: Float64Array,
    panels_meta_json: string,
    params_json?: string,
  ): string;
  detect_blot_splice_seams_wasm(
    pixels: Float64Array,
    width: number,
    height: number,
    panel_id: string,
    params_json?: string,
  ): string;
  apply_dihedral_transform_wasm(
    pixels: Float64Array,
    width: number,
    height: number,
    transform_name: string,
  ): WasmTransformedPanelHandle;
}

let cachedIntegrityMod: V2IntegrityWasmModule | null = null;

async function ensureV2IntegrityWasm(): Promise<V2IntegrityWasmModule> {
  await initPixelogyWasm();
  if (!cachedIntegrityMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedIntegrityMod = (await import(
      /* @vite-ignore */ wasmJsPath
    )) as unknown as V2IntegrityWasmModule;
  }
  return cachedIntegrityMod;
}

function toFloat64Array(input: Float64Array | TypedPixelArray | number[]): Float64Array {
  if (input instanceof Float64Array) {
    return input;
  }
  const out = new Float64Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

/**
 * Run the local multi-panel / cross-folder / intra-panel manuscript integrity scanner
 * plus optional blot-splice seam detector in deterministic Rust WASM.
 */
export async function scanManuscriptPanelsWasm(
  panels: ManuscriptPanelInput[],
  params?: ManuscriptScanParams,
): Promise<ManuscriptScanReport> {
  const mod = await ensureV2IntegrityWasm();

  let totalLen = 0;
  const converted: Float64Array[] = [];
  const metas = panels.map((p) => {
    const arr = toFloat64Array(p.pixels);
    converted.push(arr);
    totalLen += arr.length;
    return {
      panel_id: p.panel_id,
      folder_group: p.folder_group ?? null,
      inset_parent_id: p.inset_parent_id ?? null,
      check_splice_seams: p.check_splice_seams ?? true,
      width: p.width,
      height: p.height,
    };
  });

  const flat = new Float64Array(totalLen);
  let offset = 0;
  for (const arr of converted) {
    flat.set(arr, offset);
    offset += arr.length;
  }

  const raw = mod.scan_manuscript_panels_wasm(
    flat,
    JSON.stringify(metas),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as ManuscriptScanReport;
}

/**
 * Run the 1D vertical & horizontal Western blot / gel splice-seam detector on a single panel.
 */
export async function detectBlotSpliceSeamsWasm(
  pixels: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  panelId = 'panel',
  params?: SpliceSeamParams,
): Promise<SpliceSeamFinding[]> {
  const mod = await ensureV2IntegrityWasm();
  const raw = mod.detect_blot_splice_seams_wasm(
    toFloat64Array(pixels),
    width,
    height,
    panelId,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as SpliceSeamFinding[];
}

/**
 * Apply one of the 8 dihedral transforms to a 2D image plane in deterministic Rust WASM.
 */
export async function applyDihedralTransformWasm(
  pixels: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  transform: DihedralTransform,
): Promise<TransformedPanelResult> {
  const mod = await ensureV2IntegrityWasm();
  const handle = mod.apply_dihedral_transform_wasm(
    toFloat64Array(pixels),
    width,
    height,
    transform,
  );
  try {
    return {
      width: handle.width(),
      height: handle.height(),
      pixels: handle.pixels_f64(),
    };
  } finally {
    handle.free();
  }
}
