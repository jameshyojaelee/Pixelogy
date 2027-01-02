use crate::embedding::{decoded_image_to_grayscale, resize_bilinear_f64};
use crate::error::VaultError;
use crate::indexer::VaultIndex;
use crate::phash::{
    dihedral_lowfreq24, dihedral_phash64, extract_multiscale_tile_fingerprints,
    DEFAULT_PHASH_SCALES,
};
use pixelogy_codecs::decode_path;
use pixelogy_codecs::types::DecodedImage;
use pixelogy_engine::manuscript_scanner::{
    scan_manuscript_panels, BBox2D, DihedralTransform, ManuscriptPanelInput, ManuscriptScanParams,
    MatchKind, MatchSeverity,
};
use pixelogy_engine::provenance::bytes_to_hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A draft manuscript figure/panel to screen against the entire historical lab vault.
#[derive(Debug, Clone)]
pub struct DraftFigureInput {
    pub panel_id: String,
    pub source_path: Option<PathBuf>,
    pub width: usize,
    pub height: usize,
    pub grayscale: Vec<f64>,
    pub file_sha256: Option<String>,
}

impl DraftFigureInput {
    /// Load and decode a draft figure directly from disk.
    pub fn from_path(panel_id: impl Into<String>, path: &Path) -> Result<Self, VaultError> {
        let decoded = decode_path(path)?;
        let file_sha256 = fs::read(path)
            .ok()
            .map(|b| bytes_to_hex(Sha256::digest(&b).as_slice()));
        let (grayscale, width, height) = decoded_image_to_grayscale(&decoded);
        Ok(Self {
            panel_id: panel_id.into(),
            source_path: Some(path.to_path_buf()),
            width,
            height,
            grayscale,
            file_sha256,
        })
    }

    /// Construct a draft figure from an already-decoded `DecodedImage`.
    pub fn from_decoded_image(panel_id: impl Into<String>, image: &DecodedImage) -> Self {
        let (grayscale, width, height) = decoded_image_to_grayscale(image);
        Self {
            panel_id: panel_id.into(),
            source_path: None,
            width,
            height,
            grayscale,
            file_sha256: None,
        }
    }

    /// Construct a draft figure from an explicit grayscale `f64` image buffer.
    pub fn from_grayscale(
        panel_id: impl Into<String>,
        width: usize,
        height: usize,
        grayscale: Vec<f64>,
    ) -> Result<Self, VaultError> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| VaultError::InvalidInput("Draft dimensions overflow".to_string()))?;
        if width == 0 || height == 0 || grayscale.len() != expected {
            return Err(VaultError::InvalidInput(format!(
                "Draft grayscale buffer length {} does not match {width}x{height}",
                grayscale.len()
            )));
        }
        Ok(Self {
            panel_id: panel_id.into(),
            source_path: None,
            width,
            height,
            grayscale,
            file_sha256: None,
        })
    }
}

/// Configuration for `VaultIndex::check_draft_against_vault`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicationGuardOptions {
    /// Stage-1 64-bit DCT pHash Hamming ceiling for candidate shortlisting.
    pub max_phash_hamming: u32,
    /// Stage-1 24-bit low-frequency DCT sub-hash Hamming ceiling (shift-tolerant for arbitrary crops).
    pub max_lowfreq24_hamming: u32,
    /// Maximum shortlisted vault candidates sent to Stage-2 pixel-exact NCC verification per draft.
    pub max_candidates_per_draft: usize,
    /// Stage-2 strict Normalized Cross-Correlation threshold (default `0.92`).
    pub min_ncc: f64,
    /// Stage-2 planar-detrended NCC threshold (default `0.84`).
    pub min_detrended_ncc: f64,
    /// Stage-2 high-pass structural NCC threshold (default `0.55`).
    pub min_high_pass_ncc: f64,
    /// Minimum verified overlapping match side in pixels (default `20`).
    pub min_match_size_px: usize,
    /// Vault entry IDs to explicitly exclude (e.g., authorized source file for a known panel).
    pub exclude_entry_ids: Vec<String>,
}

impl Default for DuplicationGuardOptions {
    fn default() -> Self {
        Self {
            max_phash_hamming: 18,
            max_lowfreq24_hamming: 6,
            max_candidates_per_draft: 32,
            min_ncc: 0.92,
            min_detrended_ncc: 0.84,
            min_high_pass_ncc: 0.55,
            min_match_size_px: 20,
            exclude_entry_ids: Vec::new(),
        }
    }
}

/// Verified cross-experiment / cross-paper reuse finding between a draft figure and a vault asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultDuplicationFinding {
    pub draft_panel_id: String,
    pub draft_bbox: BBox2D,
    pub vault_entry_id: String,
    pub vault_relative_path: String,
    pub vault_folder_group: String,
    pub vault_bbox: BBox2D,
    /// Dihedral transform taking the vault region to the draft region.
    pub transform: DihedralTransform,
    pub kind: MatchKind,
    pub ncc: f64,
    pub detrended_ncc: f64,
    pub high_pass_ncc: f64,
    pub phash_hamming: u32,
    pub confidence: f64,
    pub severity: MatchSeverity,
    pub exact_file_hash_match: bool,
}

/// Complete report returned by `VaultIndex::check_draft_against_vault`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicationGuardReport {
    pub draft_figure_count: usize,
    pub vault_entries_screened: usize,
    pub candidates_verified: usize,
    pub elapsed_ms: f64,
    pub clean: bool,
    pub findings: Vec<VaultDuplicationFinding>,
}

struct DraftTileDihedral {
    scale: u16,
    phash64: [u64; 8],
    lowfreq24: [u32; 8],
}

#[derive(Debug, Clone, Copy)]
struct CandidateScore {
    entry_idx: usize,
    exact_hash: bool,
    best_h24: u32,
    best_h64: u32,
    votes: usize,
}

impl VaultIndex {
    /// **Pre-Submission Lab-Wide Cross-Paper Duplication Guard.**
    ///
    /// Matches multi-scale perceptual tile hashes (`pHash` + shift-tolerant `5×5` low-frequency
    /// sub-hash across all 8 dihedral symmetries) of every draft manuscript figure against EVERY
    /// previously indexed raw file and figure in the lab vault, then verifies shortlisted
    /// candidates at pixel level via `pixelogy_engine::manuscript_scanner::scan_manuscript_panels`
    /// (8-dihedral NCC + planar-detrended NCC + high-pass NCC) to achieve zero false positives.
    pub fn check_draft_against_vault(
        &self,
        drafts: &[DraftFigureInput],
        options: &DuplicationGuardOptions,
    ) -> Result<DuplicationGuardReport, VaultError> {
        let t0 = Instant::now();
        let excluded: HashSet<&str> = options
            .exclude_entry_ids
            .iter()
            .map(String::as_str)
            .collect();

        let mut all_findings: Vec<VaultDuplicationFinding> = Vec::new();
        let mut total_candidates_verified = 0usize;

        for draft in drafts {
            if draft.width < 16
                || draft.height < 16
                || draft.grayscale.len() < draft.width * draft.height
            {
                continue;
            }

            // Stage 1: Extract dense multi-scale pHash fingerprints from the draft figure
            // and precompute all 8 dihedral symmetries for O(1) XOR+popcount matching.
            let draft_fps = extract_multiscale_tile_fingerprints(
                &draft.grayscale,
                draft.width,
                draft.height,
                &DEFAULT_PHASH_SCALES,
                4,
            );
            let mut by_scale: HashMap<u16, Vec<DraftTileDihedral>> = HashMap::new();
            for fp in &draft_fps {
                let mut p64_all = [0u64; 8];
                let mut lf24_all = [0u32; 8];
                for (di, &t) in DihedralTransform::ALL.iter().enumerate() {
                    p64_all[di] = dihedral_phash64(fp.phash64, t);
                    lf24_all[di] = dihedral_lowfreq24(fp.lowfreq24, t);
                }
                by_scale
                    .entry(fp.scale)
                    .or_default()
                    .push(DraftTileDihedral {
                        scale: fp.scale,
                        phash64: p64_all,
                        lowfreq24: lf24_all,
                    });
            }

            let mut candidates: Vec<CandidateScore> = Vec::new();
            for (entry_idx, entry) in self.entries.iter().enumerate() {
                if excluded.contains(entry.entry_id.as_str()) {
                    continue;
                }
                let exact_hash = draft
                    .file_sha256
                    .as_deref()
                    .is_some_and(|h| h == entry.file_sha256);

                let rec = &self.records[entry_idx];
                let mut best_h24 = u32::MAX;
                let mut best_h64 = u32::MAX;
                let mut votes = 0usize;

                for vfp in &rec.tile_fingerprints {
                    let Some(draft_tiles) = by_scale.get(&vfp.scale) else {
                        continue;
                    };
                    for dt in draft_tiles {
                        debug_assert_eq!(dt.scale, vfp.scale);
                        for di in 0..8 {
                            let h24 = (dt.lowfreq24[di] ^ vfp.lowfreq24).count_ones();
                            if h24 < best_h24 {
                                best_h24 = h24;
                            }
                            let h64 = (dt.phash64[di] ^ vfp.phash64).count_ones();
                            if h64 < best_h64 {
                                best_h64 = h64;
                            }
                            if h64 <= options.max_phash_hamming
                                || h24 <= options.max_lowfreq24_hamming
                            {
                                votes += 1;
                            }
                        }
                    }
                }

                if exact_hash || votes > 0 {
                    candidates.push(CandidateScore {
                        entry_idx,
                        exact_hash,
                        best_h24,
                        best_h64,
                        votes,
                    });
                }
            }

            // Rank strongest candidates first: exact file hash -> lowest 64-bit / 24-bit Hamming -> highest vote count.
            candidates.sort_by(|a, b| {
                b.exact_hash
                    .cmp(&a.exact_hash)
                    .then_with(|| a.best_h64.cmp(&b.best_h64))
                    .then_with(|| a.best_h24.cmp(&b.best_h24))
                    .then_with(|| b.votes.cmp(&a.votes))
            });
            candidates.truncate(options.max_candidates_per_draft.max(1));

            // Stage 2: Exact pixel-level 8-dihedral NCC verification via `pixelogy-engine`.
            let scan_params = ManuscriptScanParams {
                tile_sizes: DEFAULT_PHASH_SCALES.to_vec(),
                stride_px: None,
                min_ncc: options.min_ncc,
                min_detrended_ncc: options.min_detrended_ncc,
                min_high_pass_ncc: options.min_high_pass_ncc,
                max_phash_hamming: 20,
                max_dhash_hamming: 20,
                min_tile_std: 1e-3,
                min_texture_ratio: 0.05,
                min_match_size_px: options.min_match_size_px,
                detect_intra_panel: false,
                detect_splice_seams: false,
                ..ManuscriptScanParams::default()
            };

            let draft_panel_key = format!("__draft__:{}", draft.panel_id);
            for cand in candidates {
                let entry = &self.entries[cand.entry_idx];
                let rec = &self.records[cand.entry_idx];
                total_candidates_verified += 1;

                let (vault_pixels, vw, vh, scale_applied) = reconstruct_vault_plane(entry, rec)?;
                if vw < 16 || vh < 16 {
                    continue;
                }

                // If vault preview was downsampled, match draft at the same scale so crops align 1:1.
                let (draft_px_for_scan, dw, dh) = if (scale_applied - 1.0).abs() > 1e-6 {
                    let sw = ((draft.width as f64) * scale_applied).round().max(1.0) as usize;
                    let sh = ((draft.height as f64) * scale_applied).round().max(1.0) as usize;
                    (
                        resize_bilinear_f64(&draft.grayscale, draft.width, draft.height, sw, sh),
                        sw,
                        sh,
                    )
                } else {
                    (draft.grayscale.clone(), draft.width, draft.height)
                };

                let vault_panel_key = format!("__vault__:{}", entry.entry_id);
                let panels = vec![
                    ManuscriptPanelInput::new(vault_panel_key.clone(), vw, vh, vault_pixels)
                        .with_folder(entry.folder_group.clone())
                        .with_splice_check(false),
                    ManuscriptPanelInput::new(draft_panel_key.clone(), dw, dh, draft_px_for_scan)
                        .with_folder("__draft_submission__")
                        .with_splice_check(false),
                ];

                let report = scan_manuscript_panels(&panels, &scan_params)?;
                let mut found_for_candidate = false;

                for m in report.matches {
                    let (v_bbox_raw, d_bbox_raw, transform) = if m.source_panel_id
                        == vault_panel_key
                        && m.target_panel_id == draft_panel_key
                    {
                        (m.source_bbox, m.target_bbox, m.transform)
                    } else if m.source_panel_id == draft_panel_key
                        && m.target_panel_id == vault_panel_key
                    {
                        (m.target_bbox, m.source_bbox, m.transform.inverse())
                    } else {
                        continue;
                    };

                    let inv_scale = if scale_applied > 1e-6 {
                        1.0 / scale_applied
                    } else {
                        1.0
                    };
                    let vault_bbox = rescale_bbox(v_bbox_raw, inv_scale);
                    let draft_bbox = rescale_bbox(d_bbox_raw, inv_scale);

                    found_for_candidate = true;
                    all_findings.push(VaultDuplicationFinding {
                        draft_panel_id: draft.panel_id.clone(),
                        draft_bbox,
                        vault_entry_id: entry.entry_id.clone(),
                        vault_relative_path: entry.relative_path.clone(),
                        vault_folder_group: entry.folder_group.clone(),
                        vault_bbox,
                        transform,
                        kind: m.kind,
                        ncc: m.ncc,
                        detrended_ncc: m.detrended_ncc,
                        high_pass_ncc: m.high_pass_ncc,
                        phash_hamming: m.phash_hamming,
                        confidence: m.confidence,
                        severity: m.severity,
                        exact_file_hash_match: cand.exact_hash,
                    });
                }

                // Fallback: if raw file SHA-256 matched identically (e.g. uniform or tiny image below
                // tile texture threshold), still report exact file reuse.
                if !found_for_candidate && cand.exact_hash {
                    all_findings.push(VaultDuplicationFinding {
                        draft_panel_id: draft.panel_id.clone(),
                        draft_bbox: BBox2D::new(0, 0, draft.width, draft.height),
                        vault_entry_id: entry.entry_id.clone(),
                        vault_relative_path: entry.relative_path.clone(),
                        vault_folder_group: entry.folder_group.clone(),
                        vault_bbox: BBox2D::new(0, 0, entry.width as usize, entry.height as usize),
                        transform: DihedralTransform::Identity,
                        kind: MatchKind::ExactDuplicate,
                        ncc: 1.0,
                        detrended_ncc: 1.0,
                        high_pass_ncc: 1.0,
                        phash_hamming: 0,
                        confidence: 1.0,
                        severity: MatchSeverity::Critical,
                        exact_file_hash_match: true,
                    });
                }
            }
        }

        all_findings.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| b.confidence.total_cmp(&a.confidence))
                .then_with(|| b.ncc.total_cmp(&a.ncc))
                .then_with(|| a.draft_panel_id.cmp(&b.draft_panel_id))
                .then_with(|| a.vault_relative_path.cmp(&b.vault_relative_path))
        });

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DuplicationGuardReport {
            draft_figure_count: drafts.len(),
            vault_entries_screened: self.entries.len(),
            candidates_verified: total_candidates_verified,
            elapsed_ms,
            clean: all_findings.is_empty(),
            findings: all_findings,
        })
    }
}

fn rescale_bbox(b: BBox2D, factor: f64) -> BBox2D {
    if (factor - 1.0).abs() <= 1e-6 {
        return b;
    }
    BBox2D::new(
        ((b.x as f64) * factor).round() as usize,
        ((b.y as f64) * factor).round() as usize,
        ((b.width as f64) * factor).round().max(1.0) as usize,
        ((b.height as f64) * factor).round().max(1.0) as usize,
    )
}

fn reconstruct_vault_plane(
    entry: &crate::store::VaultEntryMetadata,
    rec: &crate::store::VaultBinaryRecord,
) -> Result<(Vec<f64>, usize, usize, f64), VaultError> {
    let pw = usize::from(entry.preview_width);
    let ph = usize::from(entry.preview_height);
    if pw == 0 || ph == 0 {
        return Ok((Vec::new(), 0, 0, 1.0));
    }
    let u8_buf = rec.decompress_preview(pw * ph)?;
    let f64_buf: Vec<f64> = u8_buf.into_iter().map(|v| f64::from(v) / 255.0).collect();
    Ok((f64_buf, pw, ph, entry.preview_scale))
}
