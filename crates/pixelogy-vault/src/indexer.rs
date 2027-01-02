use crate::embedding::{
    decoded_image_to_grayscale, extract_vault_embeddings_from_plane, resize_bilinear_f64,
    EMBEDDING_DIM,
};
use crate::error::VaultError;
use crate::phash::{extract_multiscale_tile_fingerprints, DEFAULT_PHASH_SCALES};
use crate::store::{
    load_vault_store, save_vault_store, VaultBinaryRecord, VaultEntryMetadata,
};
use pixelogy_codecs::types::{DecodedImage, DetectedFormat};
use pixelogy_codecs::{decode_path, sniff_path};
use pixelogy_engine::histogram::{detect_saturation, SaturationSeverity};
use pixelogy_engine::provenance::{bytes_to_hex, hash_decoded_image};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Maximum working preview edge length (pixels) stored compressed inside `vault.bin`.
/// Microscopy images up to 384×384 keep exact 1:1 scale (`preview_scale = 1.0`).
pub const MAX_PREVIEW_DIM: usize = 384;

/// Maximum file size (bytes) read for whole-file SHA-256/BLAKE3 hashing during indexing (512 MiB).
const MAX_HASH_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Flattened contiguous vector row for sub-millisecond `search_similar_patches` scans.
#[derive(Debug, Clone)]
pub(crate) struct FlatPatchVector {
    pub entry_idx: usize,
    pub is_full_image: bool,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub embedding: [f32; EMBEDDING_DIM],
}

/// Summary report returned by `VaultIndex::index_directory`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexReport {
    pub scanned_candidates: usize,
    pub indexed_new: usize,
    pub reindexed_modified: usize,
    pub skipped_unchanged: usize,
    pub failed_files: usize,
    pub total_entries: usize,
}

/// Local zero-cloud incremental bio-image vault ("Spotlight for Raw Microscopy").
#[derive(Debug, Clone, Default)]
pub struct VaultIndex {
    pub(crate) entries: Vec<VaultEntryMetadata>,
    pub(crate) records: Vec<VaultBinaryRecord>,
    pub(crate) flat_vectors: Vec<FlatPatchVector>,
    pub(crate) path_to_idx: HashMap<String, usize>,
}

impl VaultIndex {
    /// Create a new empty in-memory `VaultIndex`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Open (or initialize) a persistent local vault store (`vault.json` + `vault.bin`) from `store_dir`.
    pub fn open(store_dir: &Path) -> Result<Self, VaultError> {
        let (entries, records) = load_vault_store(store_dir)?;
        let mut vault = Self {
            entries,
            records,
            flat_vectors: Vec::new(),
            path_to_idx: HashMap::new(),
        };
        vault.rebuild_accelerators();
        Ok(vault)
    }

    /// Atomically persist `vault.json` and `vault.bin` into `store_dir`.
    pub fn save(&self, store_dir: &Path) -> Result<(), VaultError> {
        save_vault_store(store_dir, &self.entries, &self.records)
    }

    /// Number of indexed bio-imaging assets currently in the vault.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Read-only slice of all indexed entry metadata.
    pub fn entries(&self) -> &[VaultEntryMetadata] {
        &self.entries
    }

    /// Retrieve the 64-dim whole-image visual morphology embedding for entry index `idx`.
    pub fn embedding_at(&self, idx: usize) -> Option<&[f32; EMBEDDING_DIM]> {
        self.records.get(idx).map(|r| &r.embedding)
    }

    /// Retrieve the 64-dim whole-image embedding by `entry_id`.
    pub fn embedding_for_id(&self, entry_id: &str) -> Option<&[f32; EMBEDDING_DIM]> {
        let pos = self.entries.iter().position(|e| e.entry_id == entry_id)?;
        self.embedding_at(pos)
    }

    /// Incrementally walk `root`, discover bio-imaging files (36 formats via `pixelogy-codecs`),
    /// extract dimensions/calibration/saturation/SHA-256/BLAKE3 + 64-dim visual morphology
    /// embeddings + multi-scale `pHash` tile fingerprints, and skip unchanged files on re-runs.
    pub fn index_directory(&mut self, root: &Path) -> Result<IndexReport, VaultError> {
        let canonical_root = fs::canonicalize(root)?;
        if !canonical_root.is_dir() {
            return Err(VaultError::InvalidInput(format!(
                "Vault root '{}' is not a directory",
                root.display()
            )));
        }

        let mut candidates: Vec<(PathBuf, DetectedFormat, String, bool)> = Vec::new();
        walk_bio_images(&canonical_root, &canonical_root, 0, 16, &mut candidates)?;
        candidates.sort_by(|a, b| a.0.cmp(&b.0));

        let mut report = IndexReport {
            scanned_candidates: candidates.len(),
            ..IndexReport::default()
        };

        for (canon_path, format, format_desc, is_dir_store) in candidates {
            let path_str = canon_path.to_string_lossy().into_owned();
            let (file_size_bytes, modified_unix_ms) = inspect_fs_stamp(&canon_path, is_dir_store);

            // Incremental skip check: unchanged path + size + mtime -> skip re-decoding.
            if let Some(&existing_idx) = self.path_to_idx.get(&path_str) {
                let existing = &self.entries[existing_idx];
                if existing.file_size_bytes == file_size_bytes
                    && existing.modified_unix_ms == modified_unix_ms
                    && existing.format == format
                {
                    report.skipped_unchanged += 1;
                    continue;
                }
            }

            let decoded = match decode_path(&canon_path) {
                Ok(img) => img,
                Err(_) => {
                    report.failed_files += 1;
                    continue;
                }
            };

            let rel_posix = posix_relative(&canonical_root, &canon_path)
                .unwrap_or_else(|| path_str.clone());
            let (file_sha256, file_blake3) = if is_dir_store {
                // For directory stores (OME-Zarr / MRXS), derive file digest from pixel provenance.
                let prov = hash_decoded_image(&decoded);
                (prov.sha256, prov.blake3)
            } else {
                hash_file_dual(&canon_path).unwrap_or_else(|_| {
                    let prov = hash_decoded_image(&decoded);
                    (prov.sha256, prov.blake3)
                })
            };

            let (meta, bin_rec) = build_entry_and_record(
                &path_str,
                &rel_posix,
                format,
                &format_desc,
                file_size_bytes,
                modified_unix_ms,
                file_sha256,
                file_blake3,
                &decoded,
            )?;

            if let Some(&existing_idx) = self.path_to_idx.get(&path_str) {
                self.entries[existing_idx] = meta;
                self.records[existing_idx] = bin_rec;
                report.reindexed_modified += 1;
            } else {
                let new_idx = self.entries.len();
                self.entries.push(meta);
                self.records.push(bin_rec);
                self.path_to_idx.insert(path_str, new_idx);
                report.indexed_new += 1;
            }
        }

        self.rebuild_accelerators();
        report.total_entries = self.entries.len();
        Ok(report)
    }

    /// Programmatically index an already-decoded in-memory image (useful for synthetic testing
    /// or streaming ingestion without writing to disk).
    pub fn index_decoded_image(
        &mut self,
        virtual_path: &str,
        relative_path: &str,
        decoded: &DecodedImage,
    ) -> Result<String, VaultError> {
        let prov = hash_decoded_image(decoded);
        let (meta, bin_rec) = build_entry_and_record(
            virtual_path,
            relative_path,
            decoded.format,
            &format!("{:?}", decoded.format),
            prov.byte_len as u64,
            None,
            prov.sha256.clone(),
            prov.blake3.clone(),
            decoded,
        )?;
        let id = meta.entry_id.clone();
        if let Some(&existing_idx) = self.path_to_idx.get(virtual_path) {
            self.entries[existing_idx] = meta;
            self.records[existing_idx] = bin_rec;
        } else {
            let new_idx = self.entries.len();
            self.entries.push(meta);
            self.records.push(bin_rec);
            self.path_to_idx.insert(virtual_path.to_string(), new_idx);
        }
        self.rebuild_accelerators();
        Ok(id)
    }

    pub(crate) fn rebuild_accelerators(&mut self) {
        self.path_to_idx.clear();
        self.flat_vectors.clear();
        for (idx, entry) in self.entries.iter().enumerate() {
            self.path_to_idx.insert(entry.path.clone(), idx);
            if let Some(rec) = self.records.get(idx) {
                self.flat_vectors.push(FlatPatchVector {
                    entry_idx: idx,
                    is_full_image: true,
                    x: 0,
                    y: 0,
                    width: entry.width,
                    height: entry.height,
                    embedding: rec.embedding,
                });
                for p in &rec.patches {
                    if p.embedding.len() == EMBEDDING_DIM {
                        let mut arr = [0.0_f32; EMBEDDING_DIM];
                        arr.copy_from_slice(&p.embedding);
                        self.flat_vectors.push(FlatPatchVector {
                            entry_idx: idx,
                            is_full_image: false,
                            x: p.x,
                            y: p.y,
                            width: p.width,
                            height: p.height,
                            embedding: arr,
                        });
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_entry_and_record(
    path_str: &str,
    rel_posix: &str,
    format: DetectedFormat,
    format_desc: &str,
    file_size_bytes: u64,
    modified_unix_ms: Option<u64>,
    file_sha256: String,
    file_blake3: String,
    decoded: &DecodedImage,
) -> Result<(VaultEntryMetadata, VaultBinaryRecord), VaultError> {
    let prov = hash_decoded_image(decoded);

    // Saturation audit across planes (taking worst-case fraction across channels/slices).
    let mut max_sat_fraction = 0.0_f64;
    let mut total_sat_pixels = 0u64;
    let mut any_saturated = false;
    for plane in decoded.planes.iter().take(16) {
        let sat = detect_saturation(
            &plane.pixels,
            plane.width as usize,
            plane.height as usize,
            plane.effective_bit_depth,
            None,
        );
        if sat.saturated_fraction > max_sat_fraction {
            max_sat_fraction = sat.saturated_fraction;
        }
        total_sat_pixels = total_sat_pixels.saturating_add(sat.saturated_pixel_count);
        if sat.severity == SaturationSeverity::Saturated {
            any_saturated = true;
        }
    }

    // Calibration converted to microns when physical unit is metric.
    let unit = decoded.calibration.unit.clone();
    let pixel_size_x_um = decoded
        .calibration
        .size_x
        .and_then(|v| convert_to_microns(v, &unit));
    let pixel_size_y_um = decoded
        .calibration
        .size_y
        .and_then(|v| convert_to_microns(v, &unit));
    let pixel_size_z_um = decoded
        .calibration
        .size_z
        .and_then(|v| convert_to_microns(v, &unit));

    // Extract grayscale working plane, 64-dim embeddings, preview, and multi-scale pHash tiles.
    let (gray, gw, gh) = decoded_image_to_grayscale(decoded);
    let (global_emb, patches) = extract_vault_embeddings_from_plane(&gray, gw, gh);

    let (prev_gray, prev_w, prev_h, prev_scale) = build_working_preview(&gray, gw, gh);
    let tile_fingerprints = extract_multiscale_tile_fingerprints(
        &prev_gray,
        prev_w,
        prev_h,
        &DEFAULT_PHASH_SCALES,
        3,
    );
    let preview_u8 = quantize_preview_u8(&prev_gray);
    let preview_zlib = VaultBinaryRecord::compress_preview(&preview_u8)?;

    let entry_id = entry_id_for_path(path_str);
    let filename = rel_posix
        .rsplit('/')
        .next()
        .unwrap_or(rel_posix)
        .to_string();
    let folder_group = rel_posix
        .split('/')
        .next()
        .filter(|_| rel_posix.contains('/'))
        .unwrap_or("root")
        .to_string();

    let meta = VaultEntryMetadata {
        entry_id,
        path: path_str.to_string(),
        relative_path: rel_posix.to_string(),
        folder_group,
        filename,
        format,
        format_description: format_desc.to_string(),
        file_size_bytes,
        modified_unix_ms,
        width: decoded.size_x,
        height: decoded.size_y,
        depth: decoded.size_z,
        channels: decoded.size_c,
        frames: decoded.size_t,
        pixel_type: decoded.source_pixel_type,
        effective_bit_depth: decoded.effective_bit_depth,
        pixel_size_x_um,
        pixel_size_y_um,
        pixel_size_z_um,
        calibration_unit: unit,
        saturated_fraction: max_sat_fraction,
        saturated_pixel_count: total_sat_pixels,
        is_saturated: any_saturated,
        file_sha256,
        file_blake3,
        pixel_sha256: prov.sha256,
        pixel_blake3: prov.blake3,
        preview_width: prev_w.min(u16::MAX as usize) as u16,
        preview_height: prev_h.min(u16::MAX as usize) as u16,
        preview_scale: prev_scale,
        patch_count: patches.len(),
        tile_fingerprint_count: tile_fingerprints.len(),
    };

    let rec = VaultBinaryRecord {
        embedding: global_emb,
        patches,
        tile_fingerprints,
        preview_zlib,
    };

    Ok((meta, rec))
}

fn build_working_preview(gray: &[f64], w: usize, h: usize) -> (Vec<f64>, usize, usize, f64) {
    if gray.is_empty() || w == 0 || h == 0 {
        return (Vec::new(), 0, 0, 1.0);
    }
    let max_dim = w.max(h);
    if max_dim <= MAX_PREVIEW_DIM {
        return (gray.to_vec(), w, h, 1.0);
    }
    let scale = (MAX_PREVIEW_DIM as f64) / (max_dim as f64);
    let pw = ((w as f64) * scale).round().max(1.0) as usize;
    let ph = ((h as f64) * scale).round().max(1.0) as usize;
    let resized = resize_bilinear_f64(gray, w, h, pw, ph);
    (resized, pw, ph, scale)
}

fn quantize_preview_u8(gray: &[f64]) -> Vec<u8> {
    if gray.is_empty() {
        return Vec::new();
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in gray {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    let span = max_v - min_v;
    if !span.is_finite() || span <= 1e-12 {
        return vec![0u8; gray.len()];
    }
    gray.iter()
        .map(|&v| {
            if v.is_finite() {
                (((v - min_v) / span).clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                0u8
            }
        })
        .collect()
}

fn convert_to_microns(value: f64, unit: &str) -> Option<f64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    match unit.trim().to_ascii_lowercase().as_str() {
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" | "µ" | "μ" => {
            Some(value)
        }
        "nm" | "nanometer" | "nanometers" => Some(value / 1_000.0),
        "mm" | "millimeter" | "millimeters" => Some(value * 1_000.0),
        "cm" | "centimeter" | "centimeters" => Some(value * 10_000.0),
        "m" | "meter" | "meters" => Some(value * 1_000_000.0),
        _ => None,
    }
}

fn entry_id_for_path(path_str: &str) -> String {
    let digest = Sha256::digest(path_str.as_bytes());
    format!("vault-{}", &bytes_to_hex(digest.as_slice())[..24])
}

fn posix_relative(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn hash_file_dual(path: &Path) -> Result<(String, String), VaultError> {
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_HASH_FILE_BYTES {
        return Err(VaultError::InvalidInput(
            "File exceeds whole-file hash limit".to_string(),
        ));
    }
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        b3.update(&buf[..n]);
    }
    Ok((
        bytes_to_hex(sha.finalize().as_slice()),
        bytes_to_hex(b3.finalize().as_bytes()),
    ))
}

fn inspect_fs_stamp(path: &Path, is_dir_store: bool) -> (u64, Option<u64>) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return (0, None);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);
    let size = if is_dir_store {
        sum_dir_bytes(path, 0)
    } else {
        meta.len()
    };
    (size, mtime)
}

fn sum_dir_bytes(dir: &Path, depth: usize) -> u64 {
    if depth > 10 {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten().take(4096) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_file() {
            if let Ok(m) = entry.metadata() {
                total = total.saturating_add(m.len());
            }
        } else if ft.is_dir() {
            total = total.saturating_add(sum_dir_bytes(&entry.path(), depth + 1));
        }
    }
    total
}

fn is_directory_store(fmt: DetectedFormat) -> bool {
    matches!(
        fmt,
        DetectedFormat::OmeZarrV04
            | DetectedFormat::OmeZarrV05
            | DetectedFormat::SpatialDataZarr
            | DetectedFormat::VisiumCytAssist
            | DetectedFormat::MiraxMrxs
    )
}

fn walk_bio_images(
    canonical_root: &Path,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<(PathBuf, DetectedFormat, String, bool)>,
) -> Result<(), VaultError> {
    if depth > max_depth {
        return Ok(());
    }
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Ok(()),
        Err(e) => return Err(VaultError::Io(e)),
    };
    let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|ent| ent.path())).collect();
    children.sort();

    for path in children {
        let Ok(lmeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if lmeta.file_type().is_symlink() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if name == ".pixelogy-vault" || name == ".git" {
                continue;
            }
        }
        if lmeta.is_dir() {
            if let Ok(sniff) = sniff_path(&path) {
                if is_directory_store(sniff.format) {
                    if let Ok(canon) = fs::canonicalize(&path) {
                        if canon.starts_with(canonical_root) {
                            out.push((canon, sniff.format, sniff.description, true));
                        }
                    }
                    continue;
                }
            }
            walk_bio_images(canonical_root, &path, depth + 1, max_depth, out)?;
        } else if lmeta.is_file() {
            let Ok(sniff) = sniff_path(&path) else {
                continue;
            };
            if sniff.format == DetectedFormat::Unknown {
                continue;
            }
            let Ok(canon) = fs::canonicalize(&path) else {
                continue;
            };
            if canon.starts_with(canonical_root) {
                out.push((canon, sniff.format, sniff.description, false));
            }
        }
    }
    Ok(())
}
