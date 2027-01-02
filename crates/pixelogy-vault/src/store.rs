use crate::embedding::{VaultPatchEmbedding, EMBEDDING_DIM};
use crate::error::VaultError;
use crate::phash::TileFingerprint;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use pixelogy_codecs::types::{DetectedFormat, PixelType};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

pub const VAULT_SCHEMA_VERSION: u32 = 1;
pub const VAULT_BIN_MAGIC: &[u8; 8] = b"PVLT0001";
pub const VAULT_JSON_FILENAME: &str = "vault.json";
pub const VAULT_BIN_FILENAME: &str = "vault.bin";

/// Structured metadata stored per bio-imaging file in `vault.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultEntryMetadata {
    pub entry_id: String,
    pub path: String,
    pub relative_path: String,
    pub folder_group: String,
    pub filename: String,
    pub format: DetectedFormat,
    pub format_description: String,
    pub file_size_bytes: u64,
    pub modified_unix_ms: Option<u64>,
    pub width: u32,
    pub height: u32,
    pub depth: usize,
    pub channels: usize,
    pub frames: usize,
    pub pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub pixel_size_x_um: Option<f64>,
    pub pixel_size_y_um: Option<f64>,
    pub pixel_size_z_um: Option<f64>,
    pub calibration_unit: String,
    pub saturated_fraction: f64,
    pub saturated_pixel_count: u64,
    pub is_saturated: bool,
    pub file_sha256: String,
    pub file_blake3: String,
    pub pixel_sha256: String,
    pub pixel_blake3: String,
    pub preview_width: u16,
    pub preview_height: u16,
    pub preview_scale: f64,
    pub patch_count: usize,
    pub tile_fingerprint_count: usize,
}

/// Compact binary record stored per indexed image inside `vault.bin`.
#[derive(Debug, Clone)]
pub struct VaultBinaryRecord {
    pub embedding: [f32; EMBEDDING_DIM],
    pub patches: Vec<VaultPatchEmbedding>,
    pub tile_fingerprints: Vec<TileFingerprint>,
    /// Compressed 8-bit normalized grayscale preview (`preview_width * preview_height` uncompressed)
    /// used for zero-disk-I/O Stage-2 forensic verification.
    pub preview_zlib: Vec<u8>,
}

impl VaultBinaryRecord {
    pub fn compress_preview(gray_u8: &[u8]) -> Result<Vec<u8>, VaultError> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(gray_u8)?;
        Ok(enc.finish()?)
    }

    pub fn decompress_preview(&self, expected_len: usize) -> Result<Vec<u8>, VaultError> {
        let limit = (expected_len as u64).saturating_add(1);
        let mut dec = ZlibDecoder::new(self.preview_zlib.as_slice()).take(limit);
        let mut out = Vec::with_capacity(expected_len.min(self.preview_zlib.len().saturating_mul(16).max(64)));
        dec.read_to_end(&mut out)?;
        if out.len() != expected_len {
            return Err(VaultError::CorruptStore(format!(
                "Preview byte length mismatch: expected {expected_len}, got {}",
                out.len()
            )));
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VaultJsonManifest {
    schema_version: u32,
    embedding_dim: usize,
    entry_count: usize,
    entries: Vec<VaultEntryMetadata>,
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), VaultError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("vault"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Persist `vault.json` and `vault.bin` atomically into `store_dir`.
pub fn save_vault_store(
    store_dir: &Path,
    entries: &[VaultEntryMetadata],
    records: &[VaultBinaryRecord],
) -> Result<(), VaultError> {
    if entries.len() != records.len() {
        return Err(VaultError::CorruptStore(
            "Entry metadata count does not match binary record count".to_string(),
        ));
    }
    fs::create_dir_all(store_dir)?;

    let manifest = VaultJsonManifest {
        schema_version: VAULT_SCHEMA_VERSION,
        embedding_dim: EMBEDDING_DIM,
        entry_count: entries.len(),
        entries: entries.to_vec(),
    };
    let json_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic(&store_dir.join(VAULT_JSON_FILENAME), &json_bytes)?;

    let mut bin = Vec::with_capacity(entries.len() * 1024 + 32);
    bin.extend_from_slice(VAULT_BIN_MAGIC);
    bin.extend_from_slice(&VAULT_SCHEMA_VERSION.to_le_bytes());
    bin.extend_from_slice(&(EMBEDDING_DIM as u32).to_le_bytes());
    bin.extend_from_slice(&(records.len() as u32).to_le_bytes());

    for rec in records {
        for &v in &rec.embedding {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        bin.extend_from_slice(&(rec.patches.len() as u32).to_le_bytes());
        for p in &rec.patches {
            bin.extend_from_slice(&p.x.to_le_bytes());
            bin.extend_from_slice(&p.y.to_le_bytes());
            bin.extend_from_slice(&p.width.to_le_bytes());
            bin.extend_from_slice(&p.height.to_le_bytes());
            for i in 0..EMBEDDING_DIM {
                let v = p.embedding.get(i).copied().unwrap_or(0.0);
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        bin.extend_from_slice(&(rec.tile_fingerprints.len() as u32).to_le_bytes());
        for tf in &rec.tile_fingerprints {
            bin.extend_from_slice(&tf.scale.to_le_bytes());
            bin.extend_from_slice(&tf.x.to_le_bytes());
            bin.extend_from_slice(&tf.y.to_le_bytes());
            bin.extend_from_slice(&tf.phash64.to_le_bytes());
            bin.extend_from_slice(&tf.lowfreq24.to_le_bytes());
        }
        bin.extend_from_slice(&(rec.preview_zlib.len() as u32).to_le_bytes());
        bin.extend_from_slice(&rec.preview_zlib);
    }

    write_atomic(&store_dir.join(VAULT_BIN_FILENAME), &bin)?;
    Ok(())
}

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], VaultError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| VaultError::CorruptStore("Binary offset overflow".to_string()))?;
        if end > self.data.len() {
            return Err(VaultError::CorruptStore(
                "Unexpected EOF reading vault.bin".to_string(),
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, VaultError> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, VaultError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, VaultError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, VaultError> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// Load `vault.json` and `vault.bin` from `store_dir`. Returns empty vectors if the store does not
/// yet exist.
pub fn load_vault_store(
    store_dir: &Path,
) -> Result<(Vec<VaultEntryMetadata>, Vec<VaultBinaryRecord>), VaultError> {
    let json_path = store_dir.join(VAULT_JSON_FILENAME);
    let bin_path = store_dir.join(VAULT_BIN_FILENAME);
    if !json_path.exists() && !bin_path.exists() {
        return Ok((Vec::new(), Vec::new()));
    }
    if !json_path.exists() || !bin_path.exists() {
        return Err(VaultError::CorruptStore(
            "Incomplete vault store (missing vault.json or vault.bin)".to_string(),
        ));
    }

    let json_bytes = fs::read(&json_path)?;
    let manifest: VaultJsonManifest = serde_json::from_slice(&json_bytes)?;
    if manifest.schema_version != VAULT_SCHEMA_VERSION {
        return Err(VaultError::CorruptStore(format!(
            "Unsupported vault schema version {}",
            manifest.schema_version
        )));
    }
    if manifest.embedding_dim != EMBEDDING_DIM {
        return Err(VaultError::CorruptStore(format!(
            "Unexpected vault embedding_dim {}",
            manifest.embedding_dim
        )));
    }

    let bin_bytes = fs::read(&bin_path)?;
    let mut cur = BinCursor::new(&bin_bytes);
    let magic = cur.read_exact(8)?;
    if magic != VAULT_BIN_MAGIC {
        return Err(VaultError::CorruptStore(
            "Invalid vault.bin magic header".to_string(),
        ));
    }
    let version = cur.read_u32()?;
    if version != VAULT_SCHEMA_VERSION {
        return Err(VaultError::CorruptStore(format!(
            "Unsupported vault.bin version {version}"
        )));
    }
    let dim = cur.read_u32()? as usize;
    if dim != EMBEDDING_DIM {
        return Err(VaultError::CorruptStore(format!(
            "Mismatched vault.bin embedding dim {dim}"
        )));
    }
    let count = cur.read_u32()? as usize;
    if count != manifest.entries.len() {
        return Err(VaultError::CorruptStore(format!(
            "vault.json ({}) and vault.bin ({count}) entry counts disagree",
            manifest.entries.len()
        )));
    }

    let min_entry_bytes = EMBEDDING_DIM * 4 + 12;
    if count > cur.remaining() / min_entry_bytes {
        return Err(VaultError::CorruptStore(format!(
            "vault.bin entry count {count} exceeds remaining {} bytes",
            cur.remaining()
        )));
    }
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let mut embedding = [0.0_f32; EMBEDDING_DIM];
        for slot in &mut embedding {
            *slot = cur.read_f32()?;
        }
        let patch_count = cur.read_u32()? as usize;
        let patch_bytes = 16usize + EMBEDDING_DIM * 4;
        if patch_count > cur.remaining() / patch_bytes {
            return Err(VaultError::CorruptStore(format!(
                "vault.bin patch_count {patch_count} exceeds remaining {} bytes",
                cur.remaining()
            )));
        }
        let mut patches = Vec::with_capacity(patch_count);
        for _ in 0..patch_count {
            let x = cur.read_u32()?;
            let y = cur.read_u32()?;
            let width = cur.read_u32()?;
            let height = cur.read_u32()?;
            let mut p_emb = Vec::with_capacity(EMBEDDING_DIM);
            for _ in 0..EMBEDDING_DIM {
                p_emb.push(cur.read_f32()?);
            }
            patches.push(VaultPatchEmbedding {
                x,
                y,
                width,
                height,
                embedding: p_emb,
            });
        }
        let tf_count = cur.read_u32()? as usize;
        const TF_BYTES: usize = 18;
        if tf_count > cur.remaining() / TF_BYTES {
            return Err(VaultError::CorruptStore(format!(
                "vault.bin tf_count {tf_count} exceeds remaining {} bytes",
                cur.remaining()
            )));
        }
        let mut tile_fingerprints = Vec::with_capacity(tf_count);
        for _ in 0..tf_count {
            let scale = cur.read_u16()?;
            let x = cur.read_u16()?;
            let y = cur.read_u16()?;
            let phash64 = cur.read_u64()?;
            let lowfreq24 = cur.read_u32()?;
            tile_fingerprints.push(TileFingerprint {
                scale,
                x,
                y,
                phash64,
                lowfreq24,
            });
        }
        let preview_len = cur.read_u32()? as usize;
        if preview_len > cur.remaining() {
            return Err(VaultError::CorruptStore(format!(
                "vault.bin preview_len {preview_len} exceeds remaining {} bytes",
                cur.remaining()
            )));
        }
        let preview_zlib = cur.read_exact(preview_len)?.to_vec();
        records.push(VaultBinaryRecord {
            embedding,
            patches,
            tile_fingerprints,
            preview_zlib,
        });
    }

    Ok((manifest.entries, records))
}
