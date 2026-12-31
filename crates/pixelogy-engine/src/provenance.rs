//! Cryptographic raw-data provenance (SHA-256 + BLAKE3) over canonical little-endian
//! pixel buffers and deterministic Merkle roots for multi-GB OME-Zarr chunk pyramids.

use pixelogy_codecs::types::{DecodedImage, PixelBuffer, PixelType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Convert arbitrary bytes to lowercase hexadecimal string.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute SHA-256 hex digest of raw bytes.
pub fn hash_bytes_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    bytes_to_hex(digest.as_slice())
}

/// Compute BLAKE3 hex digest of raw bytes.
pub fn hash_bytes_blake3(bytes: &[u8]) -> String {
    let hash = blake3::hash(bytes);
    bytes_to_hex(hash.as_bytes())
}

/// Access canonical little-endian bytes of a `PixelBuffer` without heap allocation on
/// little-endian targets (`x86_64`, `aarch64`, `wasm32`) via safe `bytemuck::cast_slice`.
fn with_canonical_le_bytes<R>(buf: &PixelBuffer, f: impl FnOnce(&[u8]) -> R) -> R {
    #[cfg(target_endian = "little")]
    {
        let bytes: &[u8] = match buf {
            PixelBuffer::U8(v) => v.as_slice(),
            PixelBuffer::U16(v) => bytemuck::cast_slice(v.as_slice()),
            PixelBuffer::I16(v) => bytemuck::cast_slice(v.as_slice()),
            PixelBuffer::F32(v) => bytemuck::cast_slice(v.as_slice()),
        };
        f(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let le = buf.to_le_bytes();
        f(&le)
    }
}

fn pixel_type_tag(pt: PixelType) -> &'static str {
    match pt {
        PixelType::U8 => "u8",
        PixelType::U12 => "u12",
        PixelType::U16 => "u16",
        PixelType::I16 => "i16",
        PixelType::F16 => "f16",
        PixelType::F32 => "f32",
        PixelType::F64 => "f64",
    }
}

fn update_both_bytes(sha: &mut Sha256, b3: &mut blake3::Hasher, bytes: &[u8]) {
    sha.update(bytes);
    b3.update(bytes);
}

fn update_both_len_prefixed(sha: &mut Sha256, b3: &mut blake3::Hasher, bytes: &[u8]) {
    let len_le = (bytes.len() as u64).to_le_bytes();
    update_both_bytes(sha, b3, &len_le);
    update_both_bytes(sha, b3, bytes);
}

fn update_both_opt_f64(sha: &mut Sha256, b3: &mut blake3::Hasher, val: Option<f64>) {
    match val {
        None => update_both_bytes(sha, b3, &[0u8]),
        Some(v) => {
            update_both_bytes(sha, b3, &[1u8]);
            // Canonicalize -0.0 to +0.0 and all NaN payloads to a single bit pattern.
            let canon_bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else if v.is_nan() {
                f64::NAN.to_bits()
            } else {
                v.to_bits()
            };
            update_both_bytes(sha, b3, &canon_bits.to_le_bytes());
        }
    }
}

fn constant_time_eq32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Per-plane cryptographic digest entry inside a multi-plane `RawProvenance`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaneProvenance {
    pub c: usize,
    pub z: usize,
    pub t: usize,
    pub width: u32,
    pub height: u32,
    pub dtype: String,
    pub byte_len: usize,
    pub sha256: String,
    pub blake3: String,
}

/// Immutable cryptographic provenance seal for a raw pixel buffer or multi-plane image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawProvenance {
    pub sha256: String,
    pub blake3: String,
    pub byte_len: usize,
    pub dtype: String,
    pub plane_hashes: Vec<PlaneProvenance>,
}

/// Hash a single canonical little-endian `PixelBuffer` with both SHA-256 and BLAKE3.
pub fn hash_pixel_buffer(buf: &PixelBuffer) -> RawProvenance {
    with_canonical_le_bytes(buf, |le| RawProvenance {
        sha256: hash_bytes_sha256(le),
        blake3: hash_bytes_blake3(le),
        byte_len: le.len(),
        dtype: buf.dtype_name().to_string(),
        plane_hashes: Vec::new(),
    })
}

/// Hash all planes of a `DecodedImage` in canonical `(t, c, z)` order using length-prefixed
/// domain framing over pixel buffers, physical calibration, effective bit depth, source pixel
/// type, and linearization metadata, returning both overall and per-plane digests.
pub fn hash_decoded_image(img: &DecodedImage) -> RawProvenance {
    let mut indices: Vec<usize> = (0..img.planes.len()).collect();
    indices.sort_by_key(|&i| {
        let p = &img.planes[i];
        (
            p.t,
            p.c,
            p.z,
            p.width,
            p.height,
            p.effective_bit_depth,
            p.pixels.dtype_name(),
        )
    });

    let mut sha_all = Sha256::new();
    let mut blake_all = blake3::Hasher::new();
    update_both_bytes(&mut sha_all, &mut blake_all, b"PIXELOLOGY_RAW_IMAGE_V2\0");

    // Seal image-level bit-depth, source pixel type, calibration, and linearization metadata
    // so tampering physical scale or bit depth invalidates the provenance digest.
    update_both_len_prefixed(
        &mut sha_all,
        &mut blake_all,
        pixel_type_tag(img.source_pixel_type).as_bytes(),
    );
    update_both_bytes(&mut sha_all, &mut blake_all, &[img.effective_bit_depth]);
    update_both_opt_f64(&mut sha_all, &mut blake_all, img.calibration.size_x);
    update_both_opt_f64(&mut sha_all, &mut blake_all, img.calibration.size_y);
    update_both_opt_f64(&mut sha_all, &mut blake_all, img.calibration.size_z);
    update_both_opt_f64(
        &mut sha_all,
        &mut blake_all,
        img.calibration.time_increment_s,
    );
    update_both_len_prefixed(
        &mut sha_all,
        &mut blake_all,
        img.calibration.unit.as_bytes(),
    );
    update_both_len_prefixed(
        &mut sha_all,
        &mut blake_all,
        img.calibration.source.as_bytes(),
    );
    match &img.linearization_applied {
        None => update_both_bytes(&mut sha_all, &mut blake_all, &[0u8]),
        Some(lin) => {
            update_both_bytes(&mut sha_all, &mut blake_all, &[1u8]);
            update_both_len_prefixed(&mut sha_all, &mut blake_all, lin.as_bytes());
        }
    }
    update_both_bytes(
        &mut sha_all,
        &mut blake_all,
        &(indices.len() as u64).to_le_bytes(),
    );

    let mut total_bytes: usize = 0;
    let mut plane_hashes = Vec::with_capacity(indices.len());
    let dtype = indices
        .first()
        .map(|&i| img.planes[i].pixels.dtype_name().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    for idx in indices {
        let plane = &img.planes[idx];
        let (p_sha, p_blake, plane_byte_len) = with_canonical_le_bytes(&plane.pixels, |le| {
            let p_sha = hash_bytes_sha256(le);
            let p_blake = hash_bytes_blake3(le);

            update_both_bytes(&mut sha_all, &mut blake_all, b"PLANE_V2\0");
            update_both_bytes(
                &mut sha_all,
                &mut blake_all,
                &(plane.t as u64).to_le_bytes(),
            );
            update_both_bytes(
                &mut sha_all,
                &mut blake_all,
                &(plane.c as u64).to_le_bytes(),
            );
            update_both_bytes(
                &mut sha_all,
                &mut blake_all,
                &(plane.z as u64).to_le_bytes(),
            );
            update_both_bytes(&mut sha_all, &mut blake_all, &plane.width.to_le_bytes());
            update_both_bytes(&mut sha_all, &mut blake_all, &plane.height.to_le_bytes());
            update_both_bytes(
                &mut sha_all,
                &mut blake_all,
                &plane.samples_per_pixel.to_le_bytes(),
            );
            update_both_len_prefixed(
                &mut sha_all,
                &mut blake_all,
                pixel_type_tag(plane.source_pixel_type).as_bytes(),
            );
            update_both_bytes(&mut sha_all, &mut blake_all, &[plane.effective_bit_depth]);
            update_both_len_prefixed(
                &mut sha_all,
                &mut blake_all,
                plane.pixels.dtype_name().as_bytes(),
            );
            update_both_len_prefixed(&mut sha_all, &mut blake_all, le);

            (p_sha, p_blake, le.len())
        });
        total_bytes = total_bytes.saturating_add(plane_byte_len);

        plane_hashes.push(PlaneProvenance {
            c: plane.c,
            z: plane.z,
            t: plane.t,
            width: plane.width,
            height: plane.height,
            dtype: plane.pixels.dtype_name().to_string(),
            byte_len: plane_byte_len,
            sha256: p_sha,
            blake3: p_blake,
        });
    }

    RawProvenance {
        sha256: bytes_to_hex(sha_all.finalize().as_slice()),
        blake3: bytes_to_hex(blake_all.finalize().as_bytes()),
        byte_len: total_bytes,
        dtype,
        plane_hashes,
    }
}

/// Verify that a `PixelBuffer` matches a previously sealed `RawProvenance`.
pub fn verify_pixel_buffer(buf: &PixelBuffer, expected: &RawProvenance) -> bool {
    let actual = hash_pixel_buffer(buf);
    actual.sha256 == expected.sha256
        && actual.blake3 == expected.blake3
        && actual.byte_len == expected.byte_len
        && actual.dtype == expected.dtype
}

/// Verify that a `DecodedImage` matches a previously sealed `RawProvenance`.
pub fn verify_decoded_image(img: &DecodedImage, expected: &RawProvenance) -> bool {
    let actual = hash_decoded_image(img);
    actual == *expected
}

// ---------------------------------------------------------------------------
// Canonical OME-Zarr Chunk Manifest SHA-256 + BLAKE3 Merkle Root
// ---------------------------------------------------------------------------

/// Single chunk or metadata file descriptor inside an OME-Zarr store manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkEntry {
    pub path: String,
    pub byte_len: u64,
    pub sha256: String,
    pub blake3: String,
}

impl ChunkEntry {
    /// Construct a `ChunkEntry` directly from raw chunk bytes.
    pub fn from_bytes(path: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            path: path.into(),
            byte_len: bytes.len() as u64,
            sha256: hash_bytes_sha256(bytes),
            blake3: hash_bytes_blake3(bytes),
        }
    }

    /// Length-prefixed injective canonical encoding (immune to `\t`, `\n`, `\0` delimiter collisions).
    fn canonical_bytes(&self) -> Vec<u8> {
        let cap = 8 + self.path.len() + 8 + 8 + self.sha256.len() + 8 + self.blake3.len();
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&(self.path.len() as u64).to_le_bytes());
        out.extend_from_slice(self.path.as_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.extend_from_slice(&(self.sha256.len() as u64).to_le_bytes());
        out.extend_from_slice(self.sha256.as_bytes());
        out.extend_from_slice(&(self.blake3.len() as u64).to_le_bytes());
        out.extend_from_slice(self.blake3.as_bytes());
        out
    }
}

/// Canonical manifest and binary Merkle root summary for chunked OME-Zarr pyramids.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkMerkleManifest {
    pub chunk_count: usize,
    pub total_bytes: u64,
    pub canonical_manifest_sha256: String,
    pub merkle_root_blake3: String,
    pub merkle_root_sha256: String,
    pub entries: Vec<ChunkEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleSibling {
    pub hash_hex: String,
    /// `true` if this sibling sits on the right of the current node; `false` if on the left.
    pub is_right: bool,
}

/// $O(\log N)$ BLAKE3 Merkle inclusion proof for a single chunk in an OME-Zarr pyramid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkInclusionProof {
    pub entry: ChunkEntry,
    pub leaf_index: usize,
    #[serde(default)]
    pub total_leaves: usize,
    pub siblings: Vec<MerkleSibling>,
}

fn merkle_leaf_blake3(leaf_index: usize, entry: &ChunkEntry) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x00]);
    h.update(&(leaf_index as u64).to_le_bytes());
    h.update(&entry.canonical_bytes());
    *h.finalize().as_bytes()
}

fn merkle_node_blake3(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x01]);
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

fn merkle_promote_blake3(lone_child: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x02]);
    h.update(lone_child);
    *h.finalize().as_bytes()
}

fn merkle_root_commit_blake3(total_leaves: usize, top: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x03]);
    h.update(&(total_leaves as u64).to_le_bytes());
    h.update(top);
    *h.finalize().as_bytes()
}

fn merkle_leaf_sha256(leaf_index: usize, entry: &ChunkEntry) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x00]);
    h.update((leaf_index as u64).to_le_bytes());
    h.update(entry.canonical_bytes());
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_slice());
    out
}

fn merkle_node_sha256(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x01]);
    h.update(left);
    h.update(right);
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_slice());
    out
}

fn merkle_promote_sha256(lone_child: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x02]);
    h.update(lone_child);
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_slice());
    out
}

fn merkle_root_commit_sha256(total_leaves: usize, top: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x03]);
    h.update((total_leaves as u64).to_le_bytes());
    h.update(top);
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_slice());
    out
}

fn canonicalize_entries(entries: &[ChunkEntry]) -> Vec<ChunkEntry> {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.byte_len.cmp(&b.byte_len))
            .then_with(|| a.sha256.cmp(&b.sha256))
            .then_with(|| a.blake3.cmp(&b.blake3))
    });
    sorted
}

/// Compute the canonical chunk manifest SHA-256 and balanced binary BLAKE3 + SHA-256
/// Merkle roots over a set of OME-Zarr chunks (order-independent input).
pub fn compute_chunk_merkle_root(entries: &[ChunkEntry]) -> ChunkMerkleManifest {
    let sorted = canonicalize_entries(entries);
    let mut manifest_sha = Sha256::new();
    manifest_sha.update(b"PIXELOLOGY_CHUNK_MANIFEST_V2\0");
    manifest_sha.update((sorted.len() as u64).to_le_bytes());
    let mut total_bytes: u64 = 0;

    for e in &sorted {
        manifest_sha.update(e.canonical_bytes());
        total_bytes = total_bytes.saturating_add(e.byte_len);
    }
    let canonical_manifest_sha256 = bytes_to_hex(manifest_sha.finalize().as_slice());

    if sorted.is_empty() {
        let empty_b3 = merkle_root_commit_blake3(0, &[0u8; 32]);
        let empty_sha = merkle_root_commit_sha256(0, &[0u8; 32]);
        return ChunkMerkleManifest {
            chunk_count: 0,
            total_bytes: 0,
            canonical_manifest_sha256,
            merkle_root_blake3: bytes_to_hex(&empty_b3),
            merkle_root_sha256: bytes_to_hex(&empty_sha),
            entries: sorted,
        };
    }

    let total_leaves = sorted.len();
    let mut level_b3: Vec<[u8; 32]> = sorted
        .iter()
        .enumerate()
        .map(|(idx, e)| merkle_leaf_blake3(idx, e))
        .collect();
    let mut level_sha: Vec<[u8; 32]> = sorted
        .iter()
        .enumerate()
        .map(|(idx, e)| merkle_leaf_sha256(idx, e))
        .collect();

    while level_b3.len() > 1 {
        let mut next_b3 = Vec::with_capacity(level_b3.len().div_ceil(2));
        let mut next_sha = Vec::with_capacity(level_sha.len().div_ceil(2));
        let mut i = 0;
        while i < level_b3.len() {
            if i + 1 < level_b3.len() {
                next_b3.push(merkle_node_blake3(&level_b3[i], &level_b3[i + 1]));
                next_sha.push(merkle_node_sha256(&level_sha[i], &level_sha[i + 1]));
            } else {
                // Domain-separated unary promotion prevents both odd-duplication (CVE-2012-2459)
                // and depth-shorter subtree forgery.
                next_b3.push(merkle_promote_blake3(&level_b3[i]));
                next_sha.push(merkle_promote_sha256(&level_sha[i]));
            }
            i += 2;
        }
        level_b3 = next_b3;
        level_sha = next_sha;
    }

    let root_b3 = merkle_root_commit_blake3(total_leaves, &level_b3[0]);
    let root_sha = merkle_root_commit_sha256(total_leaves, &level_sha[0]);

    ChunkMerkleManifest {
        chunk_count: total_leaves,
        total_bytes,
        canonical_manifest_sha256,
        merkle_root_blake3: bytes_to_hex(&root_b3),
        merkle_root_sha256: bytes_to_hex(&root_sha),
        entries: sorted,
    }
}

/// Generate an $O(\log N)$ BLAKE3 Merkle inclusion proof for `target_path`.
pub fn compute_chunk_inclusion_proof(
    entries: &[ChunkEntry],
    target_path: &str,
) -> Option<ChunkInclusionProof> {
    let sorted = canonicalize_entries(entries);
    let total_leaves = sorted.len();
    let leaf_index = sorted.iter().position(|e| e.path == target_path)?;
    let entry = sorted[leaf_index].clone();

    let mut level: Vec<[u8; 32]> = sorted
        .iter()
        .enumerate()
        .map(|(idx, e)| merkle_leaf_blake3(idx, e))
        .collect();
    let mut idx = leaf_index;
    let mut siblings = Vec::new();

    while level.len() > 1 {
        let is_even = idx % 2 == 0;
        if is_even {
            if idx + 1 < level.len() {
                siblings.push(MerkleSibling {
                    hash_hex: bytes_to_hex(&level[idx + 1]),
                    is_right: true,
                });
            }
            // Else lone odd node is promoted via domain-separated `0x02`; emit no sibling.
        } else {
            siblings.push(MerkleSibling {
                hash_hex: bytes_to_hex(&level[idx - 1]),
                is_right: false,
            });
        }

        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                next.push(merkle_node_blake3(&level[i], &level[i + 1]));
            } else {
                next.push(merkle_promote_blake3(&level[i]));
            }
            i += 2;
        }
        level = next;
        idx /= 2;
    }

    Some(ChunkInclusionProof {
        entry,
        leaf_index,
        total_leaves,
        siblings,
    })
}

fn hex_to_array32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Verify an $O(\log N)$ BLAKE3 Merkle inclusion proof against a manifest's `merkle_root_blake3`.
pub fn verify_chunk_inclusion_proof(
    proof: &ChunkInclusionProof,
    expected_root_blake3: &str,
) -> bool {
    if proof.total_leaves == 0 || proof.leaf_index >= proof.total_leaves {
        return false;
    }
    let Some(expected_bytes) = hex_to_array32(expected_root_blake3) else {
        return false;
    };
    let mut acc = merkle_leaf_blake3(proof.leaf_index, &proof.entry);
    let mut cur_idx = proof.leaf_index;
    let mut cur_len = proof.total_leaves;
    let mut sib_cursor = 0usize;

    while cur_len > 1 {
        let is_even = cur_idx % 2 == 0;
        let has_partner = !is_even || (cur_idx + 1 < cur_len);
        if has_partner {
            let Some(sib) = proof.siblings.get(sib_cursor) else {
                return false;
            };
            if sib.is_right != is_even {
                return false;
            }
            let Some(sib_bytes) = hex_to_array32(&sib.hash_hex) else {
                return false;
            };
            acc = if sib.is_right {
                merkle_node_blake3(&acc, &sib_bytes)
            } else {
                merkle_node_blake3(&sib_bytes, &acc)
            };
            sib_cursor += 1;
        } else {
            acc = merkle_promote_blake3(&acc);
        }
        cur_idx /= 2;
        cur_len = cur_len.div_ceil(2);
    }

    if sib_cursor != proof.siblings.len() {
        return false;
    }
    let root = merkle_root_commit_blake3(proof.total_leaves, &acc);
    constant_time_eq32(&root, &expected_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pixel_buffer_provenance_and_tamper_detection() {
        let buf = PixelBuffer::U16(vec![100, 200, 300, 65535]);
        let prov = hash_pixel_buffer(&buf);
        assert_eq!(prov.sha256.len(), 64);
        assert_eq!(prov.blake3.len(), 64);
        assert_eq!(prov.byte_len, 8);
        assert!(verify_pixel_buffer(&buf, &prov));

        let tampered = PixelBuffer::U16(vec![100, 200, 301, 65535]);
        assert!(!verify_pixel_buffer(&tampered, &prov));
    }

    #[test]
    fn test_chunk_merkle_root_order_independence_and_inclusion_proof() {
        let c1 = ChunkEntry::from_bytes("0/c/0/0/0", b"tile-zero-data");
        let c2 = ChunkEntry::from_bytes("0/c/0/0/1", b"tile-one-data");
        let c3 = ChunkEntry::from_bytes("zarr.json", br#"{"zarr_format":3}"#);
        let c4 = ChunkEntry::from_bytes("1/c/0/0/0", b"coarse-tile-0");
        let c5 = ChunkEntry::from_bytes("1/c/0/0/1", b"coarse-tile-1");

        let m1 = compute_chunk_merkle_root(&[
            c1.clone(),
            c2.clone(),
            c3.clone(),
            c4.clone(),
            c5.clone(),
        ]);
        let m2 = compute_chunk_merkle_root(&[
            c5.clone(),
            c3.clone(),
            c1.clone(),
            c4.clone(),
            c2.clone(),
        ]);
        assert_eq!(m1, m2);
        assert_eq!(m1.chunk_count, 5);

        for path in [
            "0/c/0/0/0",
            "0/c/0/0/1",
            "1/c/0/0/0",
            "1/c/0/0/1",
            "zarr.json",
        ] {
            let proof = compute_chunk_inclusion_proof(&m1.entries, path).unwrap();
            assert!(verify_chunk_inclusion_proof(&proof, &m1.merkle_root_blake3));
        }

        let mut bad_proof = compute_chunk_inclusion_proof(&m1.entries, "zarr.json").unwrap();
        bad_proof.entry.byte_len += 1;
        assert!(!verify_chunk_inclusion_proof(
            &bad_proof,
            &m1.merkle_root_blake3
        ));
    }
}
