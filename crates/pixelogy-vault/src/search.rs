use crate::embedding::{cosine_similarity_64, l2_normalize_64, EMBEDDING_DIM};
use crate::error::VaultError;
use crate::indexer::VaultIndex;
use crate::store::VaultEntryMetadata;
use pixelogy_codecs::types::DetectedFormat;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Structured Spotlight metadata query filter for `VaultIndex::search_metadata`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MetadataQuery {
    pub formats: Option<Vec<DetectedFormat>>,
    pub min_width: Option<u32>,
    pub max_width: Option<u32>,
    pub min_height: Option<u32>,
    pub max_height: Option<u32>,
    pub min_channels: Option<usize>,
    pub max_channels: Option<usize>,
    pub min_pixel_size_um: Option<f64>,
    pub max_pixel_size_um: Option<f64>,
    pub min_saturation_fraction: Option<f64>,
    pub max_saturation_fraction: Option<f64>,
    pub filename_regex: Option<String>,
    pub folder_prefix: Option<String>,
    pub limit: Option<usize>,
}

/// Ranked result from `VaultIndex::search_similar_patches`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimilarPatchHit {
    pub entry_id: String,
    pub path: String,
    pub relative_path: String,
    pub folder_group: String,
    pub is_full_image: bool,
    pub patch_x: u32,
    pub patch_y: u32,
    pub patch_width: u32,
    pub patch_height: u32,
    pub cosine_similarity: f32,
}

impl VaultIndex {
    /// Fast structured metadata search over indexed lab microscopy files.
    pub fn search_metadata(
        &self,
        query: &MetadataQuery,
    ) -> Result<Vec<VaultEntryMetadata>, VaultError> {
        let compiled_re = match &query.filename_regex {
            Some(pat) => Some(Regex::new(pat).map_err(|e| {
                VaultError::InvalidQuery(format!("Invalid filename regex '{pat}': {e}"))
            })?),
            None => None,
        };

        let mut results: Vec<VaultEntryMetadata> = self
            .entries
            .iter()
            .filter(|e| {
                if let Some(ref fmts) = query.formats {
                    if !fmts.contains(&e.format) {
                        return false;
                    }
                }
                if let Some(min_w) = query.min_width {
                    if e.width < min_w {
                        return false;
                    }
                }
                if let Some(max_w) = query.max_width {
                    if e.width > max_w {
                        return false;
                    }
                }
                if let Some(min_h) = query.min_height {
                    if e.height < min_h {
                        return false;
                    }
                }
                if let Some(max_h) = query.max_height {
                    if e.height > max_h {
                        return false;
                    }
                }
                if let Some(min_c) = query.min_channels {
                    if e.channels < min_c {
                        return false;
                    }
                }
                if let Some(max_c) = query.max_channels {
                    if e.channels > max_c {
                        return false;
                    }
                }
                if let Some(min_px) = query.min_pixel_size_um {
                    match e.pixel_size_x_um {
                        Some(v) if v >= min_px => {}
                        _ => return false,
                    }
                }
                if let Some(max_px) = query.max_pixel_size_um {
                    match e.pixel_size_x_um {
                        Some(v) if v <= max_px => {}
                        _ => return false,
                    }
                }
                if let Some(min_sat) = query.min_saturation_fraction {
                    if e.saturated_fraction < min_sat {
                        return false;
                    }
                }
                if let Some(max_sat) = query.max_saturation_fraction {
                    if e.saturated_fraction > max_sat {
                        return false;
                    }
                }
                if let Some(ref prefix) = query.folder_prefix {
                    if !e.relative_path.starts_with(prefix) && e.folder_group != *prefix {
                        return false;
                    }
                }
                if let Some(ref re) = compiled_re {
                    if !re.is_match(&e.filename) && !re.is_match(&e.relative_path) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        results.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        if let Some(limit) = query.limit {
            results.truncate(limit);
        }
        Ok(results)
    }

    /// Exact L2-normalized cosine similarity retrieval over compact 64-dim whole-image and
    /// patch morphology embeddings (designed for `< 20 ms` across thousands of vault patches).
    pub fn search_similar_patches(
        &self,
        query_embedding: &[f32],
        top_k: usize,
    ) -> Result<Vec<SimilarPatchHit>, VaultError> {
        if query_embedding.len() != EMBEDDING_DIM {
            return Err(VaultError::InvalidQuery(format!(
                "Query embedding must have length {EMBEDDING_DIM}, got {}",
                query_embedding.len()
            )));
        }
        if top_k == 0 || self.flat_vectors.is_empty() {
            return Ok(Vec::new());
        }

        let mut q = [0.0_f32; EMBEDDING_DIM];
        q.copy_from_slice(query_embedding);
        if !l2_normalize_64(&mut q) {
            return Err(VaultError::InvalidQuery(
                "Query embedding must be finite and have non-zero L2 norm".to_string(),
            ));
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.flat_vectors.len());
        for (vec_idx, row) in self.flat_vectors.iter().enumerate() {
            let sim = cosine_similarity_64(&q, &row.embedding);
            scored.push((vec_idx, sim));
        }

        scored.sort_by(|&(ia, sa), &(ib, sb)| {
            sb.total_cmp(&sa).then_with(|| {
                let ra = &self.flat_vectors[ia];
                let rb = &self.flat_vectors[ib];
                let ea = &self.entries[ra.entry_idx];
                let eb = &self.entries[rb.entry_idx];
                ea.entry_id
                    .cmp(&eb.entry_id)
                    .then_with(|| rb.is_full_image.cmp(&ra.is_full_image))
                    .then_with(|| ra.x.cmp(&rb.x))
                    .then_with(|| ra.y.cmp(&rb.y))
                    .then_with(|| Ordering::Equal)
            })
        });

        let mut out = Vec::with_capacity(top_k.min(scored.len()));
        for (vec_idx, sim) in scored.into_iter().take(top_k) {
            let row = &self.flat_vectors[vec_idx];
            let entry = &self.entries[row.entry_idx];
            out.push(SimilarPatchHit {
                entry_id: entry.entry_id.clone(),
                path: entry.path.clone(),
                relative_path: entry.relative_path.clone(),
                folder_group: entry.folder_group.clone(),
                is_full_image: row.is_full_image,
                patch_x: row.x,
                patch_y: row.y,
                patch_width: row.width,
                patch_height: row.height,
                cosine_similarity: sim,
            });
        }
        Ok(out)
    }
}
