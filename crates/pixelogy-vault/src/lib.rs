//! `pixelogy-vault`: Local "Spotlight for Raw Microscopy" Bio-Image Vault &
//! Pre-Submission Lab-Wide Cross-Paper Duplication Shield.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, zero external daemon, zero cloud uploads:
//! - Incremental directory indexer (`VaultIndex::index_directory`) persisting to
//!   `vault.json` + compact binary `vault.bin`
//! - Fast structured metadata queries (`VaultIndex::search_metadata`)
//! - Sub-20ms 64-dim visual morphology similarity retrieval (`VaultIndex::search_similar_patches`)
//! - Pre-submission lab-wide cross-paper duplication guard (`VaultIndex::check_draft_against_vault`)

#![forbid(unsafe_code)]

pub mod embedding;
pub mod error;
pub mod guard;
pub mod indexer;
pub mod phash;
pub mod search;
pub mod store;

pub use embedding::{
    compute_morphology_embedding, compute_morphology_embedding_from_plane, cosine_similarity_64,
    decoded_image_to_grayscale, extract_vault_embeddings_from_plane, l2_normalize_64,
    VaultPatchEmbedding, EMBEDDING_DIM,
};
pub use error::VaultError;
pub use guard::{
    DraftFigureInput, DuplicationGuardOptions, DuplicationGuardReport, VaultDuplicationFinding,
};
pub use indexer::{IndexReport, VaultIndex, MAX_PREVIEW_DIM};
pub use phash::{
    dihedral_lowfreq24, dihedral_phash64, extract_multiscale_tile_fingerprints, TileFingerprint,
    DEFAULT_PHASH_SCALES,
};
pub use search::{MetadataQuery, SimilarPatchHit};
pub use store::{
    VaultBinaryRecord, VaultEntryMetadata, VAULT_BIN_FILENAME, VAULT_JSON_FILENAME,
    VAULT_SCHEMA_VERSION,
};
