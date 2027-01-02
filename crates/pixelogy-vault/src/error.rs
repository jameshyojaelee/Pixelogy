use thiserror::Error;

/// Error variants for `pixelogy-vault` indexing, persistence, search, and duplication guarding.
#[derive(Debug, Error)]
pub enum VaultError {
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Invalid search query: {0}")]
    InvalidQuery(String),

    #[error("Corrupt or incompatible vault store: {0}")]
    CorruptStore(String),

    #[error("Codec error: {0}")]
    Codec(#[from] pixelogy_codecs::CodecError),

    #[error("Engine error: {0}")]
    Engine(#[from] pixelogy_engine::EngineError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
