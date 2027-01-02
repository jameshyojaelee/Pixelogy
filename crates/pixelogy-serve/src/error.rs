use thiserror::Error;

/// Error variants returned by `pixelogy-serve` configuration, security, catalog, and HTTP layers.
#[derive(Debug, Error)]
pub enum ServeError {
    #[error("Invalid configuration: {0}")]
    Config(String),

    #[error("Path forbidden or outside root confinement: {0}")]
    Forbidden(String),

    #[error("Resource not found: {0}")]
    NotFound(String),

    #[error("Bad request: {0}")]
    BadRequest(String),

    #[error("Range not satisfiable (total_len={total_len})")]
    RangeNotSatisfiable { total_len: u64 },

    #[error("Codec error: {0}")]
    Codec(#[from] pixelogy_codecs::CodecError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
