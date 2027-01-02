//! Error types for the Pixelogy Verified Figure Protocol (`pixelogy-verify`).

use thiserror::Error;

/// Errors returned by signing, canonicalization, and lossless format embedding/extraction.
#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("invalid hex in field `{field}`: {detail}")]
    InvalidHex { field: &'static str, detail: String },

    #[error("invalid key length: expected {expected} bytes, got {actual}")]
    InvalidKeyLength { expected: usize, actual: usize },

    #[error("invalid signature length: expected {expected} bytes, got {actual}")]
    InvalidSignatureLength { expected: usize, actual: usize },

    #[error("cryptographic error: {0}")]
    CryptoError(String),

    #[error("non-finite floating-point value in field `{field}`")]
    NonFiniteFloat { field: &'static str },

    #[error("invalid schema version: expected `{expected}`, got `{actual}`")]
    InvalidSchemaVersion { expected: String, actual: String },

    #[error("invalid {format} artifact: {detail}")]
    InvalidFormat {
        format: &'static str,
        detail: String,
    },

    #[error("JSON serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("I/O or decompression error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `pixelogy-verify`.
pub type VerifyResult<T> = Result<T, VerifyError>;
