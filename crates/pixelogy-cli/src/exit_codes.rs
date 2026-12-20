//! Deterministic exit codes matching `@pixelogy/cli` for Slurm/Nextflow/Snakemake pipelines.

/// Command succeeded cleanly (0 integrity errors, or `--allow-flagged` passed).
pub const EXIT_OK: i32 = 0;

/// Invalid CLI usage, unrecognized arguments, unknown fixture/mode, or invalid JSON schema.
pub const EXIT_USAGE_OR_SCHEMA: i32 = 2;

/// File I/O failure, unsupported/corrupted bio-imaging format, or external bridge required.
pub const EXIT_FORMAT_OR_IO: i32 = 3;

/// Reviewer #2 integrity, saturation, or pseudoreplication blocker (overrideable via `--allow-flagged`).
pub const EXIT_INTEGRITY_BLOCKER: i32 = 4;

/// Local `:47851` Open BioSuite bridge unavailable.
pub const EXIT_BRIDGE_UNAVAILABLE: i32 = 5;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("Usage/schema error: {0}")]
    UsageOrSchema(String),

    #[error("Format/I/O error: {0}")]
    FormatOrIo(String),

    #[error("Integrity blocker: {0}")]
    IntegrityBlocker(String),

    #[error("Bridge unavailable: {0}")]
    BridgeUnavailable(String),
}

impl CliError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::UsageOrSchema(_) => EXIT_USAGE_OR_SCHEMA,
            Self::FormatOrIo(_) => EXIT_FORMAT_OR_IO,
            Self::IntegrityBlocker(_) => EXIT_INTEGRITY_BLOCKER,
            Self::BridgeUnavailable(_) => EXIT_BRIDGE_UNAVAILABLE,
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::FormatOrIo(err.to_string())
    }
}

impl From<pixelogy_codecs::CodecError> for CliError {
    fn from(err: pixelogy_codecs::CodecError) -> Self {
        Self::FormatOrIo(err.to_string())
    }
}

impl From<pixelogy_engine::EngineError> for CliError {
    fn from(err: pixelogy_engine::EngineError) -> Self {
        match err {
            pixelogy_engine::EngineError::InvalidInput(msg) => Self::UsageOrSchema(msg),
            other => Self::FormatOrIo(other.to_string()),
        }
    }
}

impl From<serde_json::Error> for CliError {
    fn from(err: serde_json::Error) -> Self {
        Self::UsageOrSchema(err.to_string())
    }
}
