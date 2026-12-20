use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DesktopError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Codec error: {0}")]
    Codec(#[from] pixelogy_codecs::CodecError),

    #[error("Engine error: {0}")]
    Engine(#[from] pixelogy_engine::EngineError),

    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("Asset not found: {0}")]
    NotFound(String),

    #[error("Invalid request: {0}")]
    BadRequest(String),

    #[error("Privacy policy blocked ({code}): {message}")]
    PrivacyBlocked { code: String, message: String },

    #[error("External tool error: {0}")]
    ToolError(String),
}

impl Serialize for DesktopError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}
