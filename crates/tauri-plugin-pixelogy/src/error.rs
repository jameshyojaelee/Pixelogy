use pixelogy_codecs::CodecError;
use pixelogy_engine::EngineError;
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PluginError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("Engine error: {0}")]
    Engine(#[from] EngineError),
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Asset not found: {0}")]
    NotFound(String),
    #[error("Invalid request: {0}")]
    BadRequest(String),
    #[error("Privacy policy blocked action: {0}")]
    PrivacyBlocked(String),
    #[error("Plugin error: {0}")]
    ToolError(String),
}

impl Serialize for PluginError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}
