use crate::types::DetectedFormat;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid file magic or unrecognized container")]
    InvalidMagic,

    #[error("Malformed header: {0}")]
    MalformedHeader(String),

    #[error("Unsupported compression scheme (tag value {0})")]
    UnsupportedCompression(u16),

    #[error("Unsupported format or encoding: {0}")]
    UnsupportedFormat(String),

    #[error("XML parse error: {0}")]
    XmlParse(String),

    #[error("ZIP archive error: {0}")]
    Zip(String),

    #[error("Zarr error: {0}")]
    Zarr(String),

    #[error("Coordinate or buffer access out of bounds")]
    OutOfBounds,

    #[error("External bridge required for {format:?}: {recommendation}")]
    ExternalBridgeRequired {
        format: DetectedFormat,
        recommendation: String,
    },
}
