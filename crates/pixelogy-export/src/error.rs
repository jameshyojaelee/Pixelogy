use thiserror::Error;

/// Unified error type for `pixelogy-export` publication figure serialization.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum ExportError {
    #[error("invalid figure scene: {0}")]
    InvalidScene(String),

    #[error("SVG/raster render error: {0}")]
    RenderError(String),

    #[error("PDF serialization error: {0}")]
    PdfError(String),

    #[error("TIFF encoding error: {0}")]
    TiffError(String),

    #[error("PNG encoding error: {0}")]
    PngError(String),

    #[error("journal preflight failed: {0}")]
    PreflightError(String),
}

pub type ExportResult<T> = Result<T, ExportError>;
