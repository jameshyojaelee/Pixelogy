use thiserror::Error;

/// Unified error type for the deterministic `pixelogy-engine` compute kernel.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum EngineError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: String, actual: String },

    #[error("empty data: {0}")]
    EmptyData(String),

    #[error("DAG firewall violation: {0}")]
    DagFirewallViolation(String),

    #[error("forbidden pixel-retouching operation: {0}")]
    ForbiddenOperation(String),

    #[error("numerical error: {0}")]
    NumericalError(String),

    #[error("unknown fixture: {0}")]
    FixtureNotFound(String),

    #[error("calibration error: {0}")]
    CalibrationError(String),
}

pub type EngineResult<T> = Result<T, EngineError>;
