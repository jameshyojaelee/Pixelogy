use crate::error::ServeError;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Default loopback bind address (`127.0.0.1:47860`) for secure zero-admin startup.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:47860";

/// Default bounded LRU pyramid tile cache size (256 MiB).
pub const DEFAULT_TILE_CACHE_MB: usize = 256;

/// Default maximum directory walk depth when cataloging `--root`.
pub const DEFAULT_MAX_CATALOG_DEPTH: usize = 16;

/// Maximum single Zarr object or range response payload size (256 MiB).
pub const MAX_ZARR_RESPONSE_BYTES: u64 = 256 * 1024 * 1024;

/// Runtime configuration for `pixelogy-serve`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Read-only root directory to serve.
    pub root: PathBuf,
    /// Socket address to bind (`127.0.0.1:47860` by default; `127.0.0.1:0` for ephemeral port).
    pub bind: SocketAddr,
    /// Optional Bearer authentication token verified in constant time.
    pub token: Option<String>,
    /// Maximum RAM budget (bytes) for the bounded LRU pyramid tile cache.
    pub tile_cache_max_bytes: usize,
    /// Maximum recursive directory walk depth during catalog discovery.
    pub max_catalog_depth: usize,
}

impl ServerConfig {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            bind: DEFAULT_BIND_ADDR
                .parse()
                .expect("DEFAULT_BIND_ADDR must be a valid SocketAddr"),
            token: None,
            tile_cache_max_bytes: DEFAULT_TILE_CACHE_MB * 1024 * 1024,
            max_catalog_depth: DEFAULT_MAX_CATALOG_DEPTH,
        }
    }

    pub fn with_bind(mut self, bind: SocketAddr) -> Self {
        self.bind = bind;
        self
    }

    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        let t = token.into();
        self.token = if t.is_empty() { None } else { Some(t) };
        self
    }

    pub fn with_tile_cache_bytes(mut self, max_bytes: usize) -> Self {
        self.tile_cache_max_bytes = max_bytes.max(1);
        self
    }

    pub fn with_max_catalog_depth(mut self, max_depth: usize) -> Self {
        self.max_catalog_depth = max_depth.max(1);
        self
    }

    /// Validate and canonicalize the configured root directory.
    pub fn canonical_root(&self) -> Result<PathBuf, ServeError> {
        let meta = std::fs::metadata(&self.root).map_err(|e| {
            ServeError::Config(format!(
                "Cannot access root directory '{}': {e}",
                self.root.display()
            ))
        })?;
        if !meta.is_dir() {
            return Err(ServeError::Config(format!(
                "Configured root '{}' is not a directory",
                self.root.display()
            )));
        }
        std::fs::canonicalize(&self.root).map_err(|e| {
            ServeError::Config(format!(
                "Cannot canonicalize root directory '{}': {e}",
                self.root.display()
            ))
        })
    }

    /// Returns true when the server listens solely on loopback (`127.0.0.1` / `::1`) and makes
    /// zero outbound network connections.
    pub fn is_loopback(&self) -> bool {
        self.bind.ip().is_loopback()
    }
}
