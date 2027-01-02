//! `pixelogy-serve`: Single-Binary Zero-Admin Read-Only Lab NAS Tile & OME-Zarr Server.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, permissive-license HTTP server exposing:
//! - `GET /health`
//! - `GET /catalog`
//! - `GET /pyramid/{asset_id}/levels`
//! - `GET /pyramid/{asset_id}/{level}/{tx}/{ty}?tile_size=512` (100% wire-compatible with
//!   `bioimg://localhost/pyramid/...` headers & canonical little-endian pixel payloads)
//! - `GET /zarr/{asset_id}/{*key}` (OME-Zarr v0.4/v0.5 chunks & metadata with HTTP `Range`)

#![forbid(unsafe_code)]

pub mod cache;
pub mod catalog;
pub mod config;
pub mod error;
pub mod security;
pub mod server;

pub use cache::{CachedTile, TileCacheKey, TileCacheStats, TileLruCache};
pub use catalog::{AssetCatalog, CatalogAsset, CatalogEntry, RootStats};
pub use config::{
    ServerConfig, DEFAULT_BIND_ADDR, DEFAULT_MAX_CATALOG_DEPTH, DEFAULT_TILE_CACHE_MB,
};
pub use error::ServeError;
pub use security::{
    constant_time_eq, resolve_confined_subpath, url_path_has_traversal, verify_bearer_token,
};
pub use server::{
    start_server, CatalogResponse, HealthResponse, ServeHandle, ServerState, EXPOSED_PIXEL_HEADERS,
};
