#![forbid(unsafe_code)]

use clap::Parser;
use pixelogy_serve::{
    start_server, ServerConfig, DEFAULT_BIND_ADDR, DEFAULT_MAX_CATALOG_DEPTH,
    DEFAULT_TILE_CACHE_MB,
};
use std::net::SocketAddr;
use std::path::PathBuf;

/// Single-binary zero-admin read-only lab NAS tile & OME-Zarr HTTP server for Pixelogy.
#[derive(Debug, Parser)]
#[command(name = "pixelogy-serve", version, about)]
struct Cli {
    /// Read-only root directory of microscopy datasets (e.g. /mnt/lab-nas).
    #[arg(long)]
    root: PathBuf,

    /// Socket address to bind (defaults to loopback 127.0.0.1:47860 for security).
    #[arg(long, default_value = DEFAULT_BIND_ADDR)]
    bind: SocketAddr,

    /// Optional Bearer authentication token (constant-time verified).
    #[arg(long, env = "PIXELOGY_SERVE_TOKEN")]
    token: Option<String>,

    /// Maximum bounded LRU pyramid tile cache size in MiB.
    #[arg(long, default_value_t = DEFAULT_TILE_CACHE_MB)]
    cache_mb: usize,

    /// Maximum recursive directory walk depth during catalog discovery.
    #[arg(long, default_value_t = DEFAULT_MAX_CATALOG_DEPTH)]
    max_catalog_depth: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let mut cfg = ServerConfig::new(cli.root)
        .with_bind(cli.bind)
        .with_tile_cache_bytes(cli.cache_mb.saturating_mul(1024 * 1024).max(1))
        .with_max_catalog_depth(cli.max_catalog_depth);
    if let Some(tok) = cli.token {
        cfg = cfg.with_token(tok);
    }

    let handle = start_server(cfg).await?;
    eprintln!(
        "pixelogy-serve v{} listening on http://{} (read-only)",
        env!("CARGO_PKG_VERSION"),
        handle.local_addr()
    );

    tokio::signal::ctrl_c().await?;
    eprintln!("Shutting down pixelogy-serve...");
    let join = handle.shutdown();
    let _ = join.await;
    Ok(())
}
