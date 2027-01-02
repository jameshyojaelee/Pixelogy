use crate::cache::{CachedTile, TileCacheKey, TileCacheStats, TileLruCache};
use crate::catalog::{AssetCatalog, CatalogEntry, RootStats};
use crate::config::{ServerConfig, MAX_ZARR_RESPONSE_BYTES};
use crate::error::ServeError;
use crate::security::{
    open_regular_file_nofollow, resolve_confined_subpath, url_path_has_traversal,
    validate_asset_id, verify_bearer_token, verify_confined_existing_path,
};
use bytes::Bytes;
use http::{header, Method, Request, Response, StatusCode};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use pixelogy_codecs::pyramid::{
    inspect_pyramid_levels_path, read_pyramid_tile_path, MAX_PYRAMID_TILE_SIZE,
};
use pixelogy_codecs::CodecError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::convert::Infallible;
use std::io::{Read, Seek, SeekFrom};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

/// Wire-compatible `Access-Control-Expose-Headers` matching `bioimg://localhost/pyramid/...`.
pub const EXPOSED_PIXEL_HEADERS: &str = "X-Pixelogy-Width, X-Pixelogy-Height, X-Pixelogy-Channels, X-Pixelogy-Dtype, X-Pixelogy-BitDepth, X-Pixelogy-Sha256, X-Pixelogy-SamplesPerPixel, X-Pixelogy-AssetId, X-Pixelogy-Level, X-Pixelogy-Downsample, X-Pixelogy-Cache";

/// Response payload for `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub version: String,
    pub read_only: bool,
    pub air_gapped: bool,
    pub auth_required: bool,
    pub root_stats: RootStats,
    pub tile_cache: TileCacheStats,
}

/// Response payload for `GET /catalog`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogResponse {
    pub version: String,
    pub asset_count: usize,
    pub assets: Vec<CatalogEntry>,
}

/// Shared immutable server state across connections.
#[derive(Debug, Clone)]
pub struct ServerState {
    pub catalog: Arc<AssetCatalog>,
    pub tile_cache: TileLruCache,
    pub token: Option<Arc<String>>,
    pub air_gapped: bool,
}

impl ServerState {
    pub fn from_config(config: &ServerConfig) -> Result<Self, ServeError> {
        let canonical_root = config.canonical_root()?;
        let catalog = AssetCatalog::scan(&canonical_root, config.max_catalog_depth)?;
        Ok(Self {
            catalog: Arc::new(catalog),
            tile_cache: TileLruCache::new(config.tile_cache_max_bytes),
            token: config.token.clone().map(Arc::new),
            air_gapped: config.is_loopback(),
        })
    }
}

/// Handle to a running `pixelogy-serve` HTTP server task (useful for embedding & tests).
pub struct ServeHandle {
    local_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: JoinHandle<()>,
}

impl ServeHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown(mut self) -> JoinHandle<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.join_handle
    }
}

/// Bind and launch `pixelogy-serve` on `config.bind` (supports `127.0.0.1:0` ephemeral binding).
pub async fn start_server(config: ServerConfig) -> Result<ServeHandle, ServeError> {
    let state = Arc::new(ServerState::from_config(&config)?);
    let listener = TcpListener::bind(config.bind).await?;
    let local_addr = listener.local_addr()?;
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

    let join_handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    break;
                }
                accept_res = listener.accept() => {
                    let Ok((stream, _peer)) = accept_res else {
                        continue;
                    };
                    let io = TokioIo::new(stream);
                    let conn_state = Arc::clone(&state);
                    tokio::spawn(async move {
                        let service = service_fn(move |req: Request<Incoming>| {
                            let st = Arc::clone(&conn_state);
                            async move {
                                Ok::<_, Infallible>(handle_request(st, req).await)
                            }
                        });
                        let _ = http1::Builder::new()
                            .keep_alive(true)
                            .serve_connection(io, service)
                            .await;
                    });
                }
            }
        }
    });

    Ok(ServeHandle {
        local_addr,
        shutdown_tx: Some(shutdown_tx),
        join_handle,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn json_response<T: Serialize>(status: StatusCode, payload: &T) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"error\":\"serialization failure\"}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-Content-Type-Options", "nosniff")
        .body(Full::new(Bytes::from(body)))
        .unwrap_or_else(|_| fallback_error_response())
}

fn error_response(status: StatusCode, message: &str) -> Response<Full<Bytes>> {
    let body = serde_json::json!({ "error": message }).to_string();
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-Content-Type-Options", "nosniff")
        .body(Full::new(Bytes::from(body)))
        .unwrap_or_else(|_| fallback_error_response())
}

fn unauthorized_response() -> Response<Full<Bytes>> {
    let body =
        serde_json::json!({ "error": "Unauthorized: valid Bearer token required" }).to_string();
    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::WWW_AUTHENTICATE, "Bearer realm=\"pixelogy-serve\"")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Full::new(Bytes::from(body)))
        .unwrap_or_else(|_| fallback_error_response())
}

fn fallback_error_response() -> Response<Full<Bytes>> {
    let mut r = Response::new(Full::new(Bytes::from_static(
        b"{\"error\":\"internal response builder failure\"}",
    )));
    *r.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    r
}

fn parse_query(query: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(q) = query else {
        return map;
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(k.to_string(), v.to_string());
    }
    map
}

fn parse_u32_param(
    params: &HashMap<String, String>,
    key: &str,
    default: u32,
) -> Result<u32, ServeError> {
    match params.get(key) {
        None => Ok(default),
        Some(raw) if raw.is_empty() => Ok(default),
        Some(raw) => raw.parse::<u32>().map_err(|_| {
            ServeError::BadRequest(format!("Invalid integer query parameter '{key}={raw}'"))
        }),
    }
}

/// Parse an RFC 9110 single byte range (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteRangeSpec {
    FromTo { start: u64, end: u64 },
    From { start: u64 },
    Suffix { len: u64 },
}

pub fn parse_http_range_header(raw: &str) -> Result<ByteRangeSpec, ServeError> {
    let trimmed = raw.trim();
    let Some(spec) = trimmed.strip_prefix("bytes=") else {
        return Err(ServeError::BadRequest(
            "Only 'bytes=' Range unit is supported".to_string(),
        ));
    };
    if spec.contains(',') {
        return Err(ServeError::BadRequest(
            "Multi-part byte ranges are not supported".to_string(),
        ));
    }
    let Some((start_s, end_s)) = spec.trim().split_once('-') else {
        return Err(ServeError::BadRequest(format!(
            "Malformed Range header '{raw}'"
        )));
    };
    let start_s = start_s.trim();
    let end_s = end_s.trim();
    match (start_s.is_empty(), end_s.is_empty()) {
        (true, true) => Err(ServeError::BadRequest("Empty byte range".to_string())),
        (true, false) => {
            let len = end_s.parse::<u64>().map_err(|_| {
                ServeError::BadRequest(format!("Invalid suffix length in Range '{raw}'"))
            })?;
            Ok(ByteRangeSpec::Suffix { len })
        }
        (false, true) => {
            let start = start_s.parse::<u64>().map_err(|_| {
                ServeError::BadRequest(format!("Invalid start offset in Range '{raw}'"))
            })?;
            Ok(ByteRangeSpec::From { start })
        }
        (false, false) => {
            let start = start_s.parse::<u64>().map_err(|_| {
                ServeError::BadRequest(format!("Invalid start offset in Range '{raw}'"))
            })?;
            let end = end_s.parse::<u64>().map_err(|_| {
                ServeError::BadRequest(format!("Invalid end offset in Range '{raw}'"))
            })?;
            Ok(ByteRangeSpec::FromTo { start, end })
        }
    }
}

pub fn resolve_byte_range(spec: ByteRangeSpec, total_len: u64) -> Result<(u64, u64), ServeError> {
    if total_len == 0 {
        return Err(ServeError::RangeNotSatisfiable { total_len });
    }
    match spec {
        ByteRangeSpec::FromTo { start, end } => {
            if start >= total_len || start > end {
                return Err(ServeError::RangeNotSatisfiable { total_len });
            }
            Ok((start, end.min(total_len - 1)))
        }
        ByteRangeSpec::From { start } => {
            if start >= total_len {
                return Err(ServeError::RangeNotSatisfiable { total_len });
            }
            Ok((start, total_len - 1))
        }
        ByteRangeSpec::Suffix { len } => {
            if len == 0 {
                return Err(ServeError::RangeNotSatisfiable { total_len });
            }
            let start = total_len.saturating_sub(len);
            Ok((start, total_len - 1))
        }
    }
}

fn content_type_for_zarr_key(key: &str) -> &'static str {
    let lower = key.to_ascii_lowercase();
    if lower.ends_with(".json")
        || lower.ends_with("/.zattrs")
        || lower == ".zattrs"
        || lower.ends_with("/.zgroup")
        || lower == ".zgroup"
        || lower.ends_with("/.zarray")
        || lower == ".zarray"
        || lower.ends_with("/.zmetadata")
        || lower == ".zmetadata"
    {
        "application/json"
    } else {
        "application/octet-stream"
    }
}

fn map_serve_error(err: ServeError) -> Response<Full<Bytes>> {
    match err {
        ServeError::Forbidden(msg) => error_response(StatusCode::FORBIDDEN, &msg),
        ServeError::NotFound(msg) => error_response(StatusCode::NOT_FOUND, &msg),
        ServeError::BadRequest(msg) => error_response(StatusCode::BAD_REQUEST, &msg),
        ServeError::RangeNotSatisfiable { total_len } => {
            let body = serde_json::json!({ "error": "Range Not Satisfiable" }).to_string();
            Response::builder()
                .status(StatusCode::RANGE_NOT_SATISFIABLE)
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::CONTENT_RANGE, format!("bytes */{total_len}"))
                .body(Full::new(Bytes::from(body)))
                .unwrap_or_else(|_| fallback_error_response())
        }
        ServeError::Codec(CodecError::OutOfBounds) => error_response(
            StatusCode::NOT_FOUND,
            "Requested pyramid tile out of bounds",
        ),
        ServeError::Codec(other) => {
            error_response(StatusCode::UNPROCESSABLE_ENTITY, &other.to_string())
        }
        ServeError::Config(msg) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &msg),
        ServeError::Io(io_err) => {
            if io_err.kind() == std::io::ErrorKind::NotFound {
                error_response(StatusCode::NOT_FOUND, "Resource not found")
            } else {
                error_response(StatusCode::INTERNAL_SERVER_ERROR, &io_err.to_string())
            }
        }
    }
}

/// Main HTTP router for `pixelogy-serve`.
pub async fn handle_request(
    state: Arc<ServerState>,
    req: Request<Incoming>,
) -> Response<Full<Bytes>> {
    let method = req.method().clone();
    let uri = req.uri().clone();

    if method == Method::OPTIONS {
        return Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, HEAD, OPTIONS")
            .header(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                "Authorization, Content-Type, Accept, Range",
            )
            .header(header::ACCESS_CONTROL_EXPOSE_HEADERS, EXPOSED_PIXEL_HEADERS)
            .body(Full::new(Bytes::new()))
            .unwrap_or_else(|_| fallback_error_response());
    }

    // Strict bearer token authentication (constant-time comparison).
    if let Some(expected_token) = state.token.as_deref() {
        let auth_hdr = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        if !verify_bearer_token(auth_hdr, expected_token) {
            return unauthorized_response();
        }
    }

    if method != Method::GET && method != Method::HEAD {
        return error_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "Read-only server: only GET, HEAD, and OPTIONS are allowed",
        );
    }

    let raw_path = uri.path();
    // Gate path traversal BEFORE routing so any `..`, `%2e%2e`, `\`, or NUL returns `403 Forbidden`.
    if url_path_has_traversal(raw_path) {
        return error_response(
            StatusCode::FORBIDDEN,
            "Path traversal outside configured root is forbidden",
        );
    }

    let params = parse_query(uri.query());
    let range_hdr = req
        .headers()
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let segments: Vec<&str> = raw_path.split('/').filter(|s| !s.is_empty()).collect();

    match segments.as_slice() {
        ["health"] => {
            let payload = HealthResponse {
                status: "ok".to_string(),
                service: "pixelogy-serve".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                read_only: true,
                air_gapped: state.air_gapped,
                auth_required: state.token.is_some(),
                root_stats: state.catalog.stats().clone(),
                tile_cache: state.tile_cache.stats(),
            };
            let mut resp = json_response(StatusCode::OK, &payload);
            if method == Method::HEAD {
                *resp.body_mut() = Full::new(Bytes::new());
            }
            resp
        }
        ["catalog"] => {
            let format_filter = params.get("format").map(|s| s.to_ascii_lowercase());
            let q_filter = params.get("q").map(|s| s.to_ascii_lowercase());
            let assets: Vec<CatalogEntry> = state
                .catalog
                .entries()
                .iter()
                .filter(|entry| {
                    if let Some(ref fmt) = format_filter {
                        let entry_fmt = serde_json::to_value(entry.format)
                            .ok()
                            .and_then(|v| v.as_str().map(String::from))
                            .unwrap_or_default()
                            .to_ascii_lowercase();
                        if &entry_fmt != fmt {
                            return false;
                        }
                    }
                    if let Some(ref q) = q_filter {
                        if !entry.relative_path.to_ascii_lowercase().contains(q)
                            && !entry.asset_id.to_ascii_lowercase().contains(q)
                        {
                            return false;
                        }
                    }
                    true
                })
                .cloned()
                .collect();
            let payload = CatalogResponse {
                version: env!("CARGO_PKG_VERSION").to_string(),
                asset_count: assets.len(),
                assets,
            };
            let mut resp = json_response(StatusCode::OK, &payload);
            if method == Method::HEAD {
                *resp.body_mut() = Full::new(Bytes::new());
            }
            resp
        }
        ["pyramid", asset_id, "levels"] => {
            if let Err(err) = validate_asset_id(asset_id) {
                return map_serve_error(err);
            }
            handle_pyramid_levels(state, asset_id).await
        }
        ["pyramid", asset_id, level_raw, tx_raw, ty_raw] => {
            if let Err(err) = validate_asset_id(asset_id) {
                return map_serve_error(err);
            }
            let level = match level_raw.parse::<usize>() {
                Ok(v) => v,
                Err(_) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid pyramid level '{level_raw}'"),
                    );
                }
            };
            let tx = match tx_raw.parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid tile X '{tx_raw}'"),
                    );
                }
            };
            let ty = match ty_raw.parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid tile Y '{ty_raw}'"),
                    );
                }
            };
            let tile_size = if params.contains_key("tile_size") {
                match parse_u32_param(&params, "tile_size", 512) {
                    Ok(v) => v,
                    Err(e) => return map_serve_error(e),
                }
            } else {
                match parse_u32_param(&params, "size", 512) {
                    Ok(v) => v,
                    Err(e) => return map_serve_error(e),
                }
            };
            handle_pyramid_tile(
                state,
                asset_id,
                level,
                tx,
                ty,
                tile_size,
                method == Method::HEAD,
            )
            .await
        }
        ["zarr", asset_id, rest @ ..] if !rest.is_empty() => {
            if let Err(err) = validate_asset_id(asset_id) {
                return map_serve_error(err);
            }
            let key = rest.join("/");
            handle_zarr_object(
                state,
                asset_id,
                &key,
                range_hdr.as_deref(),
                method == Method::HEAD,
            )
            .await
        }
        _ => error_response(StatusCode::NOT_FOUND, "Unknown endpoint"),
    }
}

async fn handle_pyramid_levels(state: Arc<ServerState>, asset_id: &str) -> Response<Full<Bytes>> {
    let Some(asset) = state.catalog.get(asset_id).cloned() else {
        return error_response(
            StatusCode::NOT_FOUND,
            &format!("Asset '{asset_id}' not found"),
        );
    };
    if asset.entry.is_directory_store {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Asset is a directory store (use /zarr/{asset_id}/{key} for OME-Zarr)",
        );
    }

    let root = state.catalog.canonical_root().to_path_buf();
    let rel_path = asset.entry.relative_path.clone();

    let res = tokio::task::spawn_blocking(move || -> Result<_, ServeError> {
        let verified_path = verify_confined_existing_path(&root, &rel_path)?;
        let levels = inspect_pyramid_levels_path(&verified_path)?;
        Ok(levels)
    })
    .await;

    match res {
        Ok(Ok(levels)) => json_response(StatusCode::OK, &levels),
        Ok(Err(err)) => map_serve_error(err),
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("Worker task failed: {join_err}"),
        ),
    }
}

async fn handle_pyramid_tile(
    state: Arc<ServerState>,
    asset_id: &str,
    level: usize,
    tx: u32,
    ty: u32,
    tile_size: u32,
    is_head: bool,
) -> Response<Full<Bytes>> {
    if tile_size == 0 || tile_size > MAX_PYRAMID_TILE_SIZE {
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!("Invalid tile_size {tile_size} (must be 1..={MAX_PYRAMID_TILE_SIZE})"),
        );
    }

    let Some(asset) = state.catalog.get(asset_id).cloned() else {
        return error_response(
            StatusCode::NOT_FOUND,
            &format!("Asset '{asset_id}' not found"),
        );
    };
    if asset.entry.is_directory_store {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Asset is a directory store (use /zarr/{asset_id}/{key})",
        );
    }

    let cache_key = TileCacheKey {
        asset_id: asset_id.to_string(),
        level,
        tx,
        ty,
        tile_size,
    };

    if let Some(cached) = state.tile_cache.get(&cache_key) {
        return build_tile_response(&cached, "HIT", is_head);
    }

    let root = state.catalog.canonical_root().to_path_buf();
    let rel_path = asset.entry.relative_path.clone();
    let aid = asset_id.to_string();

    let res = tokio::task::spawn_blocking(move || -> Result<CachedTile, ServeError> {
        let verified_path = verify_confined_existing_path(&root, &rel_path)?;
        let tile = read_pyramid_tile_path(&verified_path, level, tx, ty, tile_size)?;
        let raw_bytes = tile.pixels.to_le_bytes();
        let sha256 = sha256_hex(&raw_bytes);
        Ok(CachedTile {
            asset_id: aid,
            width: tile.width,
            height: tile.height,
            dtype: tile.pixels.dtype_name().to_string(),
            effective_bit_depth: tile.effective_bit_depth,
            samples_per_pixel: tile.samples_per_pixel,
            sha256,
            level: tile.level,
            downsample: tile.downsample,
            bytes: raw_bytes,
        })
    })
    .await;

    match res {
        Ok(Ok(tile)) => {
            let arc_tile = Arc::new(tile);
            state.tile_cache.insert(cache_key, Arc::clone(&arc_tile));
            build_tile_response(&arc_tile, "MISS", is_head)
        }
        Ok(Err(err)) => map_serve_error(err),
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("Worker task failed: {join_err}"),
        ),
    }
}

fn build_tile_response(
    tile: &CachedTile,
    cache_status: &'static str,
    is_head: bool,
) -> Response<Full<Bytes>> {
    let body = if is_head {
        Bytes::new()
    } else {
        Bytes::copy_from_slice(&tile.bytes)
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CONTENT_LENGTH, tile.bytes.len().to_string())
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::ACCESS_CONTROL_EXPOSE_HEADERS, EXPOSED_PIXEL_HEADERS)
        .header("X-Pixelogy-Width", tile.width.to_string())
        .header("X-Pixelogy-Height", tile.height.to_string())
        .header("X-Pixelogy-Channels", tile.samples_per_pixel.to_string())
        .header("X-Pixelogy-Dtype", tile.dtype.as_str())
        .header("X-Pixelogy-BitDepth", tile.effective_bit_depth.to_string())
        .header("X-Pixelogy-Sha256", tile.sha256.as_str())
        .header(
            "X-Pixelogy-SamplesPerPixel",
            tile.samples_per_pixel.to_string(),
        )
        .header("X-Pixelogy-AssetId", tile.asset_id.as_str())
        .header("X-Pixelogy-Level", tile.level.to_string())
        .header("X-Pixelogy-Downsample", format!("{:.6}", tile.downsample))
        .header("X-Pixelogy-Cache", cache_status)
        .body(Full::new(body))
        .unwrap_or_else(|_| fallback_error_response())
}

async fn handle_zarr_object(
    state: Arc<ServerState>,
    asset_id: &str,
    key: &str,
    range_header: Option<&str>,
    is_head: bool,
) -> Response<Full<Bytes>> {
    let Some(asset) = state.catalog.get(asset_id).cloned() else {
        return error_response(
            StatusCode::NOT_FOUND,
            &format!("Zarr asset '{asset_id}' not found"),
        );
    };
    if !asset.entry.is_zarr {
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!("Asset '{asset_id}' is not an OME-Zarr store"),
        );
    }

    let parsed_range = match range_header {
        Some(hdr) => match parse_http_range_header(hdr) {
            Ok(spec) => Some(spec),
            Err(e) => return map_serve_error(e),
        },
        None => None,
    };

    let root = state.catalog.canonical_root().to_path_buf();
    let store_rel = asset.entry.relative_path.clone();
    let key_owned = key.to_string();

    let res = tokio::task::spawn_blocking(
        move || -> Result<(Vec<u8>, u64, Option<(u64, u64)>), ServeError> {
            let store_canon = verify_confined_existing_path(&root, &store_rel)?;
            let target_canon = resolve_confined_subpath(&root, &store_canon, &key_owned)?;
            let (mut file, total_len) = open_regular_file_nofollow(&target_canon)?;

            if let Some(spec) = parsed_range {
                let (start, end) = resolve_byte_range(spec, total_len)?;
                let slice_len = end - start + 1;
                if slice_len > MAX_ZARR_RESPONSE_BYTES {
                    return Err(ServeError::BadRequest(
                        "Requested byte range exceeds server maximum chunk size".to_string(),
                    ));
                }
                if is_head {
                    return Ok((Vec::new(), total_len, Some((start, end))));
                }
                file.seek(SeekFrom::Start(start))?;
                let mut buf = Vec::with_capacity(slice_len as usize);
                file.take(slice_len).read_to_end(&mut buf)?;
                Ok((buf, total_len, Some((start, end))))
            } else {
                if total_len > MAX_ZARR_RESPONSE_BYTES {
                    return Err(ServeError::BadRequest(
                        "Zarr object exceeds maximum single response size; use HTTP Range"
                            .to_string(),
                    ));
                }
                if is_head {
                    return Ok((Vec::new(), total_len, None));
                }
                let mut buf = Vec::with_capacity(total_len as usize);
                file.take(total_len).read_to_end(&mut buf)?;
                Ok((buf, total_len, None))
            }
        },
    )
    .await;

    let content_type = content_type_for_zarr_key(key);

    match res {
        Ok(Ok((bytes, total_len, Some((start, end))))) => {
            let len = end - start + 1;
            Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::CONTENT_TYPE, content_type)
                .header(header::ACCEPT_RANGES, "bytes")
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{end}/{total_len}"),
                )
                .header(header::CONTENT_LENGTH, len.to_string())
                .header(header::CACHE_CONTROL, "no-store")
                .body(Full::new(Bytes::from(bytes)))
                .unwrap_or_else(|_| fallback_error_response())
        }
        Ok(Ok((bytes, total_len, None))) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, content_type)
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_LENGTH, total_len.to_string())
            .header(header::CACHE_CONTROL, "no-store")
            .body(Full::new(Bytes::from(bytes)))
            .unwrap_or_else(|_| fallback_error_response()),
        Ok(Err(err)) => map_serve_error(err),
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("Worker task failed: {join_err}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_header_parsing_and_resolution() {
        assert_eq!(
            parse_http_range_header("bytes=0-9").unwrap(),
            ByteRangeSpec::FromTo { start: 0, end: 9 }
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::FromTo { start: 0, end: 99 }, 10).unwrap(),
            (0, 9)
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::From { start: 4 }, 10).unwrap(),
            (4, 9)
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Suffix { len: 3 }, 10).unwrap(),
            (7, 9)
        );
        assert!(matches!(
            resolve_byte_range(ByteRangeSpec::FromTo { start: 10, end: 12 }, 10),
            Err(ServeError::RangeNotSatisfiable { total_len: 10 })
        ));
    }
}
