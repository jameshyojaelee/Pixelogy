use crate::error::PluginError;
use crate::state::{AssetStore, BinaryPlaneSlice};
use http::{header, Method, Request, Response, StatusCode};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const BIOIMG_SCHEME: &str = "bioimg";

/// Maximum concurrent `bioimg://` worker executions on iOS/iPadOS (Jetsam & thermal safe).
#[cfg(target_os = "ios")]
pub const MAX_CONCURRENT_BIOIMG_WORKERS: usize = 3;
/// Maximum concurrent full-plane `/plane/` executions on iOS/iPadOS (prevents RAM spikes).
#[cfg(target_os = "ios")]
pub const MAX_CONCURRENT_BIOIMG_PLANES: usize = 1;

/// Maximum concurrent `bioimg://` worker executions on non-iOS hosts.
#[cfg(not(target_os = "ios"))]
pub const MAX_CONCURRENT_BIOIMG_WORKERS: usize = 8;
/// Maximum concurrent full-plane `/plane/` executions on non-iOS hosts.
#[cfg(not(target_os = "ios"))]
pub const MAX_CONCURRENT_BIOIMG_PLANES: usize = 2;

/// Maximum queued + active `bioimg://` requests before shedding load with `503 Service Unavailable`.
pub const MAX_QUEUED_BIOIMG_REQUESTS: usize = 64;

const EXPOSED_HEADERS: &str = "X-Pixelogy-Width, X-Pixelogy-Height, X-Pixelogy-Channels, X-Pixelogy-Dtype, X-Pixelogy-BitDepth, X-Pixelogy-Sha256, X-Pixelogy-SamplesPerPixel, X-Pixelogy-AssetId, X-Pixelogy-Level, X-Pixelogy-Downsample";

const ALLOWED_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "bioimg://localhost",
    "http://bioimg.localhost",
    "https://bioimg.localhost",
    #[cfg(debug_assertions)]
    "http://localhost:5173",
    #[cfg(debug_assertions)]
    "http://127.0.0.1:5173",
    #[cfg(debug_assertions)]
    "http://localhost:5180",
    #[cfg(debug_assertions)]
    "http://127.0.0.1:5180",
];

/// Bounded queue + async tokio semaphores for `bioimg://` protocol requests.
#[derive(Debug, Clone)]
pub struct BioimgConcurrencyLimiter {
    max_workers: usize,
    max_planes: usize,
    max_queued: usize,
    queued: Arc<AtomicUsize>,
    worker_sem: Arc<Semaphore>,
    plane_sem: Arc<Semaphore>,
}

impl Default for BioimgConcurrencyLimiter {
    fn default() -> Self {
        Self::new(
            MAX_CONCURRENT_BIOIMG_WORKERS,
            MAX_CONCURRENT_BIOIMG_PLANES,
            MAX_QUEUED_BIOIMG_REQUESTS,
        )
    }
}

impl BioimgConcurrencyLimiter {
    pub fn new(max_workers: usize, max_planes: usize, max_queued: usize) -> Self {
        let workers = max_workers.max(1);
        let plane_cap = max_planes.min(workers).max(1);
        Self {
            max_workers: workers,
            max_planes: plane_cap,
            max_queued: max_queued.max(1),
            queued: Arc::new(AtomicUsize::new(0)),
            worker_sem: Arc::new(Semaphore::new(workers)),
            plane_sem: Arc::new(Semaphore::new(plane_cap)),
        }
    }

    pub fn max_workers(&self) -> usize {
        self.max_workers
    }

    pub fn max_planes(&self) -> usize {
        self.max_planes
    }

    /// Reserve a queue slot synchronously before spawning an async task.
    pub fn try_enqueue(&self) -> Option<BioimgQueuePermit> {
        let mut current = self.queued.load(Ordering::Acquire);
        loop {
            if current >= self.max_queued {
                return None;
            }
            match self.queued.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(BioimgQueuePermit {
                        queued: self.queued.clone(),
                    });
                }
                Err(next) => current = next,
            }
        }
    }

    /// Acquire one of the `max_workers` execution permits asynchronously before `spawn_blocking`.
    pub async fn acquire_worker_async(&self) -> Option<OwnedSemaphorePermit> {
        self.worker_sem.clone().acquire_owned().await.ok()
    }

    /// Acquire a dedicated full-plane `/plane/` concurrency permit asynchronously.
    pub async fn acquire_plane_async(&self) -> Option<OwnedSemaphorePermit> {
        self.plane_sem.clone().acquire_owned().await.ok()
    }

    pub fn active_count(&self) -> usize {
        self.max_workers
            .saturating_sub(self.worker_sem.available_permits())
    }

    pub fn queued_count(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }
}

/// Returns true when the `bioimg://` URI requests a full-resolution plane rather than a tile.
pub fn is_full_plane_request(req: &Request<Vec<u8>>) -> bool {
    let path = req.uri().path();
    path.starts_with("/plane/") || path.ends_with("/plane")
}

pub struct BioimgQueuePermit {
    queued: Arc<AtomicUsize>,
}

impl Drop for BioimgQueuePermit {
    fn drop(&mut self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OriginVerdict {
    NoOrigin,
    Allowed(&'static str),
    Forbidden,
}

fn check_origin(req: &Request<Vec<u8>>) -> OriginVerdict {
    let Some(header_val) = req.headers().get(header::ORIGIN) else {
        return OriginVerdict::NoOrigin;
    };
    let Ok(raw) = header_val.to_str() else {
        return OriginVerdict::Forbidden;
    };
    match ALLOWED_ORIGINS
        .iter()
        .copied()
        .find(|allowed| allowed.eq_ignore_ascii_case(raw))
    {
        Some(allowed) => OriginVerdict::Allowed(allowed),
        None => OriginVerdict::Forbidden,
    }
}

pub fn build_service_unavailable_response(req: &Request<Vec<u8>>) -> Response<Vec<u8>> {
    match check_origin(req) {
        OriginVerdict::Forbidden => {
            build_error_response(StatusCode::FORBIDDEN, "Origin not allowed", None)
        }
        OriginVerdict::NoOrigin => build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "bioimg:// request concurrency limit reached",
            None,
        ),
        OriginVerdict::Allowed(origin) => build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "bioimg:// request concurrency limit reached",
            Some(origin),
        ),
    }
}

pub fn fallback_internal_error_response() -> Response<Vec<u8>> {
    let mut resp = Response::new(b"{\"error\":\"internal response builder failure\"}".to_vec());
    *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    resp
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

fn parse_usize_param(
    params: &HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, PluginError> {
    match params.get(key) {
        None => Ok(default),
        Some(raw) if raw.is_empty() => Ok(default),
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            PluginError::BadRequest(format!("Invalid integer query param '{key}={raw}'"))
        }),
    }
}

fn parse_u32_param(
    params: &HashMap<String, String>,
    key: &str,
    default: u32,
) -> Result<u32, PluginError> {
    match params.get(key) {
        None => Ok(default),
        Some(raw) if raw.is_empty() => Ok(default),
        Some(raw) => raw.parse::<u32>().map_err(|_| {
            PluginError::BadRequest(format!("Invalid integer query param '{key}={raw}'"))
        }),
    }
}

fn build_binary_response(
    slice: BinaryPlaneSlice,
    allowed_origin: Option<&'static str>,
) -> Response<Vec<u8>> {
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::VARY, "Origin")
        .header(header::ACCESS_CONTROL_EXPOSE_HEADERS, EXPOSED_HEADERS)
        .header("X-Pixelogy-Width", slice.width.to_string())
        .header("X-Pixelogy-Height", slice.height.to_string())
        .header("X-Pixelogy-Channels", slice.samples_per_pixel.to_string())
        .header("X-Pixelogy-Dtype", slice.dtype)
        .header("X-Pixelogy-BitDepth", slice.effective_bit_depth.to_string())
        .header("X-Pixelogy-Sha256", slice.sha256)
        .header(
            "X-Pixelogy-SamplesPerPixel",
            slice.samples_per_pixel.to_string(),
        )
        .header("X-Pixelogy-AssetId", slice.asset_id);
    if let Some(level) = slice.level {
        builder = builder.header("X-Pixelogy-Level", level.to_string());
    }
    if let Some(downsample) = slice.downsample {
        builder = builder.header("X-Pixelogy-Downsample", format!("{downsample:.6}"));
    }
    if let Some(origin) = allowed_origin {
        builder = builder.header(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    }
    builder
        .body(slice.bytes)
        .unwrap_or_else(|_| fallback_internal_error_response())
}

fn build_error_response(
    status: StatusCode,
    message: &str,
    allowed_origin: Option<&'static str>,
) -> Response<Vec<u8>> {
    let body = serde_json::json!({ "error": message }).to_string();
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::VARY, "Origin");
    if let Some(origin) = allowed_origin {
        builder = builder.header(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    }
    builder
        .body(body.into_bytes())
        .unwrap_or_else(|_| fallback_internal_error_response())
}

/// Pure zero-JSON HTTP router for the `bioimg://` asynchronous custom URI scheme protocol.
///
/// Supported routes:
/// - `GET bioimg://localhost/plane/<asset_id>?c=0&z=0&t=0`
/// - `GET bioimg://localhost/tile/<asset_id>?c=0&z=0&t=0&tx=0&ty=0&size=512`
/// - `GET bioimg://localhost/pyramid/<asset_id>/<level>/<tx>/<ty>?size=512`
/// - `GET bioimg://localhost/fixture/<fixture_id>/plane?c=0&z=0&t=0`
/// - `GET bioimg://localhost/fixture/<fixture_id>/tile?c=0&z=0&t=0&tx=0&ty=0&size=512`
pub fn handle_bioimg_request(store: &AssetStore, req: &Request<Vec<u8>>) -> Response<Vec<u8>> {
    let allowed_origin = match check_origin(req) {
        OriginVerdict::NoOrigin => None,
        OriginVerdict::Allowed(origin) => Some(origin),
        OriginVerdict::Forbidden => {
            return build_error_response(StatusCode::FORBIDDEN, "Origin not allowed", None);
        }
    };

    if req.method() == Method::OPTIONS {
        let mut builder = Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(header::VARY, "Origin")
            .header(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, OPTIONS")
            .header(header::ACCESS_CONTROL_ALLOW_HEADERS, "Content-Type, Accept")
            .header(header::ACCESS_CONTROL_EXPOSE_HEADERS, EXPOSED_HEADERS);
        if let Some(origin) = allowed_origin {
            builder = builder.header(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        }
        return builder
            .body(Vec::new())
            .unwrap_or_else(|_| fallback_internal_error_response());
    }

    if req.method() != Method::GET {
        return build_error_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "Only GET/OPTIONS supported",
            allowed_origin,
        );
    }

    let uri = req.uri();
    let mut segments: Vec<&str> = uri.path().split('/').filter(|s| !s.is_empty()).collect();
    if uri
        .host()
        .is_some_and(|h| h.eq_ignore_ascii_case("pyramid"))
    {
        segments.insert(0, "pyramid");
    }
    let params = parse_query(uri.query());

    let result = match segments.as_slice() {
        ["pyramid", asset_id, level_raw, tx_raw, ty_raw] => {
            let level = match level_raw.parse::<usize>() {
                Ok(v) => v,
                Err(_) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid pyramid level '{level_raw}'"),
                        allowed_origin,
                    )
                }
            };
            let tx = match tx_raw.parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid pyramid tile_x '{tx_raw}'"),
                        allowed_origin,
                    )
                }
            };
            let ty = match ty_raw.parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid pyramid tile_y '{ty_raw}'"),
                        allowed_origin,
                    )
                }
            };
            let tile_size = if params.contains_key("tile_size") {
                match parse_u32_param(&params, "tile_size", 512) {
                    Ok(v) => v,
                    Err(e) => {
                        return build_error_response(
                            StatusCode::BAD_REQUEST,
                            &e.to_string(),
                            allowed_origin,
                        )
                    }
                }
            } else {
                match parse_u32_param(&params, "size", 512) {
                    Ok(v) => v,
                    Err(e) => {
                        return build_error_response(
                            StatusCode::BAD_REQUEST,
                            &e.to_string(),
                            allowed_origin,
                        )
                    }
                }
            };
            store.read_pyramid_tile_binary(asset_id, level, tx, ty, tile_size)
        }
        ["plane", asset_id] => {
            let c = match parse_usize_param(&params, "c", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let z = match parse_usize_param(&params, "z", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let t = match parse_usize_param(&params, "t", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            store.read_plane_binary(asset_id, c, z, t)
        }
        ["tile", asset_id] => {
            let c = match parse_usize_param(&params, "c", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let z = match parse_usize_param(&params, "z", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let t = match parse_usize_param(&params, "t", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let tx = match parse_u32_param(&params, "tx", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let ty = match parse_u32_param(&params, "ty", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let size = match parse_u32_param(&params, "size", 512) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            store.read_tile_binary(asset_id, c, z, t, tx, ty, size)
        }
        ["fixture", fixture_id, "plane"] => {
            let loaded = match store.load_fixture(fixture_id) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::NOT_FOUND,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let c = match parse_usize_param(&params, "c", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let z = match parse_usize_param(&params, "z", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let t = match parse_usize_param(&params, "t", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            store.read_plane_binary(&loaded.asset_id, c, z, t)
        }
        ["fixture", fixture_id, "tile"] => {
            let loaded = match store.load_fixture(fixture_id) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::NOT_FOUND,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let c = match parse_usize_param(&params, "c", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let z = match parse_usize_param(&params, "z", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let t = match parse_usize_param(&params, "t", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let tx = match parse_u32_param(&params, "tx", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let ty = match parse_u32_param(&params, "ty", 0) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            let size = match parse_u32_param(&params, "size", 512) {
                Ok(v) => v,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        allowed_origin,
                    )
                }
            };
            store.read_tile_binary(&loaded.asset_id, c, z, t, tx, ty, size)
        }
        _ => {
            return build_error_response(
                StatusCode::NOT_FOUND,
                "Unknown bioimg:// route",
                allowed_origin,
            )
        }
    };

    match result {
        Ok(slice) => build_binary_response(slice, allowed_origin),
        Err(PluginError::NotFound(msg)) => {
            build_error_response(StatusCode::NOT_FOUND, &msg, allowed_origin)
        }
        Err(PluginError::BadRequest(msg)) => {
            build_error_response(StatusCode::BAD_REQUEST, &msg, allowed_origin)
        }
        Err(other) => build_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &other.to_string(),
            allowed_origin,
        ),
    }
}
