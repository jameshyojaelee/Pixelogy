#![forbid(unsafe_code)]

use pixelogy_codecs::{encode_tiff_u16, DetectedFormat, PyramidLevelInfo};
use pixelogy_serve::{start_server, CatalogResponse, HealthResponse, ServerConfig};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct RawHttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// Minimal raw HTTP/1.1 client over `TcpStream` so traversal paths (`..`, `%2e%2e`) are sent
/// verbatim on the wire without client-side URL normalization.
async fn send_raw_http(
    addr: SocketAddr,
    method: &str,
    path_and_query: &str,
    extra_headers: &[(&str, &str)],
) -> RawHttpResponse {
    let mut stream = TcpStream::connect(addr).await.expect("connect to server");
    let mut req =
        format!("{method} {path_and_query} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write HTTP request");

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .expect("read HTTP response");

    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let header_str = std::str::from_utf8(&raw[..sep]).expect("UTF-8 HTTP headers");
    let body = raw[sep + 4..].to_vec();

    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().expect("HTTP status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status code");

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    RawHttpResponse {
        status,
        headers,
        body,
    }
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

fn build_fixture_lab_nas(nas_dir: &Path, outside_secret: &Path) -> (Vec<u16>, Vec<u8>) {
    // 1. Write a real 16-bit synthetic microscopy TIFF inside a nested folder.
    let exp_dir = nas_dir.join("exp_2027_confocal");
    fs::create_dir_all(&exp_dir).unwrap();
    let w = 64u32;
    let h = 48u32;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(((y * 257 + x * 13) % 65535) as u16);
        }
    }
    let tiff_bytes = encode_tiff_u16(w, h, 1, &pixels, None).expect("encode synthetic 16-bit TIFF");
    fs::write(exp_dir.join("nuclei_dapi.tif"), &tiff_bytes).unwrap();

    // 2. Write a minimal OME-Zarr v0.5 store with metadata + binary chunk.
    let zarr_v05 = nas_dir.join("slide_multiscale.ome.zarr");
    let chunk_dir = zarr_v05.join("0").join("c").join("0");
    fs::create_dir_all(&chunk_dir).unwrap();
    fs::write(
        zarr_v05.join("zarr.json"),
        br#"{"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5"}}}"#,
    )
    .unwrap();
    let chunk_payload: Vec<u8> = (0u8..=255u8).collect();
    fs::write(chunk_dir.join("0"), &chunk_payload).unwrap();

    // 3. Create a symlink inside the Zarr store pointing OUTSIDE --root (must be blocked with 403).
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(outside_secret, zarr_v05.join("escape_link.bin"));
        // Also place a top-level symlink inside nas_dir pointing outside --root (must not be cataloged).
        let _ = std::os::unix::fs::symlink(outside_secret, nas_dir.join("escaped.tif"));
    }

    (pixels, chunk_payload)
}

#[tokio::test]
async fn integration_auth_traversal_catalog_pyramid_and_zarr_range() {
    let tmp = TempDir::new().unwrap();
    let nas_root = tmp.path().join("lab_nas");
    fs::create_dir_all(&nas_root).unwrap();
    let secret_file = tmp.path().join("outside_secret.txt");
    fs::write(&secret_file, b"TOP_SECRET_OUTSIDE_ROOT").unwrap();

    let (expected_pixels, expected_chunk) = build_fixture_lab_nas(&nas_root, &secret_file);

    let secret_token = "lab-secret-bearer-2027";
    let cfg = ServerConfig::new(nas_root.clone())
        .with_bind("127.0.0.1:0".parse().unwrap())
        .with_token(secret_token)
        .with_tile_cache_bytes(4 * 1024 * 1024);

    let handle = start_server(cfg).await.expect("start ephemeral server");
    let addr = handle.local_addr();
    assert_eq!(addr.ip().to_string(), "127.0.0.1");
    assert_ne!(addr.port(), 0);

    let auth_header = format!("Bearer {secret_token}");
    let auth = [("Authorization", auth_header.as_str())];

    // 1. Auth refusal: missing token, wrong token, wrong scheme -> 401 Unauthorized.
    let no_auth = send_raw_http(addr, "GET", "/health", &[]).await;
    assert_eq!(no_auth.status, 401);
    assert!(no_auth.headers.contains_key("www-authenticate"));

    let bad_auth = send_raw_http(
        addr,
        "GET",
        "/catalog",
        &[("Authorization", "Bearer wrong-token")],
    )
    .await;
    assert_eq!(bad_auth.status, 401);

    let bad_scheme = send_raw_http(
        addr,
        "GET",
        "/catalog",
        &[("Authorization", "Basic dXNlcjpwYXNz")],
    )
    .await;
    assert_eq!(bad_scheme.status, 401);

    // 2. Read-only enforcement: POST/PUT/DELETE rejected with 405.
    let write_attempt = send_raw_http(addr, "POST", "/catalog", &auth).await;
    assert_eq!(write_attempt.status, 405);

    // 3. Health check with valid bearer token.
    let health_resp = send_raw_http(addr, "GET", "/health", &auth).await;
    assert_eq!(health_resp.status, 200);
    let health: HealthResponse =
        serde_json::from_slice(&health_resp.body).expect("parse health JSON");
    assert_eq!(health.status, "ok");
    assert!(health.read_only);
    assert!(health.air_gapped);
    assert!(health.auth_required);
    assert_eq!(health.root_stats.asset_count, 2);
    assert_eq!(health.root_stats.zarr_store_count, 1);

    // 4. Catalog listing: verifies TIFF + OME-Zarr v0.5 discovered, symlink escape NOT cataloged.
    let catalog_resp = send_raw_http(addr, "GET", "/catalog", &auth).await;
    assert_eq!(catalog_resp.status, 200);
    let catalog: CatalogResponse =
        serde_json::from_slice(&catalog_resp.body).expect("parse catalog JSON");
    assert_eq!(catalog.asset_count, 2);
    let tiff_asset = catalog
        .assets
        .iter()
        .find(|a| a.format == DetectedFormat::Tiff)
        .expect("TIFF asset present");
    assert_eq!(
        tiff_asset.relative_path,
        "exp_2027_confocal/nuclei_dapi.tif"
    );
    let zarr_asset = catalog
        .assets
        .iter()
        .find(|a| a.format == DetectedFormat::OmeZarrV05)
        .expect("OME-Zarr v0.5 asset present");
    assert_eq!(zarr_asset.relative_path, "slide_multiscale.ome.zarr");
    assert!(catalog
        .assets
        .iter()
        .all(|a| !a.relative_path.contains("escaped")));

    // 5. Path traversal protection -> 403 Forbidden (raw `..`, percent-encoded `%2e%2e`, symlink escape).
    let raw_trav = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/../../outside_secret.txt", zarr_asset.asset_id),
        &auth,
    )
    .await;
    assert_eq!(raw_trav.status, 403);

    let enc_trav = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/%2e%2e/outside_secret.txt", zarr_asset.asset_id),
        &auth,
    )
    .await;
    assert_eq!(enc_trav.status, 403);

    let double_enc_trav = send_raw_http(
        addr,
        "GET",
        &format!(
            "/zarr/{}/%252e%252e/outside_secret.txt",
            zarr_asset.asset_id
        ),
        &auth,
    )
    .await;
    assert_eq!(double_enc_trav.status, 403);

    #[cfg(unix)]
    {
        let symlink_escape = send_raw_http(
            addr,
            "GET",
            &format!("/zarr/{}/escape_link.bin", zarr_asset.asset_id),
            &auth,
        )
        .await;
        assert_eq!(symlink_escape.status, 403);
    }

    // 6. Pyramid levels endpoint -> returns exact PyramidLevelInfo JSON.
    let levels_resp = send_raw_http(
        addr,
        "GET",
        &format!("/pyramid/{}/levels", tiff_asset.asset_id),
        &auth,
    )
    .await;
    assert_eq!(levels_resp.status, 200);
    let levels: Vec<PyramidLevelInfo> =
        serde_json::from_slice(&levels_resp.body).expect("parse PyramidLevelInfo JSON");
    assert_eq!(levels.len(), 1);
    assert_eq!(levels[0].width, 64);
    assert_eq!(levels[0].height, 48);

    // 7. Pyramid tile binary round-trip: wire headers match `bioimg://localhost/pyramid/...` + LRU cache hit!
    let tile_url = format!("/pyramid/{}/0/0/0?tile_size=32", tiff_asset.asset_id);
    let tile_miss = send_raw_http(addr, "GET", &tile_url, &auth).await;
    assert_eq!(tile_miss.status, 200);
    assert_eq!(
        tile_miss.headers.get("content-type").map(String::as_str),
        Some("application/octet-stream")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-width")
            .map(String::as_str),
        Some("32")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-height")
            .map(String::as_str),
        Some("32")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-channels")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-dtype")
            .map(String::as_str),
        Some("uint16")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-bitdepth")
            .map(String::as_str),
        Some("16")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-samplesperpixel")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-assetid")
            .map(String::as_str),
        Some(tiff_asset.asset_id.as_str())
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-level")
            .map(String::as_str),
        Some("0")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-downsample")
            .map(String::as_str),
        Some("1.000000")
    );
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-cache")
            .map(String::as_str),
        Some("MISS")
    );
    assert_eq!(tile_miss.body.len(), 32 * 32 * 2);
    assert_eq!(
        tile_miss
            .headers
            .get("x-pixelogy-sha256")
            .map(String::as_str),
        Some(sha256_hex(&tile_miss.body).as_str())
    );

    // Verify exact pixel-for-pixel round-trip against the top-left 32x32 crop of source u16 image!
    for y in 0..32usize {
        for x in 0..32usize {
            let byte_off = (y * 32 + x) * 2;
            let got = u16::from_le_bytes([tile_miss.body[byte_off], tile_miss.body[byte_off + 1]]);
            let want = expected_pixels[y * 64 + x];
            assert_eq!(got, want, "pixel mismatch at ({x}, {y})");
        }
    }

    // Second request for the same tile must hit the bounded LRU cache with identical bytes.
    let tile_hit = send_raw_http(addr, "GET", &tile_url, &auth).await;
    assert_eq!(tile_hit.status, 200);
    assert_eq!(
        tile_hit.headers.get("x-pixelogy-cache").map(String::as_str),
        Some("HIT")
    );
    assert_eq!(tile_hit.body, tile_miss.body);

    // 8. OME-Zarr metadata + chunk serving with HTTP Range support (200, 206, 416).
    let zarr_meta = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/zarr.json", zarr_asset.asset_id),
        &auth,
    )
    .await;
    assert_eq!(zarr_meta.status, 200);
    assert_eq!(
        zarr_meta.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        zarr_meta.headers.get("accept-ranges").map(String::as_str),
        Some("bytes")
    );

    let zarr_full = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/0/c/0/0", zarr_asset.asset_id),
        &auth,
    )
    .await;
    assert_eq!(zarr_full.status, 200);
    assert_eq!(zarr_full.body, expected_chunk);

    let zarr_range = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/0/c/0/0", zarr_asset.asset_id),
        &[
            ("Authorization", auth_header.as_str()),
            ("Range", "bytes=16-47"),
        ],
    )
    .await;
    assert_eq!(zarr_range.status, 206);
    assert_eq!(
        zarr_range.headers.get("content-range").map(String::as_str),
        Some("bytes 16-47/256")
    );
    assert_eq!(zarr_range.body, expected_chunk[16..=47]);

    let zarr_bad_range = send_raw_http(
        addr,
        "GET",
        &format!("/zarr/{}/0/c/0/0", zarr_asset.asset_id),
        &[
            ("Authorization", auth_header.as_str()),
            ("Range", "bytes=999-1200"),
        ],
    )
    .await;
    assert_eq!(zarr_bad_range.status, 416);
    assert_eq!(
        zarr_bad_range
            .headers
            .get("content-range")
            .map(String::as_str),
        Some("bytes */256")
    );

    let join = handle.shutdown();
    join.await.expect("clean server shutdown");
}
