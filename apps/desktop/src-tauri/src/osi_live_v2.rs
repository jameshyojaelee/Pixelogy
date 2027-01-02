//! Pixelogy `:47851` `osi-live-v2` Loopback HMAC-SHA256 Bridge (Server & Client).
//!
//! Wire-compatible 100% with:
//! - Pixelogy TypeScript (`packages/pixelogy-core/src/osi-live-v2.ts` & `osi-live-v2-transport.ts`)
//! - pStash (`:47821`, commit `41dcbd3`)
//! - FlowCyto (`:47831`, commit `7b13d5d`)
//! - SigCurve (`:47841`, commit `842fb1f`)
//! - FigSmith (`:47861`, commit `9156b19`)
//! - OpenScienceInfra-iOS (`:47881`, commit `663899b` explicit `snake_case` enums)
//!
//! Security invariants:
//! - `#![forbid(unsafe_code)]`
//! - Strict loopback-only enforcement (`127.0.0.1`, `[::1]`, `localhost`) for all binds & connects
//! - Pure-Rust RFC 2104 HMAC-SHA256 over `sha2::Sha256` with constant-time digest comparison
//! - RFC 8785 (JCS) canonical JSON signing input: `UTF-8("osi-live-v2\n" + canonicalJson(unsigned))`
//! - Bounded replay-nonce guard recorded strictly post-authentication + timestamp skew bounds
//! - Hard Air-Gapped mode refusal (`OSI_AIRGAPPED_REFUSED`, HTTP 403)
//! - Strict 6-app peer allowlist unconditionally rejecting `omnispatial`, `scperturb-cmap`, and unknown peers

#![forbid(unsafe_code)]

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ============================================================================
// 1. Canonical Protocol Constants, Ports, Peer Allowlist & Typed Errors
// ============================================================================

pub const OSI_LIVE_V2_PROTOCOL: &str = "osi-live-v2";
pub const OSI_LIVE_V2_HTTP_PATH: &str = "/osi-live-v2";
pub const OSI_LIVE_V2_BIOSUITE_HTTP_PATH: &str = "/api/biosuite/osi-live-v2";
pub const OSI_LIVE_V2_STATUS_PATH: &str = "/osi-live-v2/status";
pub const OSI_LIVE_V2_BIOSUITE_STATUS_PATH: &str = "/api/biosuite/osi-live-v2/status";

pub const PSTASH_OSI_PORT: u16 = 47821;
pub const FLOWCYTO_OSI_PORT: u16 = 47831;
pub const SIGCURVE_OSI_PORT: u16 = 47841;
pub const PIXELOGY_OSI_PORT: u16 = 47851;
pub const FIGSMITH_OSI_PORT: u16 = 47861;
pub const IOS_OSI_PORT: u16 = 47881;

pub const MIN_OSI_HMAC_SECRET_BYTES: usize = 16;
pub const DEFAULT_OSI_MAX_AGE_MS: i64 = 5 * 60 * 1000;
pub const DEFAULT_OSI_MAX_FUTURE_SKEW_MS: i64 = 30 * 1000;
pub const DEFAULT_OSI_REPLAY_CACHE_MAX: usize = 10_000;
pub const MAX_OSI_INBOX_ENVELOPES: usize = 512;
pub const MAX_OSI_HTTP_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_HTTP_CLIENT_TIMEOUT: Duration = Duration::from_secs(5);

/// Strictly bounded 6-app Open Science Infra peer allowlist.
/// Explicitly excludes `omnispatial`, `scperturb-cmap`, and any unknown peer.
pub const OSI_LIVE_V2_APPS: &[&str] = &[
    "pixelogy",
    "flowcyto",
    "pstash",
    "figsmith",
    "sigcurve",
    "openscienceinfra-ios",
];

/// Returns `true` iff `app` is in the strict 6-app OSI peer allowlist.
pub fn is_allowed_osi_peer(app: &str) -> bool {
    OSI_LIVE_V2_APPS.contains(&app)
}

/// Canonical port for a permitted OSI peer app.
pub fn osi_peer_port(app: &str) -> Option<u16> {
    match app {
        "pstash" => Some(PSTASH_OSI_PORT),
        "flowcyto" => Some(FLOWCYTO_OSI_PORT),
        "sigcurve" => Some(SIGCURVE_OSI_PORT),
        "pixelogy" => Some(PIXELOGY_OSI_PORT),
        "figsmith" => Some(FIGSMITH_OSI_PORT),
        "openscienceinfra-ios" => Some(IOS_OSI_PORT),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsiLiveV2Error {
    pub code: &'static str,
    pub message: String,
}

impl OsiLiveV2Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn http_status_line(&self) -> &'static str {
        match self.code {
            "OSI_AIRGAPPED_REFUSED" | "OSI_NON_LOOPBACK_HOST" => "403 Forbidden",
            "OSI_INVALID_SIGNATURE" | "OSI_EXPIRED_ENVELOPE" | "OSI_FUTURE_TIMESTAMP" => {
                "401 Unauthorized"
            }
            "OSI_REPLAY_DETECTED" => "409 Conflict",
            "OSI_APP_MISMATCH" | "OSI_INVALID_ENVELOPE" => "422 Unprocessable Entity",
            "OSI_WEAK_SECRET" => "500 Internal Server Error",
            _ => "400 Bad Request",
        }
    }
}

impl std::fmt::Display for OsiLiveV2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for OsiLiveV2Error {}

// ============================================================================
// 2. Hard Air-Gapped Refusal & Strict Loopback-Only URL / Address Validator
// ============================================================================

/// Enforces Hard Air-Gapped mode refusal for `osi-live-v2` live network IPC.
pub fn enforce_osi_airgap_policy(air_gapped: bool) -> Result<(), OsiLiveV2Error> {
    if air_gapped {
        return Err(OsiLiveV2Error::new(
            "OSI_AIRGAPPED_REFUSED",
            "Hard Air-Gapped mode refuses live osi-live-v2 loopback bridge traffic.",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopbackHost {
    Ipv4Loopback,
    Ipv6Loopback,
    Localhost,
}

impl LoopbackHost {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ipv4Loopback => "127.0.0.1",
            Self::Ipv6Loopback => "::1",
            Self::Localhost => "localhost",
        }
    }

    pub fn host_header(&self, port: u16) -> String {
        match self {
            Self::Ipv6Loopback => format!("[::1]:{port}"),
            _ => format!("{}:{port}", self.as_str()),
        }
    }

    pub fn socket_addr(&self, port: u16) -> SocketAddr {
        match self {
            Self::Ipv6Loopback => SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port),
            Self::Ipv4Loopback | Self::Localhost => {
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedLoopbackOsiUrl {
    pub raw: String,
    pub protocol: String,
    pub host: LoopbackHost,
    pub port: Option<u16>,
    pub path_and_query: String,
}

/// Strictly validates that a URL targets ONLY a local loopback endpoint
/// (`127.0.0.1`, `[::1]`, or `localhost`). Rejects external hosts, LAN IPs,
/// octal/decimal/shortened IPv4 (`0177.0.0.1`, `127.1`, `2130706433`),
/// `127.0.0.2`, IPv4-mapped IPv6 (`[::ffff:127.0.0.1]`), trailing dot (`localhost.`),
/// embedded credentials (`user@host`), port `:0`, control/whitespace chars, and
/// non-HTTP/WS schemes.
pub fn parse_loopback_osi_url(
    raw_url: &str,
    allowed_protocols: &[&str],
    require_port: bool,
) -> Option<ValidatedLoopbackOsiUrl> {
    if raw_url.is_empty() || raw_url.len() > 2048 {
        return None;
    }
    if raw_url
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == 0x7f || b == b'\\')
    {
        return None;
    }

    let (scheme_raw, after_scheme) = raw_url.split_once("://")?;
    let protocol = format!("{}:", scheme_raw.to_ascii_lowercase());
    if !allowed_protocols.contains(&protocol.as_str()) {
        return None;
    }

    let split_idx = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..split_idx];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }

    let remainder = &after_scheme[split_idx..];
    let path_without_fragment = remainder.split('#').next().unwrap_or("");
    let path_and_query = if path_without_fragment.is_empty() {
        "/".to_string()
    } else if path_without_fragment.starts_with('/') {
        path_without_fragment.to_string()
    } else {
        format!("/{path_without_fragment}")
    };

    let (raw_host, raw_port) = if authority.starts_with('[') {
        let close = authority.find(']')?;
        let host = &authority[..=close];
        let rest = &authority[close + 1..];
        if rest.is_empty() {
            (host, None)
        } else {
            let port_part = rest.strip_prefix(':')?;
            (host, Some(port_part))
        }
    } else if let Some((h, p)) = authority.split_once(':') {
        if p.contains(':') {
            return None;
        }
        (h, Some(p))
    } else {
        (authority, None)
    };

    let host = match raw_host.to_ascii_lowercase().as_str() {
        "127.0.0.1" => LoopbackHost::Ipv4Loopback,
        "localhost" => LoopbackHost::Localhost,
        "[::1]" => LoopbackHost::Ipv6Loopback,
        _ => return None,
    };

    let port = match raw_port {
        Some(p) => {
            if p.is_empty()
                || p.len() > 5
                || !p.bytes().all(|b| b.is_ascii_digit())
                || (p.len() > 1 && p.starts_with('0'))
            {
                return None;
            }
            let num: u32 = p.parse().ok()?;
            if !(1..=65535).contains(&num) {
                return None;
            }
            Some(num as u16)
        }
        None if require_port => return None,
        None => None,
    };

    Some(ValidatedLoopbackOsiUrl {
        raw: raw_url.to_string(),
        protocol,
        host,
        port,
        path_and_query,
    })
}

pub fn is_loopback_osi_url(raw_url: &str) -> bool {
    parse_loopback_osi_url(raw_url, &["http:", "https:", "ws:", "wss:"], false).is_some()
}

pub fn assert_loopback_osi_url(
    raw_url: &str,
    allowed_protocols: &[&str],
    require_port: bool,
) -> Result<ValidatedLoopbackOsiUrl, OsiLiveV2Error> {
    parse_loopback_osi_url(raw_url, allowed_protocols, require_port).ok_or_else(|| {
        OsiLiveV2Error::new(
            "OSI_NON_LOOPBACK_HOST",
            format!(
                "Rejected non-loopback or malformed OSI endpoint URL {raw_url:?}. Only 127.0.0.1, ::1, and localhost are permitted."
            ),
        )
    })
}

/// Bind a TCP listener strictly on loopback (`127.0.0.1` or `::1`), never on `0.0.0.0` or LAN.
pub fn bind_strict_loopback_listener(ip: IpAddr, port: u16) -> Result<TcpListener, OsiLiveV2Error> {
    if !ip.is_loopback() {
        return Err(OsiLiveV2Error::new(
            "OSI_NON_LOOPBACK_HOST",
            format!("Refusing to bind osi-live-v2 listener on non-loopback IP {ip}."),
        ));
    }
    TcpListener::bind(SocketAddr::new(ip, port)).map_err(|e| {
        OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("Failed to bind loopback osi-live-v2 listener on {ip}:{port}: {e}"),
        )
    })
}

// ============================================================================
// 3. Pure-Rust RFC 2104 HMAC-SHA256, Constant-Time Compare & Nonces
// ============================================================================

/// Standard RFC 2104 HMAC-SHA256 implemented directly over `sha2::Sha256`
/// (reuses existing `sha2` dependency without modifying `Cargo.toml`).
pub fn hmac_sha256_raw(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let digest = Sha256::digest(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0u8; BLOCK_SIZE];
    let mut opad = [0u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let outer_digest = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_digest);
    out
}

pub fn hmac_sha256_checked(secret: &[u8], message: &[u8]) -> Result<[u8; 32], OsiLiveV2Error> {
    if secret.len() < MIN_OSI_HMAC_SECRET_BYTES {
        return Err(OsiLiveV2Error::new(
            "OSI_WEAK_SECRET",
            format!(
                "OSI HMAC secret must be at least {MIN_OSI_HMAC_SECRET_BYTES} bytes; got {}",
                secret.len()
            ),
        ));
    }
    Ok(hmac_sha256_raw(secret, message))
}

/// Constant-time byte-slice equality (zero early exits on content mismatch).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

pub fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn decode_lower_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    if !hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in hex.as_bytes().chunks_exact(2).enumerate() {
        let s = std::str::from_utf8(pair).ok()?;
        out[i] = u8::from_str_radix(s, 16).ok()?;
    }
    Some(out)
}

pub fn is_valid_osi_nonce(nonce: &str) -> bool {
    (16..=128).contains(&nonce.len())
        && nonce
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn generate_osi_nonce(byte_len: usize) -> Result<String, OsiLiveV2Error> {
    let len = byte_len.clamp(12, 64);
    let mut raw = vec![0u8; len];
    getrandom::fill(&mut raw).map_err(|e| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("OS CSPRNG failed: {e}"))
    })?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&raw))
}

// ============================================================================
// 4. Pure-Rust RFC 8785 (JCS) Canonical JSON (Bit-Identical to TS `canonicalJson`)
// ============================================================================

fn write_canonical_json(value: &Value, out: &mut String) -> Result<(), OsiLiveV2Error> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(u) = n.as_u64() {
                let _ = write!(out, "{u}");
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(OsiLiveV2Error::new(
                        "OSI_INVALID_ENVELOPE",
                        "RFC 8785 canonical JSON forbids NaN and Infinity.",
                    ));
                }
                if f == 0.0 {
                    out.push('0');
                } else if f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_991.0 {
                    let _ = write!(out, "{}", f as i64);
                } else {
                    let s = serde_json::to_string(&f).map_err(|e| {
                        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("Number format: {e}"))
                    })?;
                    out.push_str(&s);
                }
            } else {
                return Err(OsiLiveV2Error::new(
                    "OSI_INVALID_ENVELOPE",
                    "Unsupported non-finite JSON number.",
                ));
            }
        }
        Value::String(s) => {
            let escaped = serde_json::to_string(s).map_err(|e| {
                OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("String format: {e}"))
            })?;
            out.push_str(&escaped);
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            // RFC 8785: sort object keys by UTF-16 code units (matches JS String comparison).
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let escaped_k = serde_json::to_string(k).map_err(|e| {
                    OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("Key format: {e}"))
                })?;
                out.push_str(&escaped_k);
                out.push(':');
                write_canonical_json(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Deterministic RFC 8785 canonical JSON matching `packages/pixelogy-core/src/utils/hash.ts`
/// byte-for-byte.
pub fn canonical_json_rfc8785(value: &Value) -> Result<String, OsiLiveV2Error> {
    let mut out = String::new();
    write_canonical_json(value, &mut out)?;
    Ok(out)
}

// ============================================================================
// 5. Pure-Rust RFC 3339 Timestamp Parsing & Formatting (Zero External Crates)
// ============================================================================

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parses an RFC 3339 / ISO-8601 timestamp with explicit offset (`Z` or `±HH:MM`)
/// into Unix epoch milliseconds.
pub fn parse_rfc3339_to_epoch_ms(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || (bytes[10] != b'T' && bytes[10] != b't')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    let hour: u32 = s.get(11..13)?.parse().ok()?;
    let minute: u32 = s.get(14..16)?.parse().ok()?;
    let second: u32 = s.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }

    let mut pos = 19usize;
    let mut millis = 0i64;
    if pos < bytes.len() && bytes[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac = &s[frac_start..pos];
        if frac.is_empty() {
            return None;
        }
        let mut scale = 100i64;
        for ch in frac.bytes().take(3) {
            millis += i64::from(ch - b'0') * scale;
            scale /= 10;
        }
    }

    let tz = &s[pos..];
    let offset_secs: i64 = if tz == "Z" || tz == "z" {
        0
    } else if tz.len() == 6
        && (tz.as_bytes()[0] == b'+' || tz.as_bytes()[0] == b'-')
        && tz.as_bytes()[3] == b':'
    {
        let sign = if tz.as_bytes()[0] == b'+' { 1 } else { -1 };
        let tz_h: i64 = tz.get(1..3)?.parse().ok()?;
        let tz_m: i64 = tz.get(4..6)?.parse().ok()?;
        if !(0..=23).contains(&tz_h) || !(0..=59).contains(&tz_m) {
            return None;
        }
        sign * (tz_h * 3600 + tz_m * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second)
        - offset_secs;
    Some(secs * 1000 + millis)
}

pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn format_epoch_ms_iso8601(ms: i64) -> String {
    let total_secs = ms.div_euclid(1000);
    let millis = ms.rem_euclid(1000);
    let days = total_secs.div_euclid(86_400);
    let rem = total_secs.rem_euclid(86_400) as u64;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

// ============================================================================
// 6. OpenScienceInfra-iOS `663899b` Exact `snake_case` Wire Enums
// ============================================================================

/// Apple Pencil hardware generation enum matching OpenScienceInfra-iOS `663899b`
/// and TypeScript `IosPencilGenerationV2` byte-for-byte.
/// Explicit `#[serde(rename = ...)]` is required because `serde`'s default
/// `rename_all = "snake_case"` omits underscores before digits (`apple_pencil1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IosPencilGenerationV2 {
    #[serde(rename = "apple_pencil_1")]
    ApplePencil1,
    #[serde(rename = "apple_pencil_2")]
    ApplePencil2,
    #[serde(rename = "apple_pencil_usb_c")]
    ApplePencilUsbC,
    #[serde(rename = "apple_pencil_pro")]
    ApplePencilPro,
}

/// ANSI/SLAS 1-2004 96-well microplate span axes matching OpenScienceInfra-iOS `663899b`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Plate96SpanAxis {
    #[default]
    OuterLength,
    OuterWidth,
    #[serde(rename = "well_span_12_cols")]
    WellSpan12Cols,
    #[serde(rename = "well_span_8_rows")]
    WellSpan8Rows,
    WellPitch,
}

impl Plate96SpanAxis {
    pub fn physical_mm(self) -> f64 {
        match self {
            Self::OuterLength => 127.76,
            Self::OuterWidth => 85.48,
            Self::WellSpan12Cols => 99.0,
            Self::WellSpan8Rows => 63.0,
            Self::WellPitch => 9.0,
        }
    }
}

/// Physical bench calibration standard matching OpenScienceInfra-iOS `663899b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CaptureCalibrationReference {
    #[serde(rename = "petri_dish_90mm", rename_all = "camelCase")]
    PetriDish90mm {
        measured_diameter_px: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diameter_mm: Option<f64>,
    },
    #[serde(rename = "plate_96_well", rename_all = "camelCase")]
    Plate96Well {
        measured_span_px: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        span_axis: Option<Plate96SpanAxis>,
    },
    #[serde(rename = "fiducial_ruler", rename_all = "camelCase")]
    FiducialRuler {
        measured_span_px: f64,
        known_length_mm: f64,
    },
}

// ============================================================================
// 7. Signed Envelope, Replay Guard, Signing & Constant-Time Verification
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OsiSignedEnvelopeV2 {
    pub protocol: String,
    pub envelope_id: String,
    pub source_app: String,
    pub target_app: String,
    pub message_type: String,
    pub sent_at_iso: String,
    pub nonce: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    pub payload: Value,
    pub hmac_alg: String,
    pub hmac_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OsiLiveV2Ack {
    pub protocol: String,
    pub kind: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub received_at_ms: i64,
}

/// Bounded FIFO + TTL replay-protection cache tracking `"{sourceApp}:{nonce}" -> expires_at_ms`.
#[derive(Debug)]
pub struct OsiReplayGuard {
    seen: HashMap<String, i64>,
    order: VecDeque<String>,
    max_age_ms: i64,
    max_entries: usize,
}

impl Default for OsiReplayGuard {
    fn default() -> Self {
        Self::new(DEFAULT_OSI_MAX_AGE_MS, DEFAULT_OSI_REPLAY_CACHE_MAX)
    }
}

impl OsiReplayGuard {
    pub fn new(max_age_ms: i64, max_entries: usize) -> Self {
        Self {
            seen: HashMap::new(),
            order: VecDeque::new(),
            max_age_ms: max_age_ms.max(1_000),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    pub fn prune(&mut self, now_ms: i64) -> usize {
        let before = self.seen.len();
        self.seen.retain(|_, exp| *exp > now_ms);
        while let Some(front) = self.order.front() {
            if !self.seen.contains_key(front) {
                self.order.pop_front();
            } else {
                break;
            }
        }
        before.saturating_sub(self.seen.len())
    }

    pub fn record(
        &mut self,
        source_app: &str,
        nonce: &str,
        now_ms: i64,
    ) -> Result<(), OsiLiveV2Error> {
        self.prune(now_ms);
        let key = format!("{source_app}:{nonce}");
        if let Some(&exp) = self.seen.get(&key) {
            if exp > now_ms {
                return Err(OsiLiveV2Error::new(
                    "OSI_REPLAY_DETECTED",
                    format!("Replayed osi-live-v2 nonce detected for sourceApp={source_app:?}."),
                ));
            }
        }
        while self.seen.len() >= self.max_entries {
            if let Some(oldest) = self.order.pop_front() {
                self.seen.remove(&oldest);
            } else {
                break;
            }
        }
        self.seen.insert(key.clone(), now_ms + self.max_age_ms);
        self.order.push_back(key);
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SignEnvelopeParams {
    pub source_app: String,
    pub target_app: String,
    pub payload: Value,
    pub envelope_id: Option<String>,
    pub sent_at_iso: Option<String>,
    pub nonce: Option<String>,
    pub seq: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct VerifyEnvelopeOptions<'a> {
    pub now_ms: i64,
    pub max_age_ms: i64,
    pub max_future_skew_ms: i64,
    pub expected_source_app: Option<&'a str>,
    pub expected_target_app: Option<&'a str>,
    pub origin_url: Option<&'a str>,
    pub air_gapped: bool,
}

impl Default for VerifyEnvelopeOptions<'_> {
    fn default() -> Self {
        Self {
            now_ms: now_epoch_ms(),
            max_age_ms: DEFAULT_OSI_MAX_AGE_MS,
            max_future_skew_ms: DEFAULT_OSI_MAX_FUTURE_SKEW_MS,
            expected_source_app: None,
            expected_target_app: Some("pixelogy"),
            origin_url: None,
            air_gapped: false,
        }
    }
}

fn extract_payload_kind(payload: &Value) -> Result<&str, OsiLiveV2Error> {
    payload
        .as_object()
        .and_then(|o| o.get("kind"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            OsiLiveV2Error::new(
                "OSI_INVALID_ENVELOPE",
                "payload must be a JSON object with a non-empty string \"kind\".",
            )
        })
}

#[allow(clippy::too_many_arguments)]
fn build_unsigned_envelope_value(
    envelope_id: &str,
    source_app: &str,
    target_app: &str,
    message_type: &str,
    sent_at_iso: &str,
    nonce: &str,
    seq: Option<u64>,
    payload: &Value,
) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("protocol".to_string(), json!(OSI_LIVE_V2_PROTOCOL));
    map.insert("envelopeId".to_string(), json!(envelope_id));
    map.insert("sourceApp".to_string(), json!(source_app));
    map.insert("targetApp".to_string(), json!(target_app));
    map.insert("messageType".to_string(), json!(message_type));
    map.insert("sentAtIso".to_string(), json!(sent_at_iso));
    map.insert("nonce".to_string(), json!(nonce));
    if let Some(s) = seq {
        map.insert("seq".to_string(), json!(s));
    }
    map.insert("payload".to_string(), payload.clone());
    Value::Object(map)
}

pub fn build_envelope_signing_input(unsigned: &Value) -> Result<Vec<u8>, OsiLiveV2Error> {
    let canonical = canonical_json_rfc8785(unsigned)?;
    Ok(format!("{OSI_LIVE_V2_PROTOCOL}\n{canonical}").into_bytes())
}

/// Signs an `osi-live-v2` payload with HMAC-SHA256 over RFC 8785 canonical JSON.
pub fn sign_osi_envelope(
    params: SignEnvelopeParams,
    secret: &[u8],
) -> Result<OsiSignedEnvelopeV2, OsiLiveV2Error> {
    if !is_allowed_osi_peer(&params.source_app) {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            format!(
                "sourceApp {:?} is not in the OSI peer allowlist.",
                params.source_app
            ),
        ));
    }
    if !is_allowed_osi_peer(&params.target_app) {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            format!(
                "targetApp {:?} is not in the OSI peer allowlist.",
                params.target_app
            ),
        ));
    }
    if params.source_app == params.target_app {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            "sourceApp and targetApp must differ to prevent reflection attacks.",
        ));
    }

    let message_type = extract_payload_kind(&params.payload)?.to_string();
    let nonce = match params.nonce {
        Some(n) => n,
        None => generate_osi_nonce(24)?,
    };
    if !is_valid_osi_nonce(&nonce) {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "nonce must be 16..=128 URL-safe base64/alphanumeric characters.",
        ));
    }

    let sent_at_iso = match params.sent_at_iso {
        Some(iso) => {
            if parse_rfc3339_to_epoch_ms(&iso).is_none() {
                return Err(OsiLiveV2Error::new(
                    "OSI_INVALID_ENVELOPE",
                    format!("Invalid RFC 3339 sentAtIso {iso:?}."),
                ));
            }
            iso
        }
        None => format_epoch_ms_iso8601(now_epoch_ms()),
    };

    let envelope_id = match params.envelope_id {
        Some(id) => id,
        None => format!("osi_{}", generate_osi_nonce(16)?),
    };
    if envelope_id.is_empty() || envelope_id.len() > 128 {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "envelopeId must be 1..=128 characters.",
        ));
    }

    let unsigned = build_unsigned_envelope_value(
        &envelope_id,
        &params.source_app,
        &params.target_app,
        &message_type,
        &sent_at_iso,
        &nonce,
        params.seq,
        &params.payload,
    );
    let signing_bytes = build_envelope_signing_input(&unsigned)?;
    let mac = hmac_sha256_checked(secret, &signing_bytes)?;

    Ok(OsiSignedEnvelopeV2 {
        protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
        envelope_id,
        source_app: params.source_app,
        target_app: params.target_app,
        message_type,
        sent_at_iso,
        nonce,
        seq: params.seq,
        payload: params.payload,
        hmac_alg: "HMAC-SHA256".to_string(),
        hmac_sha256: bytes_to_lower_hex(&mac),
    })
}

/// Verifies an inbound `osi-live-v2` JSON envelope:
/// 1. Hard Air-Gapped mode refusal
/// 2. Optional loopback origin check
/// 3. Strict 6-app peer allowlist + anti-reflection + target check
/// 4. Timestamp TTL & future clock-skew bounds
/// 5. Constant-time HMAC-SHA256 over RFC 8785 canonical JSON
/// 6. Post-authentication replay-nonce registration
pub fn verify_osi_envelope_value(
    raw: &Value,
    secret: &[u8],
    options: &VerifyEnvelopeOptions<'_>,
    replay_guard: Option<&mut OsiReplayGuard>,
) -> Result<OsiSignedEnvelopeV2, OsiLiveV2Error> {
    enforce_osi_airgap_policy(options.air_gapped)?;

    if secret.len() < MIN_OSI_HMAC_SECRET_BYTES {
        return Err(OsiLiveV2Error::new(
            "OSI_WEAK_SECRET",
            format!("OSI HMAC secret must be at least {MIN_OSI_HMAC_SECRET_BYTES} bytes."),
        ));
    }

    if let Some(origin) = options.origin_url {
        assert_loopback_osi_url(origin, &["http:", "https:", "ws:", "wss:"], false)?;
    }

    let obj = raw.as_object().ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Envelope must be a JSON object.")
    })?;

    if obj.get("protocol").and_then(Value::as_str) != Some(OSI_LIVE_V2_PROTOCOL) {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "Envelope protocol must be \"osi-live-v2\".",
        ));
    }
    if obj.get("hmacAlg").and_then(Value::as_str) != Some("HMAC-SHA256") {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "Envelope hmacAlg must be \"HMAC-SHA256\".",
        ));
    }

    let envelope_id = obj
        .get("envelopeId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .ok_or_else(|| {
            OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "envelopeId must be 1..=128 chars.")
        })?;

    let source_app = obj
        .get("sourceApp")
        .and_then(Value::as_str)
        .ok_or_else(|| OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing sourceApp."))?;
    let target_app = obj
        .get("targetApp")
        .and_then(Value::as_str)
        .ok_or_else(|| OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing targetApp."))?;

    if !is_allowed_osi_peer(source_app) {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            format!("Rejected disallowed or unknown sourceApp {source_app:?}."),
        ));
    }
    if !is_allowed_osi_peer(target_app) {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            format!("Rejected disallowed or unknown targetApp {target_app:?}."),
        ));
    }
    if source_app == target_app {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            "sourceApp and targetApp must differ to prevent reflection attacks.",
        ));
    }
    if let Some(exp_src) = options.expected_source_app {
        if source_app != exp_src {
            return Err(OsiLiveV2Error::new(
                "OSI_APP_MISMATCH",
                format!("Expected sourceApp={exp_src:?}, received {source_app:?}."),
            ));
        }
    }
    if let Some(exp_tgt) = options.expected_target_app {
        if target_app != exp_tgt {
            return Err(OsiLiveV2Error::new(
                "OSI_APP_MISMATCH",
                format!("Expected targetApp={exp_tgt:?}, received {target_app:?}."),
            ));
        }
    }

    let message_type = obj
        .get("messageType")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing messageType."))?;

    let payload = obj
        .get("payload")
        .ok_or_else(|| OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing payload."))?;
    let payload_kind = extract_payload_kind(payload)?;
    if payload_kind != message_type {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("messageType {message_type:?} does not match payload.kind {payload_kind:?}."),
        ));
    }

    let nonce = obj
        .get("nonce")
        .and_then(Value::as_str)
        .filter(|n| is_valid_osi_nonce(n))
        .ok_or_else(|| {
            OsiLiveV2Error::new(
                "OSI_INVALID_ENVELOPE",
                "nonce must be 16..=128 URL-safe base64/alphanumeric characters.",
            )
        })?;

    let sent_at_iso = obj
        .get("sentAtIso")
        .and_then(Value::as_str)
        .ok_or_else(|| OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing sentAtIso."))?;
    let sent_ms = parse_rfc3339_to_epoch_ms(sent_at_iso).ok_or_else(|| {
        OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("Invalid RFC 3339 sentAtIso {sent_at_iso:?}."),
        )
    })?;
    if options.now_ms - sent_ms > options.max_age_ms {
        return Err(OsiLiveV2Error::new(
            "OSI_EXPIRED_ENVELOPE",
            format!(
                "OSI envelope expired ({}s old; max {}s).",
                (options.now_ms - sent_ms) / 1000,
                options.max_age_ms / 1000
            ),
        ));
    }
    if sent_ms - options.now_ms > options.max_future_skew_ms {
        return Err(OsiLiveV2Error::new(
            "OSI_FUTURE_TIMESTAMP",
            format!(
                "OSI envelope timestamp is {}s in the future (max {}s).",
                (sent_ms - options.now_ms) / 1000,
                options.max_future_skew_ms / 1000
            ),
        ));
    }

    let seq = match obj.get("seq") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| {
            OsiLiveV2Error::new(
                "OSI_INVALID_ENVELOPE",
                "seq must be a non-negative integer.",
            )
        })?),
    };

    let provided_hex = obj
        .get("hmacSha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            OsiLiveV2Error::new("OSI_INVALID_SIGNATURE", "Missing hmacSha256 hex digest.")
        })?;
    let provided_mac = decode_lower_hex_32(provided_hex).ok_or_else(|| {
        OsiLiveV2Error::new(
            "OSI_INVALID_SIGNATURE",
            "hmacSha256 must be a 64-char lowercase hex SHA-256 digest.",
        )
    })?;

    let unsigned = build_unsigned_envelope_value(
        envelope_id,
        source_app,
        target_app,
        message_type,
        sent_at_iso,
        nonce,
        seq,
        payload,
    );
    let signing_bytes = build_envelope_signing_input(&unsigned)?;
    let expected_mac = hmac_sha256_checked(secret, &signing_bytes)?;

    if !constant_time_eq(&expected_mac, &provided_mac) {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_SIGNATURE",
            "HMAC-SHA256 verification failed: envelope was tampered or signed with wrong secret.",
        ));
    }

    // Record replay nonce STRICTLY AFTER cryptographic authentication succeeds.
    if let Some(guard) = replay_guard {
        guard.record(source_app, nonce, options.now_ms)?;
    }

    Ok(OsiSignedEnvelopeV2 {
        protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
        envelope_id: envelope_id.to_string(),
        source_app: source_app.to_string(),
        target_app: target_app.to_string(),
        message_type: message_type.to_string(),
        sent_at_iso: sent_at_iso.to_string(),
        nonce: nonce.to_string(),
        seq,
        payload: payload.clone(),
        hmac_alg: "HMAC-SHA256".to_string(),
        hmac_sha256: provided_hex.to_string(),
    })
}

/// Verifies optional header-based HMAC-SHA256 authentication (`X-OSI-Protocol`,
/// `X-OSI-Source-App`, `X-OSI-Timestamp`, `X-OSI-Nonce`, `X-OSI-Signature`)
/// with 100% parity with FigSmith `:47861`.
pub fn verify_osi_http_headers(
    method: &str,
    path: &str,
    headers: &[(String, String)],
    secret: &[u8],
    self_app: &str,
    now_ms: i64,
) -> Result<String, OsiLiveV2Error> {
    let get_hdr = |name: &str| -> Option<&str> {
        let mut found: Option<&str> = None;
        for (k, v) in headers {
            if k.eq_ignore_ascii_case(name) {
                if found.is_some() {
                    return None;
                }
                found = Some(v.trim());
            }
        }
        found.filter(|s| !s.is_empty())
    };

    let proto = get_hdr("x-osi-protocol").ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing X-OSI-Protocol header.")
    })?;
    if proto != OSI_LIVE_V2_PROTOCOL {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "X-OSI-Protocol must be \"osi-live-v2\".",
        ));
    }
    let source_app = get_hdr("x-osi-source-app").ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing X-OSI-Source-App header.")
    })?;
    if !is_allowed_osi_peer(source_app) || source_app == self_app {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            format!("Invalid or reflected X-OSI-Source-App {source_app:?}."),
        ));
    }
    let ts = get_hdr("x-osi-timestamp").ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Missing X-OSI-Timestamp header.")
    })?;
    let sent_ms = parse_rfc3339_to_epoch_ms(ts).ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Invalid X-OSI-Timestamp header.")
    })?;
    if now_ms - sent_ms > DEFAULT_OSI_MAX_AGE_MS {
        return Err(OsiLiveV2Error::new(
            "OSI_EXPIRED_ENVELOPE",
            "X-OSI-Timestamp header expired.",
        ));
    }
    if sent_ms - now_ms > DEFAULT_OSI_MAX_FUTURE_SKEW_MS {
        return Err(OsiLiveV2Error::new(
            "OSI_FUTURE_TIMESTAMP",
            "X-OSI-Timestamp header exceeds future clock skew.",
        ));
    }
    let nonce = get_hdr("x-osi-nonce")
        .filter(|n| is_valid_osi_nonce(n))
        .ok_or_else(|| {
            OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Invalid X-OSI-Nonce header.")
        })?;
    let sig_hex = get_hdr("x-osi-signature").ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_SIGNATURE", "Missing X-OSI-Signature header.")
    })?;
    let provided_mac = decode_lower_hex_32(sig_hex).ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_SIGNATURE", "Malformed X-OSI-Signature hex.")
    })?;

    let signing_input = format!(
        "{OSI_LIVE_V2_PROTOCOL}\n{}\n{path}\n{source_app}\n{ts}\n{nonce}",
        method.to_ascii_uppercase()
    );
    let expected_mac = hmac_sha256_checked(secret, signing_input.as_bytes())?;
    if !constant_time_eq(&expected_mac, &provided_mac) {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_SIGNATURE",
            "X-OSI-Signature HMAC-SHA256 mismatch.",
        ));
    }
    Ok(source_app.to_string())
}

// ============================================================================
// 8. Stateful `:47851` Bridge Handler & Loopback HTTP Client
// ============================================================================

#[derive(Debug)]
struct OsiBridgeInner {
    replay_guard: OsiReplayGuard,
    inbox: VecDeque<OsiSignedEnvelopeV2>,
}

/// Thread-safe runtime state for Pixelogy's `:47851` `osi-live-v2` loopback bridge.
#[derive(Debug, Clone)]
pub struct OsiLiveV2BridgeState {
    secret: Arc<Vec<u8>>,
    inner: Arc<Mutex<OsiBridgeInner>>,
}

impl OsiLiveV2BridgeState {
    /// Creates bridge state from `PIXELOGY_OSI_HMAC_SECRET` env var (if >= 16 bytes)
    /// falling back to the `0600` desktop bearer token.
    pub fn from_env_or_token(fallback_token: &str) -> Result<Self, OsiLiveV2Error> {
        let env_secret = std::env::var("PIXELOGY_OSI_HMAC_SECRET")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| s.len() >= MIN_OSI_HMAC_SECRET_BYTES);
        let chosen = env_secret.as_deref().unwrap_or(fallback_token);
        Self::new(chosen.as_bytes().to_vec())
    }

    pub fn new(secret: Vec<u8>) -> Result<Self, OsiLiveV2Error> {
        if secret.len() < MIN_OSI_HMAC_SECRET_BYTES {
            return Err(OsiLiveV2Error::new(
                "OSI_WEAK_SECRET",
                format!("OSI HMAC secret must be at least {MIN_OSI_HMAC_SECRET_BYTES} bytes."),
            ));
        }
        Ok(Self {
            secret: Arc::new(secret),
            inner: Arc::new(Mutex::new(OsiBridgeInner {
                replay_guard: OsiReplayGuard::default(),
                inbox: VecDeque::with_capacity(64),
            })),
        })
    }

    pub fn secret_bytes(&self) -> &[u8] {
        &self.secret
    }

    pub fn inbox_len(&self) -> usize {
        self.inner.lock().map(|g| g.inbox.len()).unwrap_or(0)
    }

    pub fn drain_inbox(&self) -> Vec<OsiSignedEnvelopeV2> {
        self.inner
            .lock()
            .map(|mut g| g.inbox.drain(..).collect())
            .unwrap_or_default()
    }

    /// Verifies and records an inbound `osi-live-v2` JSON envelope.
    pub fn ingest_envelope_bytes(
        &self,
        body: &[u8],
        air_gapped: bool,
        now_ms: i64,
    ) -> Result<OsiSignedEnvelopeV2, OsiLiveV2Error> {
        enforce_osi_airgap_policy(air_gapped)?;
        let val: Value = serde_json::from_slice(body).map_err(|e| {
            OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("Malformed JSON body: {e}"))
        })?;
        let mut guard = self.inner.lock().map_err(|_| {
            OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "OSI bridge state lock poisoned.")
        })?;
        let opts = VerifyEnvelopeOptions {
            now_ms,
            max_age_ms: DEFAULT_OSI_MAX_AGE_MS,
            max_future_skew_ms: DEFAULT_OSI_MAX_FUTURE_SKEW_MS,
            expected_source_app: None,
            expected_target_app: Some("pixelogy"),
            origin_url: None,
            air_gapped,
        };
        let verified =
            verify_osi_envelope_value(&val, &self.secret, &opts, Some(&mut guard.replay_guard))?;
        while guard.inbox.len() >= MAX_OSI_INBOX_ENVELOPES {
            guard.inbox.pop_front();
        }
        guard.inbox.push_back(verified.clone());
        Ok(verified)
    }
}

/// Returns `true` if `path` is handled by the `:47851` `osi-live-v2` bridge module.
pub fn is_osi_live_v2_http_path(path: &str) -> bool {
    matches!(
        path,
        OSI_LIVE_V2_HTTP_PATH
            | OSI_LIVE_V2_BIOSUITE_HTTP_PATH
            | OSI_LIVE_V2_STATUS_PATH
            | OSI_LIVE_V2_BIOSUITE_STATUS_PATH
    )
}

/// Handles HTTP requests to `/osi-live-v2`, `/api/biosuite/osi-live-v2`, and their `/status`
/// endpoints, returning `(http_status_line, json_body)`.
pub fn handle_osi_live_v2_http_request(
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    state: &OsiLiveV2BridgeState,
    air_gapped: bool,
    now_ms: i64,
) -> (&'static str, String) {
    if method == "GET"
        && (path == OSI_LIVE_V2_STATUS_PATH || path == OSI_LIVE_V2_BIOSUITE_STATUS_PATH)
    {
        let status_body = json!({
            "ok": !air_gapped,
            "protocol": OSI_LIVE_V2_PROTOCOL,
            "app": "pixelogy",
            "port": PIXELOGY_OSI_PORT,
            "airGapped": air_gapped,
            "allowedPeers": OSI_LIVE_V2_APPS,
            "inboxCount": state.inbox_len(),
            "ports": {
                "pstash": PSTASH_OSI_PORT,
                "flowcyto": FLOWCYTO_OSI_PORT,
                "sigcurve": SIGCURVE_OSI_PORT,
                "pixelogy": PIXELOGY_OSI_PORT,
                "figsmith": FIGSMITH_OSI_PORT,
                "openscienceinfra-ios": IOS_OSI_PORT,
            }
        })
        .to_string();
        return if air_gapped {
            ("403 Forbidden", status_body)
        } else {
            ("200 OK", status_body)
        };
    }

    if method != "POST" || (path != OSI_LIVE_V2_HTTP_PATH && path != OSI_LIVE_V2_BIOSUITE_HTTP_PATH)
    {
        let ack = OsiLiveV2Ack {
            protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
            kind: "osi.ack.v2".to_string(),
            ok: false,
            envelope_id: None,
            message_type: None,
            source_app: None,
            target_app: None,
            code: Some("OSI_INVALID_ENVELOPE".to_string()),
            error: Some(format!("Method {method} not allowed on {path}")),
            received_at_ms: now_ms,
        };
        return (
            "405 Method Not Allowed",
            serde_json::to_string(&ack).unwrap_or_else(|_| "{}".to_string()),
        );
    }

    if let Err(err) = enforce_osi_airgap_policy(air_gapped) {
        let status_line = err.http_status_line();
        let ack = OsiLiveV2Ack {
            protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
            kind: "osi.ack.v2".to_string(),
            ok: false,
            envelope_id: None,
            message_type: None,
            source_app: None,
            target_app: None,
            code: Some(err.code.to_string()),
            error: Some(err.message),
            received_at_ms: now_ms,
        };
        return (
            status_line,
            serde_json::to_string(&ack).unwrap_or_else(|_| "{}".to_string()),
        );
    }

    // If caller supplied X-OSI-Signature header, verify header HMAC before body ingestion.
    if headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("x-osi-signature"))
    {
        if let Err(err) = verify_osi_http_headers(
            method,
            path,
            headers,
            state.secret_bytes(),
            "pixelogy",
            now_ms,
        ) {
            let status_line = err.http_status_line();
            let ack = OsiLiveV2Ack {
                protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
                kind: "osi.ack.v2".to_string(),
                ok: false,
                envelope_id: None,
                message_type: None,
                source_app: None,
                target_app: None,
                code: Some(err.code.to_string()),
                error: Some(err.message),
                received_at_ms: now_ms,
            };
            return (
                status_line,
                serde_json::to_string(&ack).unwrap_or_else(|_| "{}".to_string()),
            );
        }
    }

    match state.ingest_envelope_bytes(body, air_gapped, now_ms) {
        Ok(env) => {
            let ack = OsiLiveV2Ack {
                protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
                kind: "osi.ack.v2".to_string(),
                ok: true,
                envelope_id: Some(env.envelope_id),
                message_type: Some(env.message_type),
                source_app: Some(env.source_app),
                target_app: Some(env.target_app),
                code: None,
                error: None,
                received_at_ms: now_ms,
            };
            (
                "200 OK",
                serde_json::to_string(&ack).unwrap_or_else(|_| "{}".to_string()),
            )
        }
        Err(err) => {
            let status_line = err.http_status_line();
            let ack = OsiLiveV2Ack {
                protocol: OSI_LIVE_V2_PROTOCOL.to_string(),
                kind: "osi.ack.v2".to_string(),
                ok: false,
                envelope_id: None,
                message_type: None,
                source_app: None,
                target_app: None,
                code: Some(err.code.to_string()),
                error: Some(err.message),
                received_at_ms: now_ms,
            };
            (
                status_line,
                serde_json::to_string(&ack).unwrap_or_else(|_| "{}".to_string()),
            )
        }
    }
}

/// Strictly loopback-only HTTP client for pushing signed `osi-live-v2` envelopes
/// from Pixelogy to a local sibling OSI peer (never dials non-loopback addresses and
/// refuses all traffic under Hard Air-Gapped mode).
pub fn send_osi_live_v2_http(
    url: &str,
    envelope: &OsiSignedEnvelopeV2,
    air_gapped: bool,
    timeout: Option<Duration>,
) -> Result<(u16, OsiLiveV2Ack), OsiLiveV2Error> {
    enforce_osi_airgap_policy(air_gapped)?;
    let validated = assert_loopback_osi_url(url, &["http:"], true)?;
    let port = validated.port.ok_or_else(|| {
        OsiLiveV2Error::new(
            "OSI_NON_LOOPBACK_HOST",
            "Explicit port required for loopback HTTP.",
        )
    })?;

    if !is_allowed_osi_peer(&envelope.source_app) || !is_allowed_osi_peer(&envelope.target_app) {
        return Err(OsiLiveV2Error::new(
            "OSI_APP_MISMATCH",
            "Envelope sourceApp or targetApp is not in the OSI peer allowlist.",
        ));
    }

    let body = serde_json::to_string(envelope).map_err(|e| {
        OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("Failed to serialize envelope: {e}"),
        )
    })?;
    let addr = validated.host.socket_addr(port);
    let io_timeout = timeout.unwrap_or(DEFAULT_HTTP_CLIENT_TIMEOUT);

    let mut stream = TcpStream::connect_timeout(&addr, io_timeout).map_err(|e| {
        OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("Failed to connect to loopback peer {addr}: {e}"),
        )
    })?;
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));

    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nX-OSI-Protocol: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        validated.path_and_query,
        validated.host.host_header(port),
        OSI_LIVE_V2_PROTOCOL,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).map_err(|e| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", format!("HTTP write failed: {e}"))
    })?;

    let mut raw_resp = Vec::new();
    let mut limited = stream.take((MAX_OSI_HTTP_RESPONSE_BYTES as u64).saturating_add(1));
    if let Err(e) = limited.read_to_end(&mut raw_resp) {
        if e.kind() != ErrorKind::UnexpectedEof {
            return Err(OsiLiveV2Error::new(
                "OSI_INVALID_ENVELOPE",
                format!("HTTP read failed: {e}"),
            ));
        }
    }
    if raw_resp.len() > MAX_OSI_HTTP_RESPONSE_BYTES {
        return Err(OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            "Loopback peer HTTP response exceeded size limit.",
        ));
    }

    let resp_str = String::from_utf8_lossy(&raw_resp);
    let (head, resp_body) = resp_str.split_once("\r\n\r\n").ok_or_else(|| {
        OsiLiveV2Error::new("OSI_INVALID_ENVELOPE", "Malformed HTTP response from peer.")
    })?;
    let status_code = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| {
            OsiLiveV2Error::new(
                "OSI_INVALID_ENVELOPE",
                "Missing HTTP status code from peer.",
            )
        })?;

    let ack: OsiLiveV2Ack = serde_json::from_str(resp_body.trim()).map_err(|e| {
        OsiLiveV2Error::new(
            "OSI_INVALID_ENVELOPE",
            format!("Peer returned non-ACK JSON body: {e}"),
        )
    })?;

    Ok((status_code, ack))
}

// ============================================================================
// 9. Comprehensive Pure-Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    const TEST_SECRET: &[u8] = b"osi-live-v2-loopback-hmac-secret-key-0123456789abcdef";

    #[test]
    fn rfc4231_hmac_sha256_official_test_vectors() {
        // Test Case 1: 20 bytes of 0x0b, data = "Hi There"
        let tc1 = hmac_sha256_raw(&[0x0b; 20], b"Hi There");
        assert_eq!(
            bytes_to_lower_hex(&tc1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );

        // Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let tc2 = hmac_sha256_raw(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            bytes_to_lower_hex(&tc2),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // Test Case 3: 20 bytes of 0xaa, 50 bytes of 0xdd
        let tc3 = hmac_sha256_raw(&[0xaa; 20], &[0xdd; 50]);
        assert_eq!(
            bytes_to_lower_hex(&tc3),
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"
        );

        // Test Case 4: key = 0x01..=0x19 (25 bytes), 50 bytes of 0xcd
        let key4: Vec<u8> = (1u8..=25u8).collect();
        let tc4 = hmac_sha256_raw(&key4, &[0xcd; 50]);
        assert_eq!(
            bytes_to_lower_hex(&tc4),
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"
        );

        // Test Case 6: key > 64 bytes (131 bytes of 0xaa)
        let tc6 = hmac_sha256_raw(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            bytes_to_lower_hex(&tc6),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );

        // Test Case 7: key > 64 bytes AND message > 64 bytes
        let tc7 = hmac_sha256_raw(
            &[0xaa; 131],
            b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm.",
        );
        assert_eq!(
            bytes_to_lower_hex(&tc7),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"
        );
    }

    #[test]
    fn openscienceinfra_ios_663899b_exact_snake_case_enum_roundtrips() {
        // Exact wire literals required by OpenScienceInfra-iOS 663899b & TypeScript osi-live-v2.ts
        assert_eq!(
            serde_json::to_string(&IosPencilGenerationV2::ApplePencil1).unwrap(),
            "\"apple_pencil_1\""
        );
        assert_eq!(
            serde_json::to_string(&IosPencilGenerationV2::ApplePencil2).unwrap(),
            "\"apple_pencil_2\""
        );
        assert_eq!(
            serde_json::to_string(&IosPencilGenerationV2::ApplePencilUsbC).unwrap(),
            "\"apple_pencil_usb_c\""
        );
        assert_eq!(
            serde_json::to_string(&IosPencilGenerationV2::ApplePencilPro).unwrap(),
            "\"apple_pencil_pro\""
        );
        assert_eq!(
            serde_json::from_str::<IosPencilGenerationV2>("\"apple_pencil_1\"").unwrap(),
            IosPencilGenerationV2::ApplePencil1
        );
        assert_eq!(
            serde_json::from_str::<IosPencilGenerationV2>("\"apple_pencil_2\"").unwrap(),
            IosPencilGenerationV2::ApplePencil2
        );
        // Reject non-underscored legacy serde serialization
        assert!(serde_json::from_str::<IosPencilGenerationV2>("\"apple_pencil1\"").is_err());

        assert_eq!(
            serde_json::to_string(&Plate96SpanAxis::WellSpan12Cols).unwrap(),
            "\"well_span_12_cols\""
        );
        assert_eq!(
            serde_json::to_string(&Plate96SpanAxis::WellSpan8Rows).unwrap(),
            "\"well_span_8_rows\""
        );
        assert_eq!(
            serde_json::from_str::<Plate96SpanAxis>("\"well_span_12_cols\"").unwrap(),
            Plate96SpanAxis::WellSpan12Cols
        );
        assert_eq!(
            serde_json::from_str::<Plate96SpanAxis>("\"well_span_8_rows\"").unwrap(),
            Plate96SpanAxis::WellSpan8Rows
        );
        assert!(serde_json::from_str::<Plate96SpanAxis>("\"well_span12_cols\"").is_err());

        let petri = CaptureCalibrationReference::PetriDish90mm {
            measured_diameter_px: 1800.0,
            diameter_mm: Some(90.0),
        };
        let petri_json = serde_json::to_value(&petri).unwrap();
        assert_eq!(petri_json["kind"], "petri_dish_90mm");
        assert_eq!(
            serde_json::from_value::<CaptureCalibrationReference>(petri_json).unwrap(),
            petri
        );

        let plate = CaptureCalibrationReference::Plate96Well {
            measured_span_px: 1980.0,
            span_axis: Some(Plate96SpanAxis::WellSpan12Cols),
        };
        let plate_json = serde_json::to_value(&plate).unwrap();
        assert_eq!(plate_json["kind"], "plate_96_well");
        assert_eq!(plate_json["spanAxis"], "well_span_12_cols");
        assert_eq!(
            serde_json::from_value::<CaptureCalibrationReference>(plate_json).unwrap(),
            plate
        );
    }

    #[test]
    fn cross_language_canonical_json_and_hmac_vector_matches_typescript() {
        // Frozen deterministic envelope shared with packages/pixelogy-core/test/osi-live-v2-cross-repo-e2e.test.ts
        let payload = json!({
            "kind": "ios.qr_pairing_ack.v2",
            "sessionId": "ios_cross_lang_session_001",
            "deviceName": "Lab iPad Pro",
            "iosAppVersion": "2.1.0",
            "pencilGeneration": IosPencilGenerationV2::ApplePencil2,
            "pairingCodeSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "acceptedAtIso": "2027-01-01T18:00:00.000Z",
            "calibrationReference": CaptureCalibrationReference::Plate96Well {
                measured_span_px: 1980.0,
                span_axis: Some(Plate96SpanAxis::WellSpan12Cols),
            }
        });

        let signed = sign_osi_envelope(
            SignEnvelopeParams {
                source_app: "openscienceinfra-ios".to_string(),
                target_app: "pixelogy".to_string(),
                payload,
                envelope_id: Some("osi_cross_vec_001".to_string()),
                sent_at_iso: Some("2027-01-01T18:00:00.000Z".to_string()),
                nonce: Some("crossLangTestNonce_0123456789ab".to_string()),
                seq: Some(1),
            },
            TEST_SECRET,
        )
        .expect("sign");

        // Verify RFC 8785 canonical whole float normalization (1980.0 -> 1980) and key order
        let unsigned = build_unsigned_envelope_value(
            &signed.envelope_id,
            &signed.source_app,
            &signed.target_app,
            &signed.message_type,
            &signed.sent_at_iso,
            &signed.nonce,
            signed.seq,
            &signed.payload,
        );
        let canon = canonical_json_rfc8785(&unsigned).unwrap();
        assert!(canon.contains("\"measuredSpanPx\":1980"));
        assert!(canon.contains("\"pencilGeneration\":\"apple_pencil_2\""));
        assert!(canon.contains("\"kind\":\"plate_96_well\""));
        assert!(canon.contains("\"spanAxis\":\"well_span_12_cols\""));
        assert_eq!(signed.hmac_sha256.len(), 64);

        // Verify exact frozen HMAC-SHA256 digest (also asserted identically in TS E2E suite!)
        let expected_input = format!("osi-live-v2\n{canon}");
        let expected_hex =
            bytes_to_lower_hex(&hmac_sha256_raw(TEST_SECRET, expected_input.as_bytes()));
        assert_eq!(signed.hmac_sha256, expected_hex);
        assert_eq!(
            signed.hmac_sha256,
            "a7cf97a3ecacf0432a8970103ad0dbe49d4d60a1c67a2687a79c8319e9310fe0"
        );
    }

    #[test]
    fn loopback_validator_and_peer_allowlist_enforce_hard_boundaries() {
        assert!(is_loopback_osi_url("http://127.0.0.1:47851/osi-live-v2"));
        assert!(is_loopback_osi_url("ws://[::1]:47881/osi-live-v2"));
        assert!(is_loopback_osi_url(
            "https://localhost:47861/api/biosuite/osi-live-v2"
        ));

        for bad in [
            "https://api.example.com/osi-live-v2",
            "ws://192.168.1.25:47831",
            "http://10.0.0.5:47851",
            "http://0.0.0.0:47851",
            "http://127.0.0.2:47851",
            "http://127.1:47851",
            "http://0177.0.0.1:47851",
            "http://2130706433:47851",
            "http://[::ffff:127.0.0.1]:47851",
            "http://localhost.attacker.com:47851",
            "http://localhost.:47851",
            "http://user:pass@127.0.0.1:47851",
            "ws://127.0.0.1:0/osi",
            "ws://127.0.0.1:70000/osi",
            "ftp://127.0.0.1:21",
        ] {
            assert!(!is_loopback_osi_url(bad), "expected rejection for {bad}");
        }

        // Strict non-loopback listener bind refusal
        assert_eq!(
            bind_strict_loopback_listener(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
                .unwrap_err()
                .code,
            "OSI_NON_LOOPBACK_HOST"
        );

        // Strict 6-app peer allowlist & port map
        assert_eq!(osi_peer_port("pstash"), Some(47821));
        assert_eq!(osi_peer_port("flowcyto"), Some(47831));
        assert_eq!(osi_peer_port("sigcurve"), Some(47841));
        assert_eq!(osi_peer_port("pixelogy"), Some(47851));
        assert_eq!(osi_peer_port("figsmith"), Some(47861));
        assert_eq!(osi_peer_port("openscienceinfra-ios"), Some(47881));

        for excluded in [
            "omnispatial",
            "OmniSpatial",
            "scperturb-cmap",
            "scPerturb-CMap",
            "unknown-peer",
        ] {
            assert!(!is_allowed_osi_peer(excluded));
            assert_eq!(osi_peer_port(excluded), None);
        }
    }

    #[test]
    fn verify_rejects_tamper_replay_skew_airgap_and_excluded_peers() {
        let now_ms = parse_rfc3339_to_epoch_ms("2027-01-01T18:00:00.000Z").unwrap();
        let signed = sign_osi_envelope(
            SignEnvelopeParams {
                source_app: "flowcyto".to_string(),
                target_app: "pixelogy".to_string(),
                payload: json!({ "kind": "flowcyto.gate_selection.v2", "gateId": "g1" }),
                envelope_id: Some("osi_sec_001".to_string()),
                sent_at_iso: Some("2027-01-01T18:00:00.000Z".to_string()),
                nonce: Some("secTestNonce_0123456789abcdef".to_string()),
                seq: Some(1),
            },
            TEST_SECRET,
        )
        .unwrap();
        let signed_val = serde_json::to_value(&signed).unwrap();
        let mut guard = OsiReplayGuard::default();

        let opts = VerifyEnvelopeOptions {
            now_ms: now_ms + 1_000,
            ..Default::default()
        };

        // 1. Tampered payload rejected BEFORE recording replay nonce
        let mut tampered = signed_val.clone();
        tampered["payload"]["gateId"] = json!("g_tampered");
        let err =
            verify_osi_envelope_value(&tampered, TEST_SECRET, &opts, Some(&mut guard)).unwrap_err();
        assert_eq!(err.code, "OSI_INVALID_SIGNATURE");
        assert_eq!(guard.len(), 0);

        // 2. Hard Air-Gapped mode refusal
        let airgap_opts = VerifyEnvelopeOptions {
            now_ms: now_ms + 1_000,
            air_gapped: true,
            ..Default::default()
        };
        assert_eq!(
            verify_osi_envelope_value(&signed_val, TEST_SECRET, &airgap_opts, Some(&mut guard))
                .unwrap_err()
                .code,
            "OSI_AIRGAPPED_REFUSED"
        );
        assert_eq!(guard.len(), 0);

        // 3. Valid envelope succeeds & records nonce
        let ok = verify_osi_envelope_value(&signed_val, TEST_SECRET, &opts, Some(&mut guard))
            .expect("valid");
        assert_eq!(ok.source_app, "flowcyto");
        assert_eq!(guard.len(), 1);

        // 4. Replay rejected
        assert_eq!(
            verify_osi_envelope_value(&signed_val, TEST_SECRET, &opts, Some(&mut guard))
                .unwrap_err()
                .code,
            "OSI_REPLAY_DETECTED"
        );

        // 5. Expired & future-skewed timestamps rejected
        let expired_opts = VerifyEnvelopeOptions {
            now_ms: now_ms + DEFAULT_OSI_MAX_AGE_MS + 10_000,
            ..Default::default()
        };
        assert_eq!(
            verify_osi_envelope_value(&signed_val, TEST_SECRET, &expired_opts, None)
                .unwrap_err()
                .code,
            "OSI_EXPIRED_ENVELOPE"
        );
        let future_opts = VerifyEnvelopeOptions {
            now_ms: now_ms - DEFAULT_OSI_MAX_FUTURE_SKEW_MS - 10_000,
            ..Default::default()
        };
        assert_eq!(
            verify_osi_envelope_value(&signed_val, TEST_SECRET, &future_opts, None)
                .unwrap_err()
                .code,
            "OSI_FUTURE_TIMESTAMP"
        );

        // 6. Excluded peers rejected
        for excluded in ["omnispatial", "scperturb-cmap"] {
            let mut bad_peer = signed_val.clone();
            bad_peer["sourceApp"] = json!(excluded);
            assert_eq!(
                verify_osi_envelope_value(&bad_peer, TEST_SECRET, &opts, None)
                    .unwrap_err()
                    .code,
                "OSI_APP_MISMATCH"
            );
        }
    }

    #[test]
    fn live_loopback_http_client_server_roundtrip_and_airgap_refusal() {
        let state = OsiLiveV2BridgeState::new(TEST_SECRET.to_vec()).unwrap();
        let listener = bind_strict_loopback_listener(IpAddr::V4(Ipv4Addr::LOCALHOST), 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_state = state.clone();

        // Spawn single-test mini server handling 3 requests: valid, replay, air-gapped refusal
        let server_thread = thread::spawn(move || {
            for (idx, stream_res) in listener.incoming().take(3).enumerate() {
                let mut stream = stream_res.unwrap();
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap();
                let raw = String::from_utf8_lossy(&buf[..n]);
                let (_, body) = raw.split_once("\r\n\r\n").unwrap();
                let air_gapped = idx == 2;
                let (status, resp_body) = handle_osi_live_v2_http_request(
                    "POST",
                    OSI_LIVE_V2_HTTP_PATH,
                    &[],
                    body.as_bytes(),
                    &srv_state,
                    air_gapped,
                    now_epoch_ms(),
                );
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let url = format!("http://127.0.0.1:{port}{OSI_LIVE_V2_HTTP_PATH}");
        let env = sign_osi_envelope(
            SignEnvelopeParams {
                source_app: "pstash".to_string(),
                target_app: "pixelogy".to_string(),
                payload: json!({ "kind": "pstash.expected_digest.v2", "assayId": "gel_01" }),
                envelope_id: None,
                sent_at_iso: None,
                nonce: None,
                seq: Some(1),
            },
            TEST_SECRET,
        )
        .unwrap();

        // Client refuses air-gapped send BEFORE opening a socket
        assert_eq!(
            send_osi_live_v2_http(&url, &env, true, None)
                .unwrap_err()
                .code,
            "OSI_AIRGAPPED_REFUSED"
        );
        // Client refuses non-loopback URL BEFORE opening a socket
        assert_eq!(
            send_osi_live_v2_http("http://192.168.1.5:47851/osi-live-v2", &env, false, None)
                .unwrap_err()
                .code,
            "OSI_NON_LOOPBACK_HOST"
        );

        // Request 1: valid signed envelope -> 200 OK + inbox recorded
        let (code1, ack1) = send_osi_live_v2_http(&url, &env, false, None).unwrap();
        assert_eq!(code1, 200);
        assert!(ack1.ok);
        assert_eq!(ack1.source_app.as_deref(), Some("pstash"));
        assert_eq!(state.inbox_len(), 1);

        // Request 2: exact same envelope replayed -> 409 OSI_REPLAY_DETECTED
        let (code2, ack2) = send_osi_live_v2_http(&url, &env, false, None).unwrap();
        assert_eq!(code2, 409);
        assert!(!ack2.ok);
        assert_eq!(ack2.code.as_deref(), Some("OSI_REPLAY_DETECTED"));

        // Request 3: server in Hard Air-Gapped mode -> 403 OSI_AIRGAPPED_REFUSED
        let env2 = sign_osi_envelope(
            SignEnvelopeParams {
                source_app: "sigcurve".to_string(),
                target_app: "pixelogy".to_string(),
                payload: json!({ "kind": "sigcurve.superplot_sync.v2", "studyId": "s1" }),
                envelope_id: None,
                sent_at_iso: None,
                nonce: None,
                seq: Some(2),
            },
            TEST_SECRET,
        )
        .unwrap();
        let (code3, ack3) = send_osi_live_v2_http(&url, &env2, false, None).unwrap();
        assert_eq!(code3, 403);
        assert!(!ack3.ok);
        assert_eq!(ack3.code.as_deref(), Some("OSI_AIRGAPPED_REFUSED"));

        server_thread.join().unwrap();
    }
}
