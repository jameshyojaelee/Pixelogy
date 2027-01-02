use crate::error::ServeError;
use percent_encoding::percent_decode_str;
use std::fs::{self, File, OpenOptions};
use std::path::{Component, Path, PathBuf};

/// Constant-time byte-slice equality (no early exit on mismatch).
///
/// Compares lengths and every byte across the longer slice so timing does not leak prefix
/// matches of bearer tokens.
pub fn constant_time_eq(expected: &[u8], provided: &[u8]) -> bool {
    let max_len = expected.len().max(provided.len());
    let mut diff: u8 = if expected.len() == provided.len() {
        0
    } else {
        1
    };
    for i in 0..max_len {
        let a = expected.get(i).copied().unwrap_or(0);
        let b = provided.get(i).copied().unwrap_or(0);
        diff = std::hint::black_box(diff | (a ^ b));
    }
    std::hint::black_box(diff) == 0
}

/// Verify an HTTP `Authorization: Bearer <token>` header against `expected_token` in constant time.
pub fn verify_bearer_token(auth_header: Option<&str>, expected_token: &str) -> bool {
    let Some(raw) = auth_header else {
        return false;
    };
    let Some((scheme, rest)) = raw.trim().split_once(char::is_whitespace) else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    let provided = rest.trim();
    if provided.is_empty() {
        return false;
    }
    constant_time_eq(expected_token.as_bytes(), provided.as_bytes())
}

/// Detect any raw or percent-encoded path traversal, backslash, NUL, or control byte in a URL path.
///
/// Used as an early gate before routing so traversal attempts always receive `403 Forbidden`.
pub fn url_path_has_traversal(raw_path: &str) -> bool {
    if contains_unsafe_path_chars(raw_path) {
        return true;
    }
    for seg in raw_path.split('/') {
        if seg == ".." {
            return true;
        }
        let decoded = percent_decode_str(seg).decode_utf8_lossy();
        if contains_unsafe_path_chars(&decoded) || decoded == ".." || decoded.contains('/') {
            return true;
        }
        // Also catch double-encoded traversal such as `%252e%252e`.
        let decoded_twice = percent_decode_str(&decoded).decode_utf8_lossy();
        if contains_unsafe_path_chars(&decoded_twice)
            || decoded_twice == ".."
            || decoded_twice.contains('/')
        {
            return true;
        }
    }
    false
}

fn contains_unsafe_path_chars(s: &str) -> bool {
    s.bytes()
        .any(|b| b == 0 || b == b'\\' || (b < 0x20 && b != b'\t') || b == 0x7f)
}

/// Validate a URL `asset_id` segment so it can never contain path separators or traversal tokens.
pub fn validate_asset_id(asset_id: &str) -> Result<(), ServeError> {
    if asset_id.is_empty() || asset_id.len() > 128 {
        return Err(ServeError::Forbidden(
            "Invalid asset identifier length".to_string(),
        ));
    }
    if asset_id == "." || asset_id == ".." || url_path_has_traversal(asset_id) {
        return Err(ServeError::Forbidden(
            "Path traversal in asset identifier is forbidden".to_string(),
        ));
    }
    if !asset_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ServeError::Forbidden(
            "Asset identifier contains disallowed characters".to_string(),
        ));
    }
    Ok(())
}

/// Resolve a relative sub-path strictly inside BOTH `canonical_container` and `canonical_root`,
/// rejecting `..`, percent-encoded traversals, absolute paths, symlinks (at any ancestor or leaf),
/// FIFOs/sockets/devices, and any canonical escape outside the confined roots.
pub fn resolve_confined_subpath(
    canonical_root: &Path,
    canonical_container: &Path,
    raw_rel_key: &str,
) -> Result<PathBuf, ServeError> {
    if raw_rel_key.is_empty() {
        return Err(ServeError::Forbidden("Empty relative path".to_string()));
    }
    if url_path_has_traversal(raw_rel_key) {
        return Err(ServeError::Forbidden(format!(
            "Path traversal forbidden: '{raw_rel_key}'"
        )));
    }
    if raw_rel_key.starts_with('/') {
        return Err(ServeError::Forbidden(
            "Absolute key path is forbidden".to_string(),
        ));
    }

    let mut current = canonical_container.to_path_buf();
    let mut seg_count = 0usize;

    for raw_seg in raw_rel_key.split('/') {
        if raw_seg.is_empty() {
            continue;
        }
        let decoded = percent_decode_str(raw_seg).decode_utf8().map_err(|_| {
            ServeError::Forbidden("Invalid UTF-8 in percent-encoded path segment".to_string())
        })?;
        if decoded.is_empty()
            || decoded == "."
            || decoded == ".."
            || decoded.contains('/')
            || decoded.contains('\\')
            || contains_unsafe_path_chars(&decoded)
        {
            return Err(ServeError::Forbidden(format!(
                "Disallowed path segment '{raw_seg}'"
            )));
        }

        // Verify Path component is strictly Component::Normal.
        let seg_path = Path::new(decoded.as_ref());
        let mut comps = seg_path.components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(_)), None) => {}
            _ => {
                return Err(ServeError::Forbidden(format!(
                    "Non-normal path segment '{raw_seg}'"
                )));
            }
        }

        current.push(seg_path);
        seg_count += 1;

        let lmeta = fs::symlink_metadata(&current).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ServeError::NotFound(format!("Object '{raw_rel_key}' not found"))
            } else {
                ServeError::Io(e)
            }
        })?;
        if lmeta.file_type().is_symlink() {
            return Err(ServeError::Forbidden(format!(
                "Symlink escape or symlinked segment forbidden: '{raw_rel_key}'"
            )));
        }
    }

    if seg_count == 0 {
        return Err(ServeError::Forbidden(
            "Relative key contains no path segments".to_string(),
        ));
    }

    let canon = fs::canonicalize(&current).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            ServeError::NotFound(format!("Object '{raw_rel_key}' not found"))
        } else {
            ServeError::Io(e)
        }
    })?;

    if !canon.starts_with(canonical_container) || !canon.starts_with(canonical_root) {
        return Err(ServeError::Forbidden(format!(
            "Resolved path escapes configured root: '{raw_rel_key}'"
        )));
    }
    Ok(canon)
}

/// Re-verify that a previously cataloged path is still a symlink-free file or directory strictly
/// confined within `canonical_root` (mitigates TOCTOU symlink swaps after startup).
pub fn verify_confined_existing_path(
    canonical_root: &Path,
    relative_posix_path: &str,
) -> Result<PathBuf, ServeError> {
    resolve_confined_subpath(canonical_root, canonical_root, relative_posix_path)
}

/// Open a regular file read-only without following symlinks (`O_NOFOLLOW | O_NONBLOCK` on Unix),
/// verifying that the opened descriptor is a regular file matching `symlink_metadata`.
pub fn open_regular_file_nofollow(path: &Path) -> Result<(File, u64), ServeError> {
    let lmeta = fs::symlink_metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            ServeError::NotFound(format!("File not found: {}", path.display()))
        } else {
            ServeError::Io(e)
        }
    })?;
    if lmeta.file_type().is_symlink() {
        return Err(ServeError::Forbidden(format!(
            "Refusing to follow symlink: {}",
            path.display()
        )));
    }
    if !lmeta.is_file() {
        return Err(ServeError::Forbidden(format!(
            "Refusing non-regular file: {}",
            path.display()
        )));
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "arm", target_arch = "aarch64"))
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const NOFOLLOW_NONBLOCK: i32 = 0x10000 | 0x0800;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        const NOFOLLOW_NONBLOCK: i32 = 0;
        opts.custom_flags(NOFOLLOW_NONBLOCK);
    }

    let file = opts.open(path).map_err(|e| {
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const OS_ELOOP: i32 = 62;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        )))]
        const OS_ELOOP: i32 = 40;
        if e.raw_os_error() == Some(OS_ELOOP) || e.kind() == std::io::ErrorKind::NotFound
        {
            if e.kind() == std::io::ErrorKind::NotFound {
                ServeError::NotFound(format!("File not found: {}", path.display()))
            } else {
                ServeError::Forbidden(format!("Symlink refused on open: {}", path.display()))
            }
        } else {
            ServeError::Io(e)
        }
    })?;

    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(ServeError::Forbidden(format!(
            "Refusing non-regular file descriptor: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if lmeta.dev() != fd_meta.dev() || lmeta.ino() != fd_meta.ino() {
            return Err(ServeError::Forbidden(
                "Concurrent file replacement detected while opening path".to_string(),
            ));
        }
    }

    Ok((file, fd_meta.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_checks_exact_match_and_mismatch() {
        assert!(constant_time_eq(b"secret-token-123", b"secret-token-123"));
        assert!(!constant_time_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!constant_time_eq(b"secret-token-123", b"secret-token-12"));
        assert!(!constant_time_eq(b"secret-token-123", b""));
    }

    #[test]
    fn bearer_token_verification_handles_case_and_rejection() {
        assert!(verify_bearer_token(Some("Bearer abc123"), "abc123"));
        assert!(verify_bearer_token(Some("bearer   abc123"), "abc123"));
        assert!(!verify_bearer_token(Some("Basic abc123"), "abc123"));
        assert!(!verify_bearer_token(Some("Bearer wrong"), "abc123"));
        assert!(!verify_bearer_token(None, "abc123"));
    }

    #[test]
    fn traversal_detector_catches_raw_and_encoded_attempts() {
        assert!(url_path_has_traversal("/zarr/nas-1/../../etc/passwd"));
        assert!(url_path_has_traversal("/zarr/nas-1/%2e%2e/secret"));
        assert!(url_path_has_traversal("/zarr/nas-1/%252e%252e/secret"));
        assert!(url_path_has_traversal("/zarr/nas-1/a\\b"));
        assert!(!url_path_has_traversal("/zarr/nas-1/0/0/0"));
        assert!(!url_path_has_traversal("/zarr/nas-1/.zattrs"));
        assert!(!url_path_has_traversal("/pyramid/nas-1/0/0/0"));
    }
}
