use crate::error::ServeError;
use pixelogy_codecs::{sniff_path, DetectedFormat};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Public JSON metadata for a discovered bio-imaging file or directory store in the catalog.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogEntry {
    pub asset_id: String,
    pub relative_path: String,
    pub format: DetectedFormat,
    pub tier: String,
    pub description: String,
    pub is_directory_store: bool,
    pub is_zarr: bool,
    pub size_bytes: u64,
    pub modified_unix_ms: Option<u64>,
}

/// Summary statistics of the served read-only root directory returned by `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RootStats {
    pub asset_count: usize,
    pub zarr_store_count: usize,
    pub total_indexed_bytes: u64,
    pub formats: BTreeMap<String, usize>,
}

/// Internal catalog record pairing public metadata with its canonical path inside `--root`.
#[derive(Debug, Clone)]
pub struct CatalogAsset {
    pub entry: CatalogEntry,
    pub canonical_path: PathBuf,
}

/// Immutable read-only catalog of discovered bio-imaging assets under `--root`.
#[derive(Debug, Clone)]
pub struct AssetCatalog {
    canonical_root: PathBuf,
    entries: Vec<CatalogEntry>,
    by_id: HashMap<String, CatalogAsset>,
    stats: RootStats,
}

impl AssetCatalog {
    /// Discover all supported bio-imaging files and directory stores (OME-Zarr v0.4/v0.5,
    /// SpatialData, Visium, MIRAX, TIFF/SVS/NDPI/CZI/ND2/LIF/etc.) under `canonical_root`
    /// without following symlinks.
    pub fn scan(canonical_root: &Path, max_depth: usize) -> Result<Self, ServeError> {
        let mut discovered: Vec<CatalogAsset> = Vec::new();
        walk_dir_nofollow(
            canonical_root,
            canonical_root,
            0,
            max_depth,
            &mut discovered,
        )?;

        discovered.sort_by(|a, b| a.entry.relative_path.cmp(&b.entry.relative_path));

        let mut entries = Vec::with_capacity(discovered.len());
        let mut by_id = HashMap::with_capacity(discovered.len());
        let mut formats: BTreeMap<String, usize> = BTreeMap::new();
        let mut zarr_store_count = 0usize;
        let mut total_indexed_bytes = 0u64;

        for asset in discovered {
            if asset.entry.is_zarr {
                zarr_store_count += 1;
            }
            total_indexed_bytes = total_indexed_bytes.saturating_add(asset.entry.size_bytes);
            let fmt_key = serde_json::to_value(asset.entry.format)
                .ok()
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_else(|| format!("{:?}", asset.entry.format));
            *formats.entry(fmt_key).or_insert(0) += 1;
            entries.push(asset.entry.clone());
            by_id.insert(asset.entry.asset_id.clone(), asset);
        }

        let stats = RootStats {
            asset_count: entries.len(),
            zarr_store_count,
            total_indexed_bytes,
            formats,
        };

        Ok(Self {
            canonical_root: canonical_root.to_path_buf(),
            entries,
            by_id,
            stats,
        })
    }

    pub fn canonical_root(&self) -> &Path {
        &self.canonical_root
    }

    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }

    pub fn get(&self, asset_id: &str) -> Option<&CatalogAsset> {
        self.by_id.get(asset_id)
    }

    pub fn stats(&self) -> &RootStats {
        &self.stats
    }
}

fn is_zarr_format(fmt: DetectedFormat) -> bool {
    matches!(
        fmt,
        DetectedFormat::OmeZarrV04 | DetectedFormat::OmeZarrV05 | DetectedFormat::SpatialDataZarr
    )
}

fn is_directory_store_format(fmt: DetectedFormat) -> bool {
    matches!(
        fmt,
        DetectedFormat::OmeZarrV04
            | DetectedFormat::OmeZarrV05
            | DetectedFormat::SpatialDataZarr
            | DetectedFormat::VisiumCytAssist
            | DetectedFormat::MiraxMrxs
    )
}

fn posix_relative_path(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        parts.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn asset_id_for_relative_path(rel_posix: &str) -> String {
    let digest = Sha256::digest(rel_posix.as_bytes());
    let mut hex = String::with_capacity(24);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in &digest[..12] {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    format!("nas-{hex}")
}

fn modified_ms(meta: &fs::Metadata) -> Option<u64> {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
}

fn sum_dir_bytes_bounded(dir: &Path, depth: usize) -> u64 {
    if depth > 12 {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten().take(4096) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_file() {
            if let Ok(m) = entry.metadata() {
                total = total.saturating_add(m.len());
            }
        } else if ft.is_dir() {
            total = total.saturating_add(sum_dir_bytes_bounded(&entry.path(), depth + 1));
        }
    }
    total
}

fn walk_dir_nofollow(
    canonical_root: &Path,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<CatalogAsset>,
) -> Result<(), ServeError> {
    if depth > max_depth {
        return Ok(());
    }
    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Ok(()),
        Err(e) => return Err(ServeError::Io(e)),
    };

    let mut children: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    children.sort();

    for path in children {
        let Ok(lmeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        // Never follow or catalog symlinks (prevents symlink escape outside --root).
        if lmeta.file_type().is_symlink() {
            continue;
        }

        if lmeta.is_dir() {
            // Check if this directory itself is an OME-Zarr / SpatialData / Visium / MRXS store.
            if let Ok(sniff) = sniff_path(&path) {
                if is_directory_store_format(sniff.format) {
                    if let Ok(canon) = fs::canonicalize(&path) {
                        if canon.starts_with(canonical_root) {
                            if let Some(rel) = posix_relative_path(canonical_root, &canon) {
                                let asset_id = asset_id_for_relative_path(&rel);
                                let size_bytes = sum_dir_bytes_bounded(&canon, 0);
                                out.push(CatalogAsset {
                                    entry: CatalogEntry {
                                        asset_id,
                                        relative_path: rel,
                                        format: sniff.format,
                                        tier: sniff.tier,
                                        description: sniff.description,
                                        is_directory_store: true,
                                        is_zarr: is_zarr_format(sniff.format),
                                        size_bytes,
                                        modified_unix_ms: modified_ms(&lmeta),
                                    },
                                    canonical_path: canon,
                                });
                            }
                        }
                    }
                    // Do not recurse into internal Zarr/MRXS chunk directories.
                    continue;
                }
            }
            walk_dir_nofollow(canonical_root, &path, depth + 1, max_depth, out)?;
        } else if lmeta.is_file() {
            let Ok(sniff) = sniff_path(&path) else {
                continue;
            };
            if sniff.format == DetectedFormat::Unknown {
                continue;
            }
            let Ok(canon) = fs::canonicalize(&path) else {
                continue;
            };
            if !canon.starts_with(canonical_root) {
                continue;
            }
            let Some(rel) = posix_relative_path(canonical_root, &canon) else {
                continue;
            };
            let asset_id = asset_id_for_relative_path(&rel);
            out.push(CatalogAsset {
                entry: CatalogEntry {
                    asset_id,
                    relative_path: rel,
                    format: sniff.format,
                    tier: sniff.tier,
                    description: sniff.description,
                    is_directory_store: false,
                    is_zarr: false,
                    size_bytes: lmeta.len(),
                    modified_unix_ms: modified_ms(&lmeta),
                },
                canonical_path: canon,
            });
        }
    }

    Ok(())
}
