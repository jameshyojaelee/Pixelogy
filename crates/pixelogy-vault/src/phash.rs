use crate::embedding::resize_bilinear_f64;
use pixelogy_engine::manuscript_scanner::DihedralTransform;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Default multi-scale tile sizes (pixels) for vault perceptual tile fingerprinting.
pub const DEFAULT_PHASH_SCALES: [usize; 3] = [24, 32, 48];

/// Compact multi-scale perceptual tile fingerprint stored in `vault.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileFingerprint {
    /// Tile side length in pixels (`24`, `32`, or `48`).
    pub scale: u16,
    /// Top-left X coordinate in the indexed preview image.
    pub x: u16,
    /// Top-left Y coordinate in the indexed preview image.
    pub y: u16,
    /// 64-bit `8×8` Type-II DCT AC sign hash (exact under all 8 $D_4$ dihedral symmetries).
    pub phash64: u64,
    /// 24-bit `5×5` low-frequency Type-II DCT AC sign sub-hash (shift-tolerant across crop phase).
    pub lowfreq24: u32,
}

struct Dct32Basis {
    cos: [[f64; 32]; 8],
}

impl Dct32Basis {
    fn new() -> Self {
        let mut cos = [[0.0_f64; 32]; 8];
        for u in 0..8 {
            for x in 0..32 {
                cos[u][x] = (PI * ((x as f64) + 0.5) * (u as f64) / 32.0).cos();
            }
        }
        Self { cos }
    }

    /// Compute the top-left `8×8` 2D Type-II DCT coefficients of a `32×32` tile and encode
    /// `(phash64, lowfreq24)` from AC coefficient signs.
    fn hash_32x32(&self, tile32: &[f64]) -> (u64, u32) {
        // Separable 1D row DCT followed by 1D column DCT: O(32*32*8 + 32*8*8) = ~10k ops.
        let mut row_dct = [[0.0_f64; 8]; 32];
        for y in 0..32 {
            let row = &tile32[y * 32..(y + 1) * 32];
            for fx in 0..8 {
                let mut sum = 0.0;
                for x in 0..32 {
                    sum += row[x] * self.cos[fx][x];
                }
                row_dct[y][fx] = sum;
            }
        }

        let mut phash64 = 0u64;
        let mut lowfreq24 = 0u32;
        let mut lf_bit = 0u32;

        for fy in 0..8 {
            for fx in 0..8 {
                if fy == 0 && fx == 0 {
                    continue;
                }
                let mut sum = 0.0;
                for y in 0..32 {
                    sum += row_dct[y][fx] * self.cos[fy][y];
                }
                let bit = sum >= 0.0;
                let bit_idx = fy * 8 + fx;
                if bit {
                    phash64 |= 1u64 << bit_idx;
                }
                if fy < 5 && fx < 5 {
                    if bit {
                        lowfreq24 |= 1u32 << lf_bit;
                    }
                    lf_bit += 1;
                }
            }
        }
        (phash64, lowfreq24)
    }
}

/// Apply an exact $D_4$ dihedral transform to a 64-bit `8×8` DCT AC sign hash.
///
/// Matches the exact pixel coordinate convention of `pixelogy_engine::manuscript_scanner::apply_dihedral_transform`.
pub fn dihedral_phash64(phash: u64, t: DihedralTransform) -> u64 {
    if t == DihedralTransform::Identity {
        return phash;
    }
    let mut out = 0u64;
    for fy in 0..8usize {
        for fx in 0..8usize {
            if fy == 0 && fx == 0 {
                continue;
            }
            let (src_fy, src_fx, flip_sign) = match t {
                DihedralTransform::Identity => (fy, fx, false),
                DihedralTransform::FlipH => (fy, fx, (fx & 1) == 1),
                DihedralTransform::FlipV => (fy, fx, (fy & 1) == 1),
                DihedralTransform::Rot180 => (fy, fx, ((fx + fy) & 1) == 1),
                DihedralTransform::FlipVRot90 => (fx, fy, false),
                DihedralTransform::Rot90 => (fx, fy, (fx & 1) == 1),
                DihedralTransform::Rot270 => (fx, fy, (fy & 1) == 1),
                DihedralTransform::FlipHRot90 => (fx, fy, ((fx + fy) & 1) == 1),
            };
            let src_bit = ((phash >> (src_fy * 8 + src_fx)) & 1) != 0;
            let dst_bit = if flip_sign { !src_bit } else { src_bit };
            if dst_bit {
                out |= 1u64 << (fy * 8 + fx);
            }
        }
    }
    out
}

/// Apply an exact $D_4$ dihedral transform to a 24-bit `5×5` low-frequency DCT AC sign sub-hash.
pub fn dihedral_lowfreq24(lowfreq: u32, t: DihedralTransform) -> u32 {
    if t == DihedralTransform::Identity {
        return lowfreq;
    }
    let mut out = 0u32;
    let mut dst_idx = 0u32;
    for fy in 0..5usize {
        for fx in 0..5usize {
            if fy == 0 && fx == 0 {
                continue;
            }
            let (src_fy, src_fx, flip_sign) = match t {
                DihedralTransform::Identity => (fy, fx, false),
                DihedralTransform::FlipH => (fy, fx, (fx & 1) == 1),
                DihedralTransform::FlipV => (fy, fx, (fy & 1) == 1),
                DihedralTransform::Rot180 => (fy, fx, ((fx + fy) & 1) == 1),
                DihedralTransform::FlipVRot90 => (fx, fy, false),
                DihedralTransform::Rot90 => (fx, fy, (fx & 1) == 1),
                DihedralTransform::Rot270 => (fx, fy, (fy & 1) == 1),
                DihedralTransform::FlipHRot90 => (fx, fy, ((fx + fy) & 1) == 1),
            };
            let src_bit_idx = (src_fy * 5 + src_fx - 1) as u32;
            let src_bit = ((lowfreq >> src_bit_idx) & 1) != 0;
            let dst_bit = if flip_sign { !src_bit } else { src_bit };
            if dst_bit {
                out |= 1u32 << dst_idx;
            }
            dst_idx += 1;
        }
    }
    out
}

/// Return true if a tile contains non-trivial structure (filtering out flat backgrounds and
/// smooth linear illumination ramps to prevent false positives).
fn tile_has_sufficient_texture(tile: &[f64], side: usize) -> bool {
    let n = tile.len();
    if n < 16 {
        return false;
    }
    let nf = n as f64;
    let mean = tile.iter().sum::<f64>() / nf;
    let mut var = 0.0;
    for &v in tile {
        let d = v - mean;
        var += d * d;
    }
    let std = (var / nf).sqrt();
    if std < 1e-3 {
        return false;
    }

    // Fit planar ramp `a*(x - cx) + b*(y - cy) + mean` and verify residual texture energy.
    let cx = ((side as f64) - 1.0) * 0.5;
    let cy = cx;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxv = 0.0;
    let mut syv = 0.0;
    for y in 0..side {
        let dy = (y as f64) - cy;
        for x in 0..side {
            let dx = (x as f64) - cx;
            let dv = tile[y * side + x] - mean;
            sxx += dx * dx;
            syy += dy * dy;
            sxv += dx * dv;
            syv += dy * dv;
        }
    }
    let a = if sxx > 1e-12 { sxv / sxx } else { 0.0 };
    let b = if syy > 1e-12 { syv / syy } else { 0.0 };
    let mut resid_var = 0.0;
    for y in 0..side {
        let dy = (y as f64) - cy;
        for x in 0..side {
            let dx = (x as f64) - cx;
            let pred = mean + a * dx + b * dy;
            let r = tile[y * side + x] - pred;
            resid_var += r * r;
        }
    }
    let resid_std = (resid_var / nf).sqrt();
    (resid_std / std) >= 0.05
}

/// Extract multi-scale overlapping `TileFingerprint`s from a normalized grayscale plane.
///
/// `stride_divisor` controls overlap density (`3` for vault indexing, `4` for draft scanning).
pub fn extract_multiscale_tile_fingerprints(
    gray: &[f64],
    width: usize,
    height: usize,
    scales: &[usize],
    stride_divisor: usize,
) -> Vec<TileFingerprint> {
    if gray.len() < width.saturating_mul(height) || width < 16 || height < 16 {
        return Vec::new();
    }

    // Normalize intensity range to [0, 1] so texture threshold is independent of 8/16-bit scale.
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &gray[..width * height] {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    let span = max_v - min_v;
    if !span.is_finite() || span <= 1e-12 {
        return Vec::new();
    }
    let norm: Vec<f64> = gray[..width * height]
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - min_v) / span
            } else {
                0.0
            }
        })
        .collect();

    let basis = Dct32Basis::new();
    let div = stride_divisor.max(1);
    let mut fingerprints = Vec::new();

    for &scale in scales {
        if scale < 16 || scale > width || scale > height {
            continue;
        }
        let stride = (scale / div).max(4);
        let mut ys: Vec<usize> = (0..=(height - scale)).step_by(stride).collect();
        if ys.last().copied() != Some(height - scale) {
            ys.push(height - scale);
        }
        let mut xs: Vec<usize> = (0..=(width - scale)).step_by(stride).collect();
        if xs.last().copied() != Some(width - scale) {
            xs.push(width - scale);
        }

        let mut crop = vec![0.0_f64; scale * scale];
        for &y0 in &ys {
            for &x0 in &xs {
                for r in 0..scale {
                    let src_off = (y0 + r) * width + x0;
                    crop[r * scale..(r + 1) * scale]
                        .copy_from_slice(&norm[src_off..src_off + scale]);
                }
                if !tile_has_sufficient_texture(&crop, scale) {
                    continue;
                }
                let tile32 = if scale == 32 {
                    crop.as_slice()
                } else {
                    // Use bilinear resize into 32x32 for DCT computation
                    &resize_bilinear_f64(&crop, scale, scale, 32, 32)
                };
                let (phash64, lowfreq24) = basis.hash_32x32(tile32);
                fingerprints.push(TileFingerprint {
                    scale: scale as u16,
                    x: x0.min(u16::MAX as usize) as u16,
                    y: y0.min(u16::MAX as usize) as u16,
                    phash64,
                    lowfreq24,
                });
            }
        }
    }

    fingerprints
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelogy_engine::manuscript_scanner::apply_dihedral_transform;

    #[test]
    fn dihedral_phash_matches_exact_pixel_transforms_across_all_8_symmetries() {
        let side = 32usize;
        let mut tile = vec![0.0_f64; side * side];
        for y in 0..side {
            for x in 0..side {
                // Asymmetric rich microscopy-like texture with non-zero AC components
                let xf = x as f64;
                let yf = y as f64;
                tile[y * side + x] = (xf * 0.23 + yf * 0.11).sin()
                    + 0.7 * (xf * 0.41 - yf * 0.37).cos()
                    + 0.4 * ((xf - 9.0).powi(2) + (yf - 21.0).powi(2)).sqrt().sin();
            }
        }

        let basis = Dct32Basis::new();
        let (base_p64, base_lf24) = basis.hash_32x32(&tile);

        for &t in &DihedralTransform::ALL {
            let (transformed, tw, th) = apply_dihedral_transform(&tile, side, side, t).unwrap();
            assert_eq!((tw, th), (side, side));
            let (pixel_p64, pixel_lf24) = basis.hash_32x32(&transformed);
            let derived_p64 = dihedral_phash64(base_p64, t);
            let derived_lf24 = dihedral_lowfreq24(base_lf24, t);
            assert_eq!(
                (pixel_p64 ^ derived_p64).count_ones(),
                0,
                "64-bit pHash mismatch for {t:?}"
            );
            assert_eq!(
                (pixel_lf24 ^ derived_lf24).count_ones(),
                0,
                "24-bit low-freq pHash mismatch for {t:?}"
            );
        }
    }
}
