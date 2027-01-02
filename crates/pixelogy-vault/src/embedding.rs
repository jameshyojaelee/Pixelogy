use pixelogy_codecs::types::{DecodedImage, ImagePlane, PixelBuffer};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Fixed dimension of the compact visual morphology embedding stored in `pixelogy-vault`.
pub const EMBEDDING_DIM: usize = 64;

/// Patch-level 64-dim visual morphology embedding with pixel bounding box in source coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultPatchEmbedding {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub embedding: Vec<f32>,
}

/// Convert a single `ImagePlane` into normalized grayscale `Vec<f64>` in `[0.0, 1.0]`
/// (averaging RGB/interleaved samples per pixel when `samples_per_pixel > 1`).
pub fn plane_to_grayscale_f64(plane: &ImagePlane) -> Vec<f64> {
    let w = plane.width as usize;
    let h = plane.height as usize;
    let npix = w.saturating_mul(h);
    if npix == 0 {
        return Vec::new();
    }
    let spp = usize::from(plane.samples_per_pixel.max(1));
    let mut out = vec![0.0_f64; npix];

    match &plane.pixels {
        PixelBuffer::U8(v) => {
            for i in 0..npix {
                let base = i * spp;
                let mut acc = 0.0;
                let mut cnt = 0usize;
                for s in 0..spp {
                    if let Some(&val) = v.get(base + s) {
                        acc += f64::from(val);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    out[i] = acc / (cnt as f64);
                }
            }
        }
        PixelBuffer::U16(v) => {
            for i in 0..npix {
                let base = i * spp;
                let mut acc = 0.0;
                let mut cnt = 0usize;
                for s in 0..spp {
                    if let Some(&val) = v.get(base + s) {
                        acc += f64::from(val);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    out[i] = acc / (cnt as f64);
                }
            }
        }
        PixelBuffer::I16(v) => {
            for i in 0..npix {
                let base = i * spp;
                let mut acc = 0.0;
                let mut cnt = 0usize;
                for s in 0..spp {
                    if let Some(&val) = v.get(base + s) {
                        acc += f64::from(val);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    out[i] = acc / (cnt as f64);
                }
            }
        }
        PixelBuffer::F32(v) => {
            for i in 0..npix {
                let base = i * spp;
                let mut acc = 0.0;
                let mut cnt = 0usize;
                for s in 0..spp {
                    if let Some(&val) = v.get(base + s) {
                        let f = f64::from(val);
                        if f.is_finite() {
                            acc += f;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    out[i] = acc / (cnt as f64);
                }
            }
        }
    }

    out
}

/// Extract a representative grayscale plane (averaged across channels at `z=0, t=0` when
/// multi-channel, or the first plane) from a `DecodedImage`.
pub fn decoded_image_to_grayscale(image: &DecodedImage) -> (Vec<f64>, usize, usize) {
    let Some(first) = image.planes.first() else {
        return (Vec::new(), 0, 0);
    };
    let w = first.width as usize;
    let h = first.height as usize;
    let npix = w.saturating_mul(h);
    if npix == 0 {
        return (Vec::new(), 0, 0);
    }

    let z0 = first.z;
    let t0 = first.t;
    let matching: Vec<&ImagePlane> = image
        .planes
        .iter()
        .filter(|p| p.z == z0 && p.t == t0 && p.width == first.width && p.height == first.height)
        .take(8)
        .collect();

    if matching.len() <= 1 {
        return (plane_to_grayscale_f64(first), w, h);
    }

    let mut accum = vec![0.0_f64; npix];
    for plane in &matching {
        let g = plane_to_grayscale_f64(plane);
        for (dst, src) in accum.iter_mut().zip(g.iter()) {
            *dst += *src;
        }
    }
    let inv = 1.0 / (matching.len() as f64);
    for v in &mut accum {
        *v *= inv;
    }
    (accum, w, h)
}

/// Bilinear resize of a grayscale `f64` plane to `(dst_w, dst_h)`.
pub fn resize_bilinear_f64(
    src: &[f64],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f64> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0.0_f64; dst_w * dst_h];
    let scale_x = (src_w as f64) / (dst_w as f64);
    let scale_y = (src_h as f64) / (dst_h as f64);
    let max_x = (src_w - 1) as f64;
    let max_y = (src_h - 1) as f64;

    for dy in 0..dst_h {
        let sy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - (y0 as f64);
        for dx in 0..dst_w {
            let sx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - (x0 as f64);

            let v00 = src[y0 * src_w + x0];
            let v10 = src[y0 * src_w + x1];
            let v01 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];

            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            dst[dy * dst_w + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

fn box_blur_3x3(src: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let s = src[ym * w + xm]
                + src[ym * w + x]
                + src[ym * w + xp]
                + src[y * w + xm]
                + src[y * w + x]
                + src[y * w + xp]
                + src[yp * w + xm]
                + src[yp * w + x]
                + src[yp * w + xp];
            out[y * w + x] = s / 9.0;
        }
    }
    out
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((q.clamp(0.0, 1.0)) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean, var.max(0.0).sqrt())
}

/// Normalize a 64-dim vector in-place to unit L2 norm. Returns `false` if norm is ~0.
pub fn l2_normalize_64(v: &mut [f32; EMBEDDING_DIM]) -> bool {
    let mut sum_sq = 0.0_f64;
    for &x in v.iter() {
        if !x.is_finite() {
            return false;
        }
        let f = f64::from(x);
        sum_sq += f * f;
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 {
        return false;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x = (f64::from(*x) * inv) as f32;
    }
    true
}

/// Exact cosine similarity between two unit-normalized 64-dim embeddings.
#[inline]
pub fn cosine_similarity_64(a: &[f32; EMBEDDING_DIM], b: &[f32; EMBEDDING_DIM]) -> f32 {
    let mut dot = 0.0_f32;
    for i in 0..EMBEDDING_DIM {
        dot += a[i] * b[i];
    }
    dot.clamp(-1.0, 1.0)
}

/// Compute a deterministic, L2-normalized 64-dimensional visual morphology embedding from a
/// grayscale microscopy plane `(width x height)`.
///
/// Feature layout (64 dims):
/// - `[0..12]`: Robust intensity distribution (mean, std, skewness, excess kurtosis,
///   p05, p10, p25, p50, p75, p90, p95, Shannon histogram entropy)
/// - `[12..28]`: Multi-scale Sobel gradient orientation & magnitude (8-bin orientation histogram
///   at native 64×64 scale + 4 orientation bins at coarse 32×32 scale + gradient mean/std/p90/ratio)
/// - `[28..40]`: Multi-scale Laplacian & Difference-of-Gaussians (DoG) morphology energy
///   (Laplacian mean/std/p90, DoG1/DoG2/DoG3 mean-abs & std, local-variance mean/std/p90)
/// - `[40..52]`: Low-frequency 2D DCT-II spectral morphology energy (12 AC components in `0..4×0..4`)
/// - `[52..64]`: 2×2 spatial quadrant mean/std (8 dims) + radial center-vs-border contrast &
///   bright/dark foreground area fractions (4 dims)
pub fn compute_morphology_embedding_from_plane(
    pixels: &[f64],
    width: usize,
    height: usize,
) -> [f32; EMBEDDING_DIM] {
    if pixels.is_empty() || width == 0 || height == 0 || pixels.len() < width * height {
        return [0.0; EMBEDDING_DIM];
    }

    // Standardize working spatial resolution to 64x64 for scale-consistent morphology comparison.
    const W: usize = 64;
    const H: usize = 64;
    let raw64 = resize_bilinear_f64(&pixels[..width * height], width, height, W, H);

    // Robust percentile normalization to [0, 1] so embedding is resilient to exposure gain.
    let mut sorted = raw64.clone();
    sorted.sort_by(f64::total_cmp);
    let p01 = quantile_sorted(&sorted, 0.01);
    let p99 = quantile_sorted(&sorted, 0.99);
    let span = (p99 - p01).max(1e-9);
    let img: Vec<f64> = raw64
        .iter()
        .map(|&v| ((v - p01) / span).clamp(0.0, 1.0))
        .collect();

    let mut norm_sorted = img.clone();
    norm_sorted.sort_by(f64::total_cmp);

    let mut feats = [0.0_f64; EMBEDDING_DIM];

    // --- [0..12] Global intensity distribution ---
    let (mean, std) = mean_std(&img);
    let inv_std = if std > 1e-6 { 1.0 / std } else { 0.0 };
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    let mut hist = [0u32; 16];
    for &v in &img {
        let z = (v - mean) * inv_std;
        m3 += z * z * z;
        m4 += z * z * z * z;
        let bin = ((v * 15.999).floor() as usize).min(15);
        hist[bin] += 1;
    }
    let n = img.len() as f64;
    let skew = (m3 / n).clamp(-4.0, 4.0) / 4.0;
    let kurt = ((m4 / n) - 3.0).clamp(-4.0, 8.0) / 8.0;
    let mut entropy = 0.0;
    for &c in &hist {
        if c > 0 {
            let p = f64::from(c) / n;
            entropy -= p * p.ln();
        }
    }
    let entropy_norm = entropy / (16.0_f64.ln());

    feats[0] = mean;
    feats[1] = std;
    feats[2] = skew;
    feats[3] = kurt;
    feats[4] = quantile_sorted(&norm_sorted, 0.05);
    feats[5] = quantile_sorted(&norm_sorted, 0.10);
    feats[6] = quantile_sorted(&norm_sorted, 0.25);
    feats[7] = quantile_sorted(&norm_sorted, 0.50);
    feats[8] = quantile_sorted(&norm_sorted, 0.75);
    feats[9] = quantile_sorted(&norm_sorted, 0.90);
    feats[10] = quantile_sorted(&norm_sorted, 0.95);
    feats[11] = entropy_norm;

    // --- [12..28] Multi-scale Sobel gradient orientation & magnitude ---
    let mut ori8 = [0.0_f64; 8];
    let mut grad_mags = Vec::with_capacity((W - 2) * (H - 2));
    for y in 1..(H - 1) {
        for x in 1..(W - 1) {
            let gx = -img[(y - 1) * W + (x - 1)]
                + img[(y - 1) * W + (x + 1)]
                - 2.0 * img[y * W + (x - 1)]
                + 2.0 * img[y * W + (x + 1)]
                - img[(y + 1) * W + (x - 1)]
                + img[(y + 1) * W + (x + 1)];
            let gy = -img[(y - 1) * W + (x - 1)]
                - 2.0 * img[(y - 1) * W + x]
                - img[(y - 1) * W + (x + 1)]
                + img[(y + 1) * W + (x - 1)]
                + 2.0 * img[(y + 1) * W + x]
                + img[(y + 1) * W + (x + 1)];
            let mag = (gx * gx + gy * gy).sqrt();
            grad_mags.push(mag);
            if mag > 1e-6 {
                // Unsigned orientation in [0, pi)
                let mut angle = gy.atan2(gx);
                if angle < 0.0 {
                    angle += PI;
                }
                let bin = ((angle / PI) * 8.0).floor() as usize % 8;
                ori8[bin] += mag;
            }
        }
    }
    let ori8_sum: f64 = ori8.iter().sum::<f64>().max(1e-9);
    for b in 0..8 {
        feats[12 + b] = ori8[b] / ori8_sum;
    }

    // Coarse 32x32 4-bin orientation histogram
    let img32 = resize_bilinear_f64(&img, W, H, 32, 32);
    let mut ori4 = [0.0_f64; 4];
    let mut coarse_mag_sum = 0.0_f64;
    for y in 1..31 {
        for x in 1..31 {
            let gx = img32[y * 32 + x + 1] - img32[y * 32 + x - 1];
            let gy = img32[(y + 1) * 32 + x] - img32[(y - 1) * 32 + x];
            let mag = (gx * gx + gy * gy).sqrt();
            coarse_mag_sum += mag;
            if mag > 1e-6 {
                let mut angle = gy.atan2(gx);
                if angle < 0.0 {
                    angle += PI;
                }
                let bin = ((angle / PI) * 4.0).floor() as usize % 4;
                ori4[bin] += mag;
            }
        }
    }
    let ori4_sum: f64 = ori4.iter().sum::<f64>().max(1e-9);
    for b in 0..4 {
        feats[20 + b] = ori4[b] / ori4_sum;
    }

    let (g_mean, g_std) = mean_std(&grad_mags);
    grad_mags.sort_by(f64::total_cmp);
    let g_p90 = quantile_sorted(&grad_mags, 0.90);
    let coarse_mean = coarse_mag_sum / (30.0 * 30.0);
    feats[24] = (g_mean / 2.0).min(2.0);
    feats[25] = (g_std / 2.0).min(2.0);
    feats[26] = (g_p90 / 4.0).min(2.0);
    feats[27] = (coarse_mean / (g_mean + 1e-6)).min(2.0);

    // --- [28..40] Laplacian & Multi-scale DoG + local variance ---
    let mut lap = Vec::with_capacity((W - 2) * (H - 2));
    for y in 1..(H - 1) {
        for x in 1..(W - 1) {
            let l = (4.0 * img[y * W + x]
                - img[(y - 1) * W + x]
                - img[(y + 1) * W + x]
                - img[y * W + (x - 1)]
                - img[y * W + (x + 1)])
            .abs();
            lap.push(l);
        }
    }
    let (l_mean, l_std) = mean_std(&lap);
    lap.sort_by(f64::total_cmp);
    let l_p90 = quantile_sorted(&lap, 0.90);
    feats[28] = l_mean.min(2.0);
    feats[29] = l_std.min(2.0);
    feats[30] = l_p90.min(2.0);

    let b1 = box_blur_3x3(&img, W, H);
    let b2 = box_blur_3x3(&b1, W, H);
    let b3 = box_blur_3x3(&b2, W, H);
    let dog1: Vec<f64> = img.iter().zip(&b1).map(|(a, b)| (a - b).abs()).collect();
    let dog2: Vec<f64> = b1.iter().zip(&b2).map(|(a, b)| (a - b).abs()).collect();
    let dog3: Vec<f64> = b2.iter().zip(&b3).map(|(a, b)| (a - b).abs()).collect();
    let (d1_m, d1_s) = mean_std(&dog1);
    let (d2_m, d2_s) = mean_std(&dog2);
    let (d3_m, d3_s) = mean_std(&dog3);
    feats[31] = d1_m * 4.0;
    feats[32] = d1_s * 4.0;
    feats[33] = d2_m * 4.0;
    feats[34] = d2_s * 4.0;
    feats[35] = d3_m * 4.0;
    feats[36] = d3_s * 4.0;

    // 4x4 grid local variance statistics
    let mut cell_vars = Vec::with_capacity(16);
    for gy in 0..4 {
        for gx in 0..4 {
            let mut vals = Vec::with_capacity(256);
            for y in (gy * 16)..((gy + 1) * 16) {
                for x in (gx * 16)..((gx + 1) * 16) {
                    vals.push(img[y * W + x]);
                }
            }
            let (_, s) = mean_std(&vals);
            cell_vars.push(s);
        }
    }
    let (cv_m, cv_s) = mean_std(&cell_vars);
    cell_vars.sort_by(f64::total_cmp);
    feats[37] = cv_m * 2.0;
    feats[38] = cv_s * 2.0;
    feats[39] = quantile_sorted(&cell_vars, 0.90) * 2.0;

    // --- [40..52] 2D DCT-II low-frequency spectral morphology (12 AC energies on 16x16 downsample) ---
    let img16 = resize_bilinear_f64(&img, W, H, 16, 16);
    let dct_pairs: [(usize, usize); 12] = [
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 2),
        (2, 0),
        (1, 2),
        (2, 1),
        (2, 2),
        (0, 3),
        (3, 0),
        (1, 3),
        (3, 1),
    ];
    let mut cos_tbl = [[0.0_f64; 16]; 4];
    for u in 0..4 {
        for x in 0..16 {
            cos_tbl[u][x] = (PI * ((x as f64) + 0.5) * (u as f64) / 16.0).cos();
        }
    }
    let mut dct_vals = [0.0_f64; 12];
    let mut dct_energy = 0.0_f64;
    for (idx, &(fy, fx)) in dct_pairs.iter().enumerate() {
        let mut sum = 0.0;
        for y in 0..16 {
            let cy = cos_tbl[fy][y];
            for x in 0..16 {
                sum += img16[y * 16 + x] * cos_tbl[fx][x] * cy;
            }
        }
        let coeff = sum / 16.0;
        dct_vals[idx] = coeff;
        dct_energy += coeff * coeff;
    }
    let dct_norm = dct_energy.sqrt().max(1e-6);
    for idx in 0..12 {
        feats[40 + idx] = dct_vals[idx] / dct_norm;
    }

    // --- [52..64] Spatial quadrants (2x2 mean & std) + radial & foreground area fractions ---
    for qy in 0..2 {
        for qx in 0..2 {
            let mut vals = Vec::with_capacity(1024);
            for y in (qy * 32)..((qy + 1) * 32) {
                for x in (qx * 32)..((qx + 1) * 32) {
                    vals.push(img[y * W + x]);
                }
            }
            let (qm, qs) = mean_std(&vals);
            let qidx = qy * 2 + qx;
            feats[52 + qidx * 2] = qm;
            feats[52 + qidx * 2 + 1] = qs;
        }
    }

    let mut center_sum = 0.0;
    let mut center_n = 0usize;
    let mut border_sum = 0.0;
    let mut border_n = 0usize;
    let mut bright_cnt = 0usize;
    let mut dark_cnt = 0usize;
    for y in 0..H {
        for x in 0..W {
            let v = img[y * W + x];
            if v > 0.75 {
                bright_cnt += 1;
            }
            if v < 0.25 {
                dark_cnt += 1;
            }
            let dx = (x as f64) - 31.5;
            let dy = (y as f64) - 31.5;
            if dx * dx + dy * dy <= 20.0 * 20.0 {
                center_sum += v;
                center_n += 1;
            } else {
                border_sum += v;
                border_n += 1;
            }
        }
    }
    let center_m = center_sum / (center_n.max(1) as f64);
    let border_m = border_sum / (border_n.max(1) as f64);
    feats[60] = center_m;
    feats[61] = border_m;
    feats[62] = (bright_cnt as f64) / n;
    feats[63] = (dark_cnt as f64) / n;

    let mut out = [0.0_f32; EMBEDDING_DIM];
    for i in 0..EMBEDDING_DIM {
        out[i] = if feats[i].is_finite() {
            feats[i] as f32
        } else {
            0.0
        };
    }
    let _ = l2_normalize_64(&mut out);
    out
}

/// Compute global 64-dim visual morphology embedding for a decoded bio-imaging file.
pub fn compute_morphology_embedding(image: &DecodedImage) -> [f32; EMBEDDING_DIM] {
    let (gray, w, h) = decoded_image_to_grayscale(image);
    compute_morphology_embedding_from_plane(&gray, w, h)
}

/// Extract global 64-dim embedding plus a 2×2 grid of spatial patch embeddings (when image >= 32×32).
pub fn extract_vault_embeddings_from_plane(
    gray: &[f64],
    width: usize,
    height: usize,
) -> ([f32; EMBEDDING_DIM], Vec<VaultPatchEmbedding>) {
    let global = compute_morphology_embedding_from_plane(gray, width, height);
    let mut patches = Vec::new();
    if width >= 32 && height >= 32 {
        let half_w = width / 2;
        let half_h = height / 2;
        let regions = [
            (0usize, 0usize, half_w, half_h),
            (half_w, 0, width - half_w, half_h),
            (0, half_h, half_w, height - half_h),
            (half_w, half_h, width - half_w, height - half_h),
        ];
        for (x0, y0, pw, ph) in regions {
            let mut crop = Vec::with_capacity(pw * ph);
            for y in y0..(y0 + ph) {
                crop.extend_from_slice(&gray[y * width + x0..y * width + x0 + pw]);
            }
            let emb = compute_morphology_embedding_from_plane(&crop, pw, ph);
            patches.push(VaultPatchEmbedding {
                x: x0 as u32,
                y: y0 as u32,
                width: pw as u32,
                height: ph as u32,
                embedding: emb.to_vec(),
            });
        }
    }
    (global, patches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morphology_embedding_separates_distinct_microscopy_patterns() {
        let w = 64usize;
        let h = 64usize;
        // Pattern A: horizontal striations / bands
        let mut bands_a = vec![0.0_f64; w * h];
        let mut bands_a_shifted = vec![0.0_f64; w * h];
        // Pattern B: vertical striations
        let mut bands_b = vec![0.0_f64; w * h];
        // Pattern C: sparse bright puncta
        let mut puncta = vec![0.05_f64; w * h];

        for y in 0..h {
            for x in 0..w {
                bands_a[y * w + x] = 0.5 + 0.45 * ((y as f64) * 0.6).sin();
                bands_a_shifted[y * w + x] = 0.5 + 0.45 * (((y + 2) as f64) * 0.6).sin();
                bands_b[y * w + x] = 0.5 + 0.45 * ((x as f64) * 0.6).sin();
                if (x % 16 == 8) && (y % 16 == 8) {
                    puncta[y * w + x] = 1.0;
                }
            }
        }

        let ea = compute_morphology_embedding_from_plane(&bands_a, w, h);
        let ea2 = compute_morphology_embedding_from_plane(&bands_a_shifted, w, h);
        let eb = compute_morphology_embedding_from_plane(&bands_b, w, h);
        let ec = compute_morphology_embedding_from_plane(&puncta, w, h);

        let sim_same = cosine_similarity_64(&ea, &ea2);
        let sim_ortho = cosine_similarity_64(&ea, &eb);
        let sim_puncta = cosine_similarity_64(&ea, &ec);

        assert!(
            sim_same > 0.92,
            "similar morphology should have high cosine similarity, got {sim_same}"
        );
        assert!(
            sim_same > sim_ortho + 0.1,
            "horizontal vs vertical bands should be separated ({sim_same} vs {sim_ortho})"
        );
        assert!(
            sim_same > sim_puncta + 0.15,
            "bands vs puncta should be separated ({sim_same} vs {sim_puncta})"
        );
    }
}
