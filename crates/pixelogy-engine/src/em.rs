//! TEM / SEM Electron Microscopy Quantitative Analysis Suite (Wave V2-4 Track 4B).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic compute engines
//! compiling identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit SHA-256 parity):
//!
//! 1. **EM Mitochondria Morphometry & ER–Mito Contact Sites (`analyze_em_mitochondria`)**
//!    - Per-mitochondrion length, width, aspect ratio (exact second-central-moment equivalent
//!      ellipse with Sheppard pixel-variance correction), area (`nm²`), Marching-Squares iso-0.5
//!      perimeter (`nm`), circularity ($4\pi A / P^2$), and form factor ($P^2 / (4\pi A)$).
//!    - Optional ER-mask exact 2D Euclidean Distance Transform shortest boundary distance (`nm`),
//!      contact arc percentage (`% ER-mito contact`), and contact length (`nm`) within threshold.
//!
//! 2. **Myelin Sheath g-Ratio Morphometry (`analyze_myelin_gratio`)**
//!    - Concentric inner-axon vs outer-myelin fiber pairing (supports both ring-only and filled
//!      myelin masks, plus automatic marker-controlled watershed splitting of touching sheaths).
//!    - Exact area-equivalent diameters $d_{\text{inner}}, d_{\text{outer}}$, $g = d_{\text{inner}}/d_{\text{outer}}$,
//!      myelin thickness (`nm`), axon diameter (`µm`), cohort stats, and g-ratio vs diameter OLS fit.
//!
//! 3. **Vesicle & Nanoparticle Size Distribution (`analyze_vesicles_nanoparticles`)**
//!    - Optional Gaussian smoothing, Otsu/manual thresholding, internal hole filling (for hollow
//!      synaptic vesicles), EDT + H-maxima + Meyer watershed splitting of touching particles.
//!    - Equivalent diameter (`nm`) distribution (`D10`, `D50`, `D90`, Span, mean, SD, CV%, ISO PDI),
//!      circularity, and exact nearest-neighbor center spacing (`nm`).
//!
//! 4. **Crystallographic 2D FFT Lattice $d$-Spacing (`analyze_fft_d_spacing`)**
//!    - 2D Hann-windowed pure-Rust `libm` FFT power spectrum (`deconv::fft_2d`), azimuthal radial
//!      profile vs spatial frequency ($1/\text{nm}$), local-median background SNR peak detection,
//!      and power-weighted sub-bin frequency centroid returning exact lattice $d$-spacing in
//!      nanometers (`nm`) and Ångströms (`Å`).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::deconv::fft_2d;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_log10, det_sqrt,
    mad_sigma_f64, mean_std_f64, median_f64, percentile_f64, NeumaierSum, PI, SQRT_2, TAU,
};
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    watershed_2d,
};
use crate::provenance::hash_bytes_sha256;

// ---------------------------------------------------------------------------
// Internal deterministic digest & geometry helpers
// ---------------------------------------------------------------------------

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn push_bool(&mut self, v: bool) {
        self.bytes.push(u8::from(v));
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        let canonical = if !v.is_finite() || v == 0.0 {
            0.0_f64
        } else {
            v
        };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    #[inline]
    fn push_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.push_u8(1);
                self.push_f64(x);
            }
            None => self.push_u8(0),
        }
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

fn hash_u32_le(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

fn validate_2d_dims(width: usize, height: usize, actual_len: usize) -> EngineResult<usize> {
    let expected = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 2D dimensions {width}x{height}"))
        })?;
    if actual_len != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({expected})"),
            actual: actual_len.to_string(),
        });
    }
    Ok(expected)
}

/// Split a `u32` label mask into 8-connected instances while preserving distinct positive IDs.
/// Two touching pixels with *different* positive IDs stay separate; two disconnected islands
/// sharing the same ID (such as a binary `0/1` mask) are cleanly separated into distinct instances.
fn split_labeled_components(
    mask: &[u32],
    width: usize,
    height: usize,
) -> (Vec<u32>, Vec<(u32, Vec<usize>)>) {
    let n = width * height;
    let mut instance_map = vec![0u32; n];
    let mut instances: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut queue = VecDeque::new();
    let mut next_id = 0u32;

    for idx in 0..n {
        let src_label = mask[idx];
        if src_label == 0 || instance_map[idx] != 0 {
            continue;
        }
        next_id += 1;
        instance_map[idx] = next_id;
        queue.push_back(idx);
        let mut pixels = Vec::new();

        while let Some(cur) = queue.pop_front() {
            pixels.push(cur);
            let cx = cur % width;
            let cy = cur / width;
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    if mask[nidx] == src_label && instance_map[nidx] == 0 {
                        instance_map[nidx] = next_id;
                        queue.push_back(nidx);
                    }
                }
            }
        }
        instances.push((next_id, pixels));
    }

    (instance_map, instances)
}

/// Exact Marching-Squares iso-0.5 contour perimeter over a single object's pixel coordinates.
/// Eliminates the `4/pi` Manhattan staircase bias of naive boundary counting.
fn marching_squares_perimeter(
    pixels: &[usize],
    width: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> f64 {
    if pixels.is_empty() {
        return 0.0;
    }
    let bw = x1 - x0 + 1;
    let bh = y1 - y0 + 1;
    // Pad by 1 pixel on all 4 sides so all object boundary transitions are interior to the grid.
    let pw = bw + 2;
    let ph = bh + 2;
    let mut grid = vec![false; pw * ph];
    for &idx in pixels {
        let lx = (idx % width) - x0 + 1;
        let ly = (idx / width) - y0 + 1;
        grid[ly * pw + lx] = true;
    }

    let half_sqrt2 = 0.5 * SQRT_2;
    let mut perim = NeumaierSum::new();
    for y in 0..(ph - 1) {
        let row0 = y * pw;
        let row1 = row0 + pw;
        for x in 0..(pw - 1) {
            let c00 = u8::from(grid[row0 + x]);
            let c10 = u8::from(grid[row0 + x + 1]);
            let c01 = u8::from(grid[row1 + x]);
            let c11 = u8::from(grid[row1 + x + 1]);
            let code = c00 | (c10 << 1) | (c11 << 2) | (c01 << 3);
            let seg = match code {
                0 | 15 => 0.0,
                1 | 2 | 4 | 8 | 7 | 11 | 13 | 14 => half_sqrt2,
                3 | 6 | 9 | 12 => 1.0,
                5 | 10 => SQRT_2,
                _ => 0.0,
            };
            if seg > 0.0 {
                perim.add(seg);
            }
        }
    }
    // Exact Kulpa / Cauchy-Crofton unbiased factor pi / (8 * (sqrt(2) - 1)) ≈ 0.94806
    // removes the isotropic 5.48% overestimation of binary Marching-Squares contours.
    let kulpa_factor = PI / (8.0 * (SQRT_2 - 1.0));
    perim.total() * kulpa_factor
}

/// Fill 4-connected interior background holes inside a binary foreground mask.
fn fill_binary_holes(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    if width < 3 || height < 3 || n == 0 {
        return mask.to_vec();
    }
    let mut exterior = vec![false; n];
    let mut queue = VecDeque::new();

    for x in 0..width {
        for y in [0usize, height - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                queue.push_back(idx);
            }
        }
    }
    for y in 1..(height - 1) {
        for x in [0usize, width - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let nidx = (ny as usize) * width + (nx as usize);
            if !mask[nidx] && !exterior[nidx] {
                exterior[nidx] = true;
                queue.push_back(nidx);
            }
        }
    }

    (0..n).map(|i| mask[i] || !exterior[i]).collect()
}

/// Deterministic `libm`-backed separable 2D Gaussian blur with clamped edge boundary.
fn separable_gaussian_blur(data: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    if !sigma.is_finite() || sigma <= 1e-6 || width == 0 || height == 0 {
        return data.to_vec();
    }
    let radius = (det_ceil(3.0 * sigma) as usize).clamp(1, 32);
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0_f64; klen];
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut ksum = NeumaierSum::new();
    for (i, slot) in kernel.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f64;
        let v = det_exp(-d * d * inv_2s2);
        *slot = v;
        ksum.add(v);
    }
    let inv_sum = 1.0 / ksum.total().max(1e-15);
    for slot in &mut kernel {
        *slot *= inv_sum;
    }

    let n = width * height;
    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &w) in kernel.iter().enumerate() {
                let sx = (x as isize + k as isize - radius as isize).clamp(0, (width - 1) as isize)
                    as usize;
                acc.add(data[row + sx] * w);
            }
            tmp[row + x] = acc.total();
        }
    }

    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &w) in kernel.iter().enumerate() {
                let sy = (y as isize + k as isize - radius as isize).clamp(0, (height - 1) as isize)
                    as usize;
                acc.add(tmp[sy * width + x] * w);
            }
            out[row + x] = acc.total();
        }
    }
    out
}

/// Compute equivalent-ellipse major/minor axes, centroid, bbox, perimeter, circularity,
/// and form factor for an instance's pixel set.
struct ShapeMorphometry {
    centroid_xy: [f64; 2],
    bbox: [usize; 4],
    area_px: f64,
    perimeter_px: f64,
    length_px: f64,
    width_px: f64,
    aspect_ratio: f64,
    circularity: f64,
    form_factor: f64,
    orientation_deg: f64,
}

fn measure_shape_morphometry(pixels: &[usize], width: usize) -> ShapeMorphometry {
    let area_px = pixels.len() as f64;
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    let mut x0 = usize::MAX;
    let mut y0 = usize::MAX;
    let mut x1 = 0usize;
    let mut y1 = 0usize;

    for &idx in pixels {
        let x = idx % width;
        let y = idx / width;
        sx.add(x as f64);
        sy.add(y as f64);
        if x < x0 {
            x0 = x;
        }
        if x > x1 {
            x1 = x;
        }
        if y < y0 {
            y0 = y;
        }
        if y > y1 {
            y1 = y;
        }
    }
    let cx = sx.total() / area_px.max(1.0);
    let cy = sy.total() / area_px.max(1.0);

    // Second central moments with Sheppard continuous-pixel correction (+1/12)
    let mut m20 = NeumaierSum::new();
    let mut m02 = NeumaierSum::new();
    let mut m11 = NeumaierSum::new();
    for &idx in pixels {
        let dx = (idx % width) as f64 - cx;
        let dy = (idx / width) as f64 - cy;
        m20.add(dx * dx);
        m02.add(dy * dy);
        m11.add(dx * dy);
    }
    let mu20 = m20.total() / area_px.max(1.0) + (1.0 / 12.0);
    let mu02 = m02.total() / area_px.max(1.0) + (1.0 / 12.0);
    let mu11 = m11.total() / area_px.max(1.0);

    let trace = mu20 + mu02;
    let diff = mu20 - mu02;
    let disc = det_sqrt((diff * diff + 4.0 * mu11 * mu11).max(0.0));
    let lambda1 = (0.5 * (trace + disc)).max(1.0 / 12.0);
    let lambda2 = (0.5 * (trace - disc)).max(1.0 / 12.0);

    let length_px = 4.0 * det_sqrt(lambda1);
    let width_px = 4.0 * det_sqrt(lambda2);
    let aspect_ratio = (length_px / width_px.max(1e-9)).max(1.0);
    let mut orientation_deg = 0.5 * det_atan2(2.0 * mu11, diff) * (180.0 / PI);
    if orientation_deg < 0.0 {
        orientation_deg += 180.0;
    }

    let perimeter_px = marching_squares_perimeter(pixels, width, x0, y0, x1, y1);
    let raw_circ = if perimeter_px > 1e-9 {
        (4.0 * PI * area_px) / (perimeter_px * perimeter_px)
    } else {
        0.0
    };
    let circularity = raw_circ.clamp(0.0, 1.0);
    let form_factor = if area_px > 0.0 && perimeter_px > 1e-9 {
        ((perimeter_px * perimeter_px) / (4.0 * PI * area_px)).max(1.0)
    } else {
        1.0
    };

    ShapeMorphometry {
        centroid_xy: [cx, cy],
        bbox: [x0, y0, x1, y1],
        area_px,
        perimeter_px,
        length_px,
        width_px,
        aspect_ratio,
        circularity,
        form_factor,
        orientation_deg,
    }
}

// ---------------------------------------------------------------------------
// 1. TEM / SEM Mitochondria & ER–Mito Contact Sites
// ---------------------------------------------------------------------------

fn default_nm_per_px_em() -> f64 {
    5.0
}
fn default_er_contact_threshold_nm() -> f64 {
    30.0
}
fn default_min_mito_area_px() -> usize {
    16
}

/// Parameters for EM mitochondrion morphometry and optional ER–mitochondria contact analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmMitoParams {
    /// Physical pixel calibration in nanometers per pixel (`nm/px`).
    #[serde(default = "default_nm_per_px_em")]
    pub nm_per_px: f64,
    /// Maximum boundary-to-boundary distance (`nm`) defining a Mitochondria–ER Contact (MERC/MAM).
    #[serde(default = "default_er_contact_threshold_nm")]
    pub er_contact_threshold_nm: f64,
    /// Minimum pixel area for a valid mitochondrion instance.
    #[serde(default = "default_min_mito_area_px")]
    pub min_area_px: usize,
}

impl Default for EmMitoParams {
    fn default() -> Self {
        Self {
            nm_per_px: default_nm_per_px_em(),
            er_contact_threshold_nm: default_er_contact_threshold_nm(),
            min_area_px: default_min_mito_area_px(),
        }
    }
}

/// Per-mitochondrion morphological and ER-contact measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmMitoObject {
    pub mito_id: u32,
    pub centroid_xy: [f64; 2],
    pub bbox: [usize; 4],
    pub area_px: f64,
    pub area_nm2: f64,
    pub perimeter_px: f64,
    pub perimeter_nm: f64,
    pub length_px: f64,
    pub length_nm: f64,
    pub width_px: f64,
    pub width_nm: f64,
    pub aspect_ratio: f64,
    pub circularity: f64,
    pub form_factor: f64,
    pub orientation_deg: f64,
    pub er_distance_px: Option<f64>,
    pub er_distance_nm: Option<f64>,
    pub er_contact_pct: Option<f64>,
    pub er_contact_length_nm: Option<f64>,
    pub in_er_contact: Option<bool>,
}

/// Complete TEM/SEM mitochondria morphometry and ER-contact report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmMitoReport {
    pub width: usize,
    pub height: usize,
    pub nm_per_px: f64,
    pub er_contact_threshold_nm: f64,
    pub has_er_mask: bool,
    pub mitochondria_count: usize,
    pub mean_area_nm2: f64,
    pub mean_length_nm: f64,
    pub mean_width_nm: f64,
    pub mean_aspect_ratio: f64,
    pub mean_circularity: f64,
    pub mean_form_factor: f64,
    pub mito_in_er_contact_count: usize,
    pub mito_in_er_contact_pct: f64,
    pub mean_er_distance_nm: Option<f64>,
    pub mean_er_contact_pct: Option<f64>,
    pub mitochondria: Vec<EmMitoObject>,
    pub report_sha256: String,
}

/// Quantify per-mitochondrion length, width, aspect ratio, circularity, form factor ($P^2/(4\pi A)$),
/// area (`nm²`), and optional ER–mitochondria shortest boundary distance (`nm`) & `% ER-mito contact`.
pub fn analyze_em_mitochondria(
    mito_mask: &[u32],
    er_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    params: &EmMitoParams,
) -> EngineResult<EmMitoReport> {
    let n = validate_2d_dims(width, height, mito_mask.len())?;
    if !params.nm_per_px.is_finite() || params.nm_per_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "nm_per_px must be finite and > 0".into(),
        ));
    }
    if !params.er_contact_threshold_nm.is_finite() || params.er_contact_threshold_nm < 0.0 {
        return Err(EngineError::InvalidInput(
            "er_contact_threshold_nm must be finite and >= 0".into(),
        ));
    }

    let edt_to_er: Option<Vec<f64>> = match er_mask {
        Some(er) => {
            if er.len() != n {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{width}x{height} ({n})"),
                    actual: er.len().to_string(),
                });
            }
            if er.iter().any(|&v| v != 0) {
                let not_er: Vec<bool> = er.iter().map(|&v| v == 0).collect();
                Some(euclidean_distance_transform_2d(&not_er, width, height))
            } else {
                None
            }
        }
        None => None,
    };

    let (instance_map, raw_instances) = split_labeled_components(mito_mask, width, height);
    let min_area = params.min_area_px.max(1);
    let nm = params.nm_per_px;
    let nm2 = nm * nm;
    let thresh_px = params.er_contact_threshold_nm / nm;

    let mut mitochondria = Vec::new();
    let mut area_sum = NeumaierSum::new();
    let mut len_sum = NeumaierSum::new();
    let mut wid_sum = NeumaierSum::new();
    let mut ar_sum = NeumaierSum::new();
    let mut circ_sum = NeumaierSum::new();
    let mut ff_sum = NeumaierSum::new();
    let mut er_dist_sum = NeumaierSum::new();
    let mut er_pct_sum = NeumaierSum::new();
    let mut contact_count = 0usize;
    let mut next_id = 0u32;

    for (raw_id, pixels) in raw_instances {
        if pixels.len() < min_area {
            continue;
        }
        next_id += 1;
        let shape = measure_shape_morphometry(&pixels, width);

        let area_nm2 = shape.area_px * nm2;
        let perimeter_nm = shape.perimeter_px * nm;
        let length_nm = shape.length_px * nm;
        let width_nm = shape.width_px * nm;

        let (er_distance_px, er_distance_nm, er_contact_pct, er_contact_length_nm, in_er_contact) =
            if let Some(ref edt) = edt_to_er {
                let mut min_d = f64::INFINITY;
                let mut boundary_total = 0usize;
                let mut boundary_contact = 0usize;
                for &idx in &pixels {
                    let x = idx % width;
                    let y = idx / width;
                    let is_boundary = x == 0
                        || y == 0
                        || x + 1 == width
                        || y + 1 == height
                        || instance_map[idx - 1] != raw_id
                        || instance_map[idx + 1] != raw_id
                        || instance_map[idx - width] != raw_id
                        || instance_map[idx + width] != raw_id;
                    if is_boundary {
                        boundary_total += 1;
                        let d = edt[idx];
                        if d < min_d {
                            min_d = d;
                        }
                        if d <= thresh_px + 1e-9 {
                            boundary_contact += 1;
                        }
                    }
                }
                let d_px = if min_d.is_finite() { min_d } else { 0.0 };
                let d_nm = d_px * nm;
                let pct = if boundary_total > 0 {
                    100.0 * (boundary_contact as f64) / (boundary_total as f64)
                } else {
                    0.0
                };
                let c_len = perimeter_nm * (pct / 100.0);
                let is_contact = d_px <= thresh_px + 1e-9;
                if is_contact {
                    contact_count += 1;
                }
                er_dist_sum.add(d_nm);
                er_pct_sum.add(pct);
                (
                    Some(d_px),
                    Some(d_nm),
                    Some(pct),
                    Some(c_len),
                    Some(is_contact),
                )
            } else {
                (None, None, None, None, None)
            };

        area_sum.add(area_nm2);
        len_sum.add(length_nm);
        wid_sum.add(width_nm);
        ar_sum.add(shape.aspect_ratio);
        circ_sum.add(shape.circularity);
        ff_sum.add(shape.form_factor);

        mitochondria.push(EmMitoObject {
            mito_id: next_id,
            centroid_xy: shape.centroid_xy,
            bbox: shape.bbox,
            area_px: shape.area_px,
            area_nm2,
            perimeter_px: shape.perimeter_px,
            perimeter_nm,
            length_px: shape.length_px,
            length_nm,
            width_px: shape.width_px,
            width_nm,
            aspect_ratio: shape.aspect_ratio,
            circularity: shape.circularity,
            form_factor: shape.form_factor,
            orientation_deg: shape.orientation_deg,
            er_distance_px,
            er_distance_nm,
            er_contact_pct,
            er_contact_length_nm,
            in_er_contact,
        });
    }

    let count = mitochondria.len();
    let inv = if count > 0 { 1.0 / (count as f64) } else { 0.0 };
    let has_er_mask = edt_to_er.is_some();
    let mean_er_distance_nm = if has_er_mask && count > 0 {
        Some(er_dist_sum.total() * inv)
    } else {
        None
    };
    let mean_er_contact_pct = if has_er_mask && count > 0 {
        Some(er_pct_sum.total() * inv)
    } else {
        None
    };
    let mito_in_er_contact_pct = if has_er_mask && count > 0 {
        100.0 * (contact_count as f64) * inv
    } else {
        0.0
    };

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(nm);
    db.push_f64(params.er_contact_threshold_nm);
    db.push_bool(has_er_mask);
    db.push_usize(count);
    for m in &mitochondria {
        db.push_u32(m.mito_id);
        db.push_f64(m.centroid_xy[0]);
        db.push_f64(m.centroid_xy[1]);
        db.push_f64(m.area_nm2);
        db.push_f64(m.length_nm);
        db.push_f64(m.width_nm);
        db.push_f64(m.aspect_ratio);
        db.push_f64(m.circularity);
        db.push_f64(m.form_factor);
        db.push_opt_f64(m.er_distance_nm);
        db.push_opt_f64(m.er_contact_pct);
    }
    let report_sha256 = db.finish();

    Ok(EmMitoReport {
        width,
        height,
        nm_per_px: nm,
        er_contact_threshold_nm: params.er_contact_threshold_nm,
        has_er_mask,
        mitochondria_count: count,
        mean_area_nm2: area_sum.total() * inv,
        mean_length_nm: len_sum.total() * inv,
        mean_width_nm: wid_sum.total() * inv,
        mean_aspect_ratio: ar_sum.total() * inv,
        mean_circularity: circ_sum.total() * inv,
        mean_form_factor: ff_sum.total() * inv,
        mito_in_er_contact_count: contact_count,
        mito_in_er_contact_pct,
        mean_er_distance_nm,
        mean_er_contact_pct,
        mitochondria,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 2. Myelin Sheath g-Ratio Morphometry
// ---------------------------------------------------------------------------

fn default_nm_per_px_myelin() -> f64 {
    10.0
}
fn default_min_axon_area_px() -> usize {
    9
}

/// Parameters for concentric inner-axon vs outer-myelin sheath g-ratio analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MyelinGRatioParams {
    /// Pixel pitch in nanometers per pixel (`nm/px`).
    #[serde(default = "default_nm_per_px_myelin")]
    pub nm_per_px: f64,
    /// Minimum pixel area for an inner axon cross-section.
    #[serde(default = "default_min_axon_area_px")]
    pub min_axon_area_px: usize,
    /// Whether to include unmyelinated axons (`myelin_area == 0`, `g = 1.0`) in the fiber table.
    #[serde(default)]
    pub include_unmyelinated: bool,
}

impl Default for MyelinGRatioParams {
    fn default() -> Self {
        Self {
            nm_per_px: default_nm_per_px_myelin(),
            min_axon_area_px: default_min_axon_area_px(),
            include_unmyelinated: false,
        }
    }
}

/// Individual myelinated fiber measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MyelinFiberMetrics {
    pub fiber_id: u32,
    pub centroid_xy: [f64; 2],
    pub axon_area_px: f64,
    pub myelin_area_px: f64,
    pub fiber_area_px: f64,
    pub axon_diameter_nm: f64,
    pub axon_diameter_um: f64,
    pub fiber_diameter_nm: f64,
    pub fiber_diameter_um: f64,
    pub myelin_thickness_nm: f64,
    pub g_ratio: f64,
}

/// Cohort-level myelin g-ratio report with linear trend vs axon diameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MyelinGRatioReport {
    pub width: usize,
    pub height: usize,
    pub nm_per_px: f64,
    pub fiber_count: usize,
    pub unmyelinated_axon_count: usize,
    pub mean_g_ratio: f64,
    pub std_g_ratio: f64,
    pub median_g_ratio: f64,
    pub mean_axon_diameter_um: f64,
    pub std_axon_diameter_um: f64,
    pub mean_myelin_thickness_nm: f64,
    pub std_myelin_thickness_nm: f64,
    pub gratio_vs_diameter_slope: Option<f64>,
    pub gratio_vs_diameter_intercept: Option<f64>,
    pub gratio_vs_diameter_r2: Option<f64>,
    pub fibers: Vec<MyelinFiberMetrics>,
    pub report_sha256: String,
}

/// Measure concentric inner-axon vs outer-myelin sheaths to compute exact
/// $g = d_{\text{inner}} / d_{\text{outer}}$, myelin thickness (`nm`), axon diameter (`µm`),
/// and cohort statistics. Supports both ring-only and filled outer `myelin_mask` inputs,
/// and automatically separates touching myelin sheaths via Voronoi watershed from axon cores.
pub fn analyze_myelin_gratio(
    axon_mask: &[u32],
    myelin_mask: &[u32],
    width: usize,
    height: usize,
    params: &MyelinGRatioParams,
) -> EngineResult<MyelinGRatioReport> {
    let n = validate_2d_dims(width, height, axon_mask.len())?;
    if myelin_mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: myelin_mask.len().to_string(),
        });
    }
    if !params.nm_per_px.is_finite() || params.nm_per_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "nm_per_px must be finite and > 0".into(),
        ));
    }

    let min_axon = params.min_axon_area_px.max(1);
    let (axon_inst_map, raw_axons) = split_labeled_components(axon_mask, width, height);

    // Retain valid axons with compact IDs 1..=K
    let mut valid_axon_markers = vec![0u32; n];
    let mut axon_records: Vec<(u32, u32, Vec<usize>)> = Vec::new(); // (compact_id, orig_src_label, pixels)
    let mut compact_id = 0u32;
    for (_, pixels) in raw_axons {
        if pixels.len() < min_axon {
            continue;
        }
        compact_id += 1;
        let orig_label = axon_mask[pixels[0]];
        for &idx in &pixels {
            valid_axon_markers[idx] = compact_id;
        }
        axon_records.push((compact_id, orig_label, pixels));
    }

    // Determine whether myelin_mask carries explicit 1-to-1 matching multi-IDs (>1 distinct positive IDs
    // with every compact axon having a unique orig_label present in myelin_mask) or should be
    // partitioned via connected union + Voronoi watershed.
    let mut distinct_myelin_ids = BTreeMap::<u32, usize>::new();
    for &v in myelin_mask {
        if v > 0 {
            *distinct_myelin_ids.entry(v).or_insert(0) += 1;
        }
    }
    let mut orig_to_compact = BTreeMap::<u32, u32>::new();
    for &(cid, orig, _) in &axon_records {
        orig_to_compact.insert(orig, cid);
    }
    let matching_ids = distinct_myelin_ids.len() > 1
        && orig_to_compact.len() == axon_records.len()
        && axon_records
            .iter()
            .all(|(_, orig, _)| *orig > 0 && distinct_myelin_ids.contains_key(orig));

    // Build whole-fiber ownership map (0 = background, 1..=K = compact_id)
    let fiber_owner: Vec<u32> = if matching_ids {
        let mut owner = valid_axon_markers.clone();
        for i in 0..n {
            if owner[i] == 0 && myelin_mask[i] > 0 {
                if let Some(&cid) = orig_to_compact.get(&myelin_mask[i]) {
                    owner[i] = cid;
                }
            }
        }
        owner
    } else {
        // Union of valid axons and myelin sheath; partition via exact distance from valid axons
        // inside the fiber union so touching sheaths split along the Voronoi bisector!
        let fiber_union: Vec<bool> = (0..n)
            .map(|i| valid_axon_markers[i] > 0 || myelin_mask[i] > 0)
            .collect();
        let not_axon: Vec<bool> = valid_axon_markers.iter().map(|&v| v == 0).collect();
        let dist_from_axon = euclidean_distance_transform_2d(&not_axon, width, height);
        watershed_2d(
            &dist_from_axon,
            &valid_axon_markers,
            &fiber_union,
            width,
            height,
        )
    };
    let _ = axon_inst_map;

    let mut fiber_area_counts = vec![0usize; axon_records.len() + 1];
    for &owner in &fiber_owner {
        if owner > 0 && (owner as usize) < fiber_area_counts.len() {
            fiber_area_counts[owner as usize] += 1;
        }
    }

    let nm = params.nm_per_px;
    let mut fibers = Vec::new();
    let mut unmyelinated_axon_count = 0usize;
    let mut out_id = 0u32;

    for (cid, _, axon_pixels) in axon_records {
        let axon_area = axon_pixels.len();
        let fiber_area = fiber_area_counts[cid as usize].max(axon_area);
        let myelin_area = fiber_area.saturating_sub(axon_area);
        if myelin_area == 0 {
            unmyelinated_axon_count += 1;
            if !params.include_unmyelinated {
                continue;
            }
        }
        out_id += 1;

        let mut sx = NeumaierSum::new();
        let mut sy = NeumaierSum::new();
        for &idx in &axon_pixels {
            sx.add((idx % width) as f64);
            sy.add((idx / width) as f64);
        }
        let cx = sx.total() / (axon_area as f64);
        let cy = sy.total() / (axon_area as f64);

        let axon_area_px = axon_area as f64;
        let fiber_area_px = fiber_area as f64;
        let myelin_area_px = myelin_area as f64;

        let d_inner_px = 2.0 * det_sqrt(axon_area_px / PI);
        let d_outer_px = 2.0 * det_sqrt(fiber_area_px / PI);
        let axon_diameter_nm = d_inner_px * nm;
        let fiber_diameter_nm = d_outer_px * nm;
        let axon_diameter_um = axon_diameter_nm * 1e-3;
        let fiber_diameter_um = fiber_diameter_nm * 1e-3;
        let myelin_thickness_nm = 0.5 * (fiber_diameter_nm - axon_diameter_nm).max(0.0);
        let g_ratio = if d_outer_px > 1e-12 {
            (d_inner_px / d_outer_px).clamp(0.0, 1.0)
        } else {
            0.0
        };

        fibers.push(MyelinFiberMetrics {
            fiber_id: out_id,
            centroid_xy: [cx, cy],
            axon_area_px,
            myelin_area_px,
            fiber_area_px,
            axon_diameter_nm,
            axon_diameter_um,
            fiber_diameter_nm,
            fiber_diameter_um,
            myelin_thickness_nm,
            g_ratio,
        });
    }

    let g_vals: Vec<f64> = fibers.iter().map(|f| f.g_ratio).collect();
    let d_vals: Vec<f64> = fibers.iter().map(|f| f.axon_diameter_um).collect();
    let t_vals: Vec<f64> = fibers.iter().map(|f| f.myelin_thickness_nm).collect();

    let (mean_g_ratio, std_g_ratio) = mean_std_f64(&g_vals).unwrap_or((0.0, 0.0));
    let median_g_ratio = median_f64(&g_vals).unwrap_or(0.0);
    let (mean_axon_diameter_um, std_axon_diameter_um) = mean_std_f64(&d_vals).unwrap_or((0.0, 0.0));
    let (mean_myelin_thickness_nm, std_myelin_thickness_nm) =
        mean_std_f64(&t_vals).unwrap_or((0.0, 0.0));

    // OLS regression: g_ratio = slope * axon_diameter_um + intercept
    let (slope, intercept, r2) = if fibers.len() >= 2 {
        let mut sxx = NeumaierSum::new();
        let mut sxy = NeumaierSum::new();
        let mut syy = NeumaierSum::new();
        for f in &fibers {
            let dx = f.axon_diameter_um - mean_axon_diameter_um;
            let dy = f.g_ratio - mean_g_ratio;
            sxx.add(dx * dx);
            sxy.add(dx * dy);
            syy.add(dy * dy);
        }
        let xx = sxx.total();
        if xx > 1e-15 {
            let b = sxy.total() / xx;
            let a = mean_g_ratio - b * mean_axon_diameter_um;
            let yy = syy.total();
            let r_sq = if yy > 1e-15 {
                ((sxy.total() * sxy.total()) / (xx * yy)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (Some(b), Some(a), Some(r_sq))
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(nm);
    db.push_usize(fibers.len());
    db.push_usize(unmyelinated_axon_count);
    for f in &fibers {
        db.push_u32(f.fiber_id);
        db.push_f64(f.axon_diameter_um);
        db.push_f64(f.myelin_thickness_nm);
        db.push_f64(f.g_ratio);
    }
    let report_sha256 = db.finish();

    Ok(MyelinGRatioReport {
        width,
        height,
        nm_per_px: nm,
        fiber_count: fibers.len(),
        unmyelinated_axon_count,
        mean_g_ratio,
        std_g_ratio,
        median_g_ratio,
        mean_axon_diameter_um,
        std_axon_diameter_um,
        mean_myelin_thickness_nm,
        std_myelin_thickness_nm,
        gratio_vs_diameter_slope: slope,
        gratio_vs_diameter_intercept: intercept,
        gratio_vs_diameter_r2: r2,
        fibers,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 3. Vesicle & Nanoparticle Size Distribution (Watershed-Split)
// ---------------------------------------------------------------------------

fn default_true() -> bool {
    true
}
fn default_vesicle_nm_per_px() -> f64 {
    2.0
}
fn default_vesicle_smooth_sigma() -> f64 {
    0.8
}
fn default_vesicle_h_maxima() -> f64 {
    1.2
}
fn default_vesicle_min_area() -> usize {
    9
}

/// Parameters for watershed-split vesicle / nanoparticle segmentation and size distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VesicleNanoparticleParams {
    /// Pixel pitch in nanometers per pixel (`nm/px`).
    #[serde(default = "default_vesicle_nm_per_px")]
    pub nm_per_px: f64,
    /// `true` for dark particles on bright TEM background; `false` for bright STEM/fluorescence.
    #[serde(default = "default_true")]
    pub dark_particles: bool,
    /// Optional fixed intensity threshold; `None` uses Otsu auto-threshold.
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    /// Pre-threshold separable Gaussian blur sigma (`0.0` disables).
    #[serde(default = "default_vesicle_smooth_sigma")]
    pub gaussian_smooth_sigma: f64,
    /// Fill interior holes (recommended for hollow synaptic vesicles with dark membranes).
    #[serde(default = "default_true")]
    pub fill_holes: bool,
    /// Split touching particles via EDT H-maxima + Meyer priority-queue watershed.
    #[serde(default = "default_true")]
    pub watershed_split: bool,
    /// H-maxima prominence (`px`) on the smoothed EDT for watershed seed separation.
    #[serde(default = "default_vesicle_h_maxima")]
    pub h_maxima_px: f64,
    /// Gaussian smoothing sigma (`px`) applied to EDT prior to H-maxima extraction.
    #[serde(default = "default_vesicle_smooth_sigma")]
    pub edt_smooth_sigma: f64,
    /// Minimum accepted particle area in pixels.
    #[serde(default = "default_vesicle_min_area")]
    pub min_area_px: usize,
    /// Optional maximum accepted particle area in pixels.
    #[serde(default)]
    pub max_area_px: Option<usize>,
    /// Minimum circularity (`0.0..=1.0`) filter.
    #[serde(default)]
    pub min_circularity: f64,
    /// Exclude particles touching the image border.
    #[serde(default)]
    pub exclude_border: bool,
}

impl Default for VesicleNanoparticleParams {
    fn default() -> Self {
        Self {
            nm_per_px: default_vesicle_nm_per_px(),
            dark_particles: true,
            manual_threshold: None,
            gaussian_smooth_sigma: default_vesicle_smooth_sigma(),
            fill_holes: true,
            watershed_split: true,
            h_maxima_px: default_vesicle_h_maxima(),
            edt_smooth_sigma: default_vesicle_smooth_sigma(),
            min_area_px: default_vesicle_min_area(),
            max_area_px: None,
            min_circularity: 0.0,
            exclude_border: false,
        }
    }
}

/// Single measured vesicle or nanoparticle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VesicleParticle {
    pub particle_id: u32,
    pub centroid_xy: [f64; 2],
    pub area_px: f64,
    pub area_nm2: f64,
    pub equivalent_diameter_px: f64,
    pub equivalent_diameter_nm: f64,
    pub circularity: f64,
    pub nearest_neighbor_nm: Option<f64>,
}

/// Complete watershed-split vesicle / nanoparticle size distribution report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VesicleNanoparticleReport {
    pub width: usize,
    pub height: usize,
    pub nm_per_px: f64,
    pub threshold_used: f64,
    pub particle_count: usize,
    pub d10_nm: f64,
    pub d50_nm: f64,
    pub d90_nm: f64,
    pub span: f64,
    pub mean_diameter_nm: f64,
    pub std_diameter_nm: f64,
    pub cv_pct: f64,
    pub pdi: f64,
    pub mean_nnd_nm: Option<f64>,
    pub std_nnd_nm: Option<f64>,
    pub median_nnd_nm: Option<f64>,
    pub particles: Vec<VesicleParticle>,
    pub labels: Vec<u32>,
    pub labels_sha256: String,
    pub report_sha256: String,
}

/// Segment and count touching vesicles or nanoparticles via EDT + Meyer watershed, returning
/// exact equivalent diameter distribution (`D10`, `D50`, `D90`, mean, SD, CV%, PDI) and
/// nearest-neighbor center-to-center spacing (`nm`).
pub fn analyze_vesicles_nanoparticles(
    image: &[f32],
    width: usize,
    height: usize,
    params: &VesicleNanoparticleParams,
) -> EngineResult<VesicleNanoparticleReport> {
    let n = validate_2d_dims(width, height, image.len())?;
    if !params.nm_per_px.is_finite() || params.nm_per_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "nm_per_px must be finite and > 0".into(),
        ));
    }

    // Sanitize non-finite values with finite median
    let finite_vals: Vec<f64> = image
        .iter()
        .map(|&v| f64::from(v))
        .filter(|v| v.is_finite())
        .collect();
    if finite_vals.is_empty() {
        let labels = vec![0u32; n];
        let labels_sha256 = hash_u32_le(&labels);
        let mut db = DigestBuilder::new();
        db.push_usize(width);
        db.push_usize(height);
        db.push_usize(0);
        let report_sha256 = db.finish();
        return Ok(VesicleNanoparticleReport {
            width,
            height,
            nm_per_px: params.nm_per_px,
            threshold_used: 0.0,
            particle_count: 0,
            d10_nm: 0.0,
            d50_nm: 0.0,
            d90_nm: 0.0,
            span: 0.0,
            mean_diameter_nm: 0.0,
            std_diameter_nm: 0.0,
            cv_pct: 0.0,
            pdi: 0.0,
            mean_nnd_nm: None,
            std_nnd_nm: None,
            median_nnd_nm: None,
            particles: Vec::new(),
            labels,
            labels_sha256,
            report_sha256,
        });
    }
    let fill_val = median_f64(&finite_vals).unwrap_or(0.0);
    let clean: Vec<f64> = image
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            if x.is_finite() {
                x
            } else {
                fill_val
            }
        })
        .collect();

    // Constant-image fast exit
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &clean {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let smoothed = if params.gaussian_smooth_sigma > 0.0 {
        separable_gaussian_blur(&clean, width, height, params.gaussian_smooth_sigma)
    } else {
        clean
    };

    let thresh = match params.manual_threshold {
        Some(t) if t.is_finite() => t,
        Some(_) => {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
        None => {
            if max_v - min_v <= 1e-12 {
                min_v
            } else {
                threshold_otsu(&smoothed)?
            }
        }
    };

    let mut binary: Vec<bool> = if max_v - min_v <= 1e-12 && params.manual_threshold.is_none() {
        vec![false; n]
    } else {
        smoothed
            .iter()
            .map(|&v| {
                if params.dark_particles {
                    v < thresh
                } else {
                    v > thresh
                }
            })
            .collect()
    };

    if params.fill_holes && binary.iter().any(|&b| b) {
        binary = fill_binary_holes(&binary, width, height);
    }

    // Watershed splitting of touching particles
    let raw_labels: Vec<u32> = if !binary.iter().any(|&b| b) {
        vec![0u32; n]
    } else if params.watershed_split {
        let edt = euclidean_distance_transform_2d(&binary, width, height);
        let smooth_edt = if params.edt_smooth_sigma > 0.0 {
            separable_gaussian_blur(&edt, width, height, params.edt_smooth_sigma)
        } else {
            edt
        };
        let mut seed_mask = h_maxima_2d(&smooth_edt, width, height, params.h_maxima_px.max(0.1));
        for i in 0..n {
            if !binary[i] {
                seed_mask[i] = false;
            }
        }
        // Rescue any connected foreground component smaller than h_maxima_px that got 0 seeds
        let (cc_labels, cc_count) = connected_components_2d(&binary, width, height);
        if cc_count > 0 {
            let mut has_seed = vec![false; (cc_count as usize) + 1];
            let mut best_val = vec![f64::NEG_INFINITY; (cc_count as usize) + 1];
            let mut best_idx = vec![0usize; (cc_count as usize) + 1];
            for i in 0..n {
                let cid = cc_labels[i] as usize;
                if cid == 0 {
                    continue;
                }
                if seed_mask[i] {
                    has_seed[cid] = true;
                }
                if smooth_edt[i] > best_val[cid] {
                    best_val[cid] = smooth_edt[i];
                    best_idx[cid] = i;
                }
            }
            for cid in 1..=(cc_count as usize) {
                if !has_seed[cid] && best_val[cid].is_finite() {
                    seed_mask[best_idx[cid]] = true;
                }
            }
        }
        let (seed_labels, _) = connected_components_2d(&seed_mask, width, height);
        let neg_edt: Vec<f64> = smooth_edt.iter().map(|&v| -v).collect();
        watershed_2d(&neg_edt, &seed_labels, &binary, width, height)
    } else {
        connected_components_2d(&binary, width, height).0
    };

    // Group pixels per watershed region
    let mut regions: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, &lbl) in raw_labels.iter().enumerate() {
        if lbl > 0 {
            regions.entry(lbl).or_default().push(idx);
        }
    }

    let nm = params.nm_per_px;
    let nm2 = nm * nm;
    let min_area = params.min_area_px.max(1);
    let mut labels = vec![0u32; n];
    let mut particles: Vec<VesicleParticle> = Vec::new();
    let mut next_id = 0u32;

    for pixels in regions.into_values() {
        let area = pixels.len();
        if area < min_area {
            continue;
        }
        if let Some(max_a) = params.max_area_px {
            if area > max_a {
                continue;
            }
        }
        let shape = measure_shape_morphometry(&pixels, width);
        if params.exclude_border {
            let [x0, y0, x1, y1] = shape.bbox;
            if x0 == 0 || y0 == 0 || x1 + 1 == width || y1 + 1 == height {
                continue;
            }
        }
        if shape.circularity < params.min_circularity {
            continue;
        }
        next_id += 1;
        for &idx in &pixels {
            labels[idx] = next_id;
        }
        let eq_d_px = 2.0 * det_sqrt(shape.area_px / PI);
        let eq_d_nm = eq_d_px * nm;
        particles.push(VesicleParticle {
            particle_id: next_id,
            centroid_xy: shape.centroid_xy,
            area_px: shape.area_px,
            area_nm2: shape.area_px * nm2,
            equivalent_diameter_px: eq_d_px,
            equivalent_diameter_nm: eq_d_nm,
            circularity: shape.circularity,
            nearest_neighbor_nm: None,
        });
    }

    // Nearest-neighbor center-to-center spacing (nm) via deterministic spatial hash grid
    let k = particles.len();
    let mut nnd_vals = Vec::new();
    if k >= 2 {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in &particles {
            let [x, y] = p.centroid_xy;
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        let area_span = (max_x - min_x).max(1.0) * (max_y - min_y).max(1.0);
        let cell = det_sqrt(area_span / (k as f64)).max(1.0);
        let inv_cell = 1.0 / cell;

        let mut grid: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        let mut cell_coords: Vec<(i64, i64)> = Vec::with_capacity(k);
        let mut max_cx = 0i64;
        let mut max_cy = 0i64;
        for (i, p) in particles.iter().enumerate() {
            let cx = crate::math::det_floor((p.centroid_xy[0] - min_x) * inv_cell) as i64;
            let cy = crate::math::det_floor((p.centroid_xy[1] - min_y) * inv_cell) as i64;
            if cx > max_cx {
                max_cx = cx;
            }
            if cy > max_cy {
                max_cy = cy;
            }
            cell_coords.push((cx, cy));
            grid.entry((cx, cy)).or_default().push(i);
        }
        let max_ring = max_cx.max(max_cy).min(32);

        for i in 0..k {
            let [xi, yi] = particles[i].centroid_xy;
            let (cx, cy) = cell_coords[i];
            let mut min_d2 = f64::INFINITY;

            for ring in 0..=max_ring {
                if ring > 0 {
                    let min_possible = ((ring - 1) as f64) * cell;
                    if min_possible * min_possible >= min_d2 {
                        break;
                    }
                }
                if ring == 0 {
                    if let Some(bucket) = grid.get(&(cx, cy)) {
                        for &j in bucket {
                            if j != i {
                                let dx = particles[j].centroid_xy[0] - xi;
                                let dy = particles[j].centroid_xy[1] - yi;
                                let d2 = dx * dx + dy * dy;
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                            }
                        }
                    }
                } else {
                    for dx_c in -ring..=ring {
                        for dy_c in [-ring, ring] {
                            if let Some(bucket) = grid.get(&(cx + dx_c, cy + dy_c)) {
                                for &j in bucket {
                                    if j != i {
                                        let dx = particles[j].centroid_xy[0] - xi;
                                        let dy = particles[j].centroid_xy[1] - yi;
                                        let d2 = dx * dx + dy * dy;
                                        if d2 < min_d2 {
                                            min_d2 = d2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for dy_c in (-ring + 1)..=(ring - 1) {
                        for dx_c in [-ring, ring] {
                            if let Some(bucket) = grid.get(&(cx + dx_c, cy + dy_c)) {
                                for &j in bucket {
                                    if j != i {
                                        let dx = particles[j].centroid_xy[0] - xi;
                                        let dy = particles[j].centroid_xy[1] - yi;
                                        let d2 = dx * dx + dy * dy;
                                        if d2 < min_d2 {
                                            min_d2 = d2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Fallback for extreme sparse outliers beyond ring 32
            if !min_d2.is_finite() {
                for (j, pj) in particles.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let dx = pj.centroid_xy[0] - xi;
                    let dy = pj.centroid_xy[1] - yi;
                    let d2 = dx * dx + dy * dy;
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
            }

            if min_d2.is_finite() {
                let min_d = det_sqrt(min_d2) * nm;
                particles[i].nearest_neighbor_nm = Some(min_d);
                nnd_vals.push(min_d);
            }
        }
    }

    let diams: Vec<f64> = particles.iter().map(|p| p.equivalent_diameter_nm).collect();
    let d10_nm = percentile_f64(&diams, 10.0).unwrap_or(0.0);
    let d50_nm = percentile_f64(&diams, 50.0).unwrap_or(0.0);
    let d90_nm = percentile_f64(&diams, 90.0).unwrap_or(0.0);
    let span = if d50_nm > 1e-12 {
        (d90_nm - d10_nm) / d50_nm
    } else {
        0.0
    };
    let (mean_diameter_nm, std_diameter_nm) = mean_std_f64(&diams).unwrap_or((0.0, 0.0));
    let cv_ratio = if mean_diameter_nm > 1e-12 {
        std_diameter_nm / mean_diameter_nm
    } else {
        0.0
    };
    let cv_pct = 100.0 * cv_ratio;
    let pdi = cv_ratio * cv_ratio;

    let (mean_nnd_nm, std_nnd_nm) = match mean_std_f64(&nnd_vals) {
        Some((m, s)) => (Some(m), Some(s)),
        None => (None, None),
    };
    let median_nnd_nm = median_f64(&nnd_vals);
    let labels_sha256 = hash_u32_le(&labels);

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(nm);
    db.push_f64(thresh);
    db.push_usize(k);
    db.push_f64(d10_nm);
    db.push_f64(d50_nm);
    db.push_f64(d90_nm);
    db.push_f64(mean_diameter_nm);
    db.push_f64(std_diameter_nm);
    db.push_f64(pdi);
    db.push_opt_f64(mean_nnd_nm);
    for p in &particles {
        db.push_u32(p.particle_id);
        db.push_f64(p.equivalent_diameter_nm);
        db.push_opt_f64(p.nearest_neighbor_nm);
    }
    let report_sha256 = db.finish();

    Ok(VesicleNanoparticleReport {
        width,
        height,
        nm_per_px: nm,
        threshold_used: thresh,
        particle_count: k,
        d10_nm,
        d50_nm,
        d90_nm,
        span,
        mean_diameter_nm,
        std_diameter_nm,
        cv_pct,
        pdi,
        mean_nnd_nm,
        std_nnd_nm,
        median_nnd_nm,
        particles,
        labels,
        labels_sha256,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 4. Crystallographic 2D FFT Lattice d-Spacing
// ---------------------------------------------------------------------------

fn default_hrtem_nm_per_px() -> f64 {
    0.05
}
fn default_max_fft_peaks() -> usize {
    5
}
fn default_fft_min_snr() -> f64 {
    4.0
}

/// Parameters for 2D Hann-windowed FFT radial profile crystallographic lattice $d$-spacing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FftDSpacingParams {
    /// Pixel calibration in nanometers per pixel (e.g. `0.05` nm/px = `0.5 Å/px` for HRTEM).
    #[serde(default = "default_hrtem_nm_per_px")]
    pub nm_per_px: f64,
    /// Apply a 2D separable Hann window to eliminate spectral leakage from image borders.
    #[serde(default = "default_true")]
    pub apply_hann_window: bool,
    /// Optional minimum $d$-spacing (`nm`) to search (bounded below by Nyquist `2 * nm_per_px`).
    #[serde(default)]
    pub min_d_spacing_nm: Option<f64>,
    /// Optional maximum $d$-spacing (`nm`) to search (excludes near-DC low spatial frequencies).
    #[serde(default)]
    pub max_d_spacing_nm: Option<f64>,
    /// Maximum number of Bragg lattice peaks to report.
    #[serde(default = "default_max_fft_peaks")]
    pub max_peaks: usize,
    /// Minimum local-background SNR for accepting a radial diffraction peak.
    #[serde(default = "default_fft_min_snr")]
    pub min_peak_snr: f64,
    /// Optional number of azimuthal radial bins (defaults to `min(width, height) / 2`).
    #[serde(default)]
    pub radial_bins: Option<usize>,
}

impl Default for FftDSpacingParams {
    fn default() -> Self {
        Self {
            nm_per_px: default_hrtem_nm_per_px(),
            apply_hann_window: true,
            min_d_spacing_nm: None,
            max_d_spacing_nm: None,
            max_peaks: default_max_fft_peaks(),
            min_peak_snr: default_fft_min_snr(),
            radial_bins: None,
        }
    }
}

/// Single azimuthal radial profile bin of the 2D FFT power spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialProfileBin {
    pub spatial_freq_inv_nm: f64,
    pub d_spacing_nm: Option<f64>,
    pub mean_power: f64,
    pub max_power: f64,
    pub pixel_count: usize,
}

/// Detected crystallographic Bragg reflection / powder ring lattice $d$-spacing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatticePeak {
    pub spatial_freq_inv_nm: f64,
    pub d_spacing_nm: f64,
    pub d_spacing_angstrom: f64,
    pub radial_power: f64,
    pub snr: f64,
    pub orientation_deg: f64,
}

/// Complete 2D FFT crystallographic $d$-spacing analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FftDSpacingReport {
    pub width: usize,
    pub height: usize,
    pub nm_per_px: f64,
    pub nyquist_inv_nm: f64,
    pub primary_d_spacing_nm: Option<f64>,
    pub primary_d_spacing_angstrom: Option<f64>,
    pub peaks: Vec<LatticePeak>,
    pub radial_profile: Vec<RadialProfileBin>,
    pub power_spectrum_log: Vec<f32>,
    pub report_sha256: String,
}

/// Compute a 2D Hann-windowed pure-Rust `libm` FFT power spectrum, azimuthal radial profile
/// vs spatial frequency ($1/\text{nm}$), and sub-bin peak detection returning exact
/// crystallographic lattice $d$-spacing in `nm` and `Å`.
pub fn analyze_fft_d_spacing(
    image: &[f32],
    width: usize,
    height: usize,
    params: &FftDSpacingParams,
) -> EngineResult<FftDSpacingReport> {
    let n = validate_2d_dims(width, height, image.len())?;
    if width < 8 || height < 8 {
        return Err(EngineError::InvalidInput(format!(
            "FFT d-spacing requires at least 8x8 image (got {width}x{height})"
        )));
    }
    if !params.nm_per_px.is_finite() || params.nm_per_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "nm_per_px must be finite and > 0".into(),
        ));
    }
    if !params.min_peak_snr.is_finite() || params.min_peak_snr <= 0.0 {
        return Err(EngineError::InvalidInput(
            "min_peak_snr must be finite and > 0".into(),
        ));
    }

    let nm = params.nm_per_px;
    let nyquist = 0.5 / nm;

    // Mean subtraction over finite pixels
    let mut sum = NeumaierSum::new();
    let mut finite_cnt = 0usize;
    for &v in image {
        let x = f64::from(v);
        if x.is_finite() {
            sum.add(x);
            finite_cnt += 1;
        }
    }
    let mean = if finite_cnt > 0 {
        sum.total() / (finite_cnt as f64)
    } else {
        0.0
    };

    // Apply 2D Hann window
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    let mut ac_energy = NeumaierSum::new();
    let wx: Vec<f64> = (0..width)
        .map(|x| {
            if params.apply_hann_window && width > 1 {
                0.5 * (1.0 - det_cos(TAU * (x as f64) / ((width - 1) as f64)))
            } else {
                1.0
            }
        })
        .collect();
    let wy: Vec<f64> = (0..height)
        .map(|y| {
            if params.apply_hann_window && height > 1 {
                0.5 * (1.0 - det_cos(TAU * (y as f64) / ((height - 1) as f64)))
            } else {
                1.0
            }
        })
        .collect();

    for (y, &wy_y) in wy.iter().enumerate() {
        let row = y * width;
        for (x, &wx_x) in wx.iter().enumerate() {
            let v = f64::from(image[row + x]);
            let centered = if v.is_finite() { v - mean } else { 0.0 };
            let windowed = centered * wx_x * wy_y;
            re[row + x] = windowed;
            ac_energy.add(windowed * windowed);
        }
    }

    let num_bins = params
        .radial_bins
        .unwrap_or_else(|| width.min(height) / 2)
        .clamp(8, 2048);
    let df = nyquist / (num_bins as f64);

    // Constant / empty image fast exit
    if ac_energy.total() <= 1e-24 {
        let radial_profile: Vec<RadialProfileBin> = (0..num_bins)
            .map(|b| {
                let f = ((b as f64) + 0.5) * df;
                RadialProfileBin {
                    spatial_freq_inv_nm: f,
                    d_spacing_nm: if f > 1e-12 { Some(1.0 / f) } else { None },
                    mean_power: 0.0,
                    max_power: 0.0,
                    pixel_count: 0,
                }
            })
            .collect();
        let power_spectrum_log = vec![0.0_f32; n];
        let mut db = DigestBuilder::new();
        db.push_usize(width);
        db.push_usize(height);
        db.push_f64(nm);
        db.push_usize(0);
        return Ok(FftDSpacingReport {
            width,
            height,
            nm_per_px: nm,
            nyquist_inv_nm: nyquist,
            primary_d_spacing_nm: None,
            primary_d_spacing_angstrom: None,
            peaks: Vec::new(),
            radial_profile,
            power_spectrum_log,
            report_sha256: db.finish(),
        });
    }

    fft_2d(&mut re, &mut im, width, height, false)?;

    // Build power spectrum, fftshifted log10 visualization, and azimuthal radial bins
    let mut power = vec![0.0_f64; n];
    let mut power_spectrum_log = vec![0.0_f32; n];
    let mut bin_sum = vec![NeumaierSum::new(); num_bins];
    let mut bin_max = vec![0.0_f64; num_bins];
    let mut bin_cnt = vec![0usize; num_bins];

    let inv_w_nm = 1.0 / ((width as f64) * nm);
    let inv_h_nm = 1.0 / ((height as f64) * nm);
    let half_w = width / 2;
    let half_h = height / 2;

    for ky in 0..height {
        let fy_idx = if ky <= half_h {
            ky as f64
        } else {
            (ky as f64) - (height as f64)
        };
        let fy = fy_idx * inv_h_nm;
        let shift_y = (ky + half_h) % height;
        let row = ky * width;
        let shift_row = shift_y * width;

        for kx in 0..width {
            let fx_idx = if kx <= half_w {
                kx as f64
            } else {
                (kx as f64) - (width as f64)
            };
            let fx = fx_idx * inv_w_nm;
            let idx = row + kx;
            let p = re[idx] * re[idx] + im[idx] * im[idx];
            power[idx] = p;

            let shift_x = (kx + half_w) % width;
            power_spectrum_log[shift_row + shift_x] = det_log10(1.0 + p) as f32;

            let fr = det_hypot(fx, fy);
            if fr < nyquist {
                let b = (det_floor(fr / df) as usize).min(num_bins - 1);
                bin_sum[b].add(p);
                if p > bin_max[b] {
                    bin_max[b] = p;
                }
                bin_cnt[b] += 1;
            }
        }
    }

    let mut radial_profile = Vec::with_capacity(num_bins);
    let mut mean_powers = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        let f_center = ((b as f64) + 0.5) * df;
        let mp = if bin_cnt[b] > 0 {
            bin_sum[b].total() / (bin_cnt[b] as f64)
        } else {
            0.0
        };
        mean_powers.push(mp);
        radial_profile.push(RadialProfileBin {
            spatial_freq_inv_nm: f_center,
            d_spacing_nm: if f_center > 1e-12 {
                Some(1.0 / f_center)
            } else {
                None
            },
            mean_power: mp,
            max_power: bin_max[b],
            pixel_count: bin_cnt[b],
        });
    }

    // Frequency search window (excluding DC lobe)
    let min_dc_freq = 3.0 * inv_w_nm.max(inv_h_nm);
    let f_min = match params.max_d_spacing_nm {
        Some(max_d) if max_d.is_finite() && max_d > 0.0 => (1.0 / max_d).max(min_dc_freq),
        _ => min_dc_freq,
    };
    let f_max = match params.min_d_spacing_nm {
        Some(min_d) if min_d.is_finite() && min_d > 0.0 => (1.0 / min_d).min(nyquist * 0.98),
        _ => nyquist * 0.98,
    };

    let b_start = (det_ceil(f_min / df) as usize).clamp(2, num_bins.saturating_sub(2));
    let b_end = (det_floor(f_max / df) as usize).clamp(b_start, num_bins.saturating_sub(1));

    // Candidate local maxima in azimuthal radial profile
    let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
    for b in b_start..b_end {
        if bin_cnt[b] == 0 {
            continue;
        }
        let val = mean_powers[b];
        if val <= 0.0 {
            continue;
        }
        if val >= mean_powers[b - 1] && val > mean_powers[b + 1] {
            // Local background from surrounding radial bins excluding Hann sidelobe (±2 bins)
            let mut bg_samples = Vec::new();
            let lo = b.saturating_sub(10).max(b_start.saturating_sub(1));
            let hi = (b + 10).min(num_bins - 1);
            for j in lo..=hi {
                if j.abs_diff(b) >= 3 && bin_cnt[j] > 0 {
                    bg_samples.push(mean_powers[j]);
                }
            }
            let bg_med = median_f64(&bg_samples).unwrap_or(0.0);
            let bg_mad = mad_sigma_f64(&bg_samples).unwrap_or(0.0);
            let noise_scale = bg_mad.max(0.15 * bg_med).max(1e-18);
            let snr = (val - bg_med) / noise_scale;
            if snr >= params.min_peak_snr && val > bg_med * 1.5 {
                candidates.push((b, snr, val));
            }
        }
    }

    // Sort by descending power * SNR relevance (deterministic tie-break by bin index)
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    // Non-maximum suppression (minimum 3 bins separation) and sub-bin 2D annulus refinement
    let mut selected_bins: Vec<(usize, f64, f64)> = Vec::new();
    for cand in candidates {
        if selected_bins
            .iter()
            .all(|&(sb, _, _)| sb.abs_diff(cand.0) >= 3)
        {
            selected_bins.push(cand);
            if selected_bins.len() >= params.max_peaks.max(1) {
                break;
            }
        }
    }

    let mut peaks = Vec::with_capacity(selected_bins.len());
    for (b, snr, radial_power) in selected_bins {
        let f_rough = ((b as f64) + 0.5) * df;
        let ann_lo = (f_rough - 1.75 * df).max(f_min * 0.5);
        let ann_hi = (f_rough + 1.75 * df).min(nyquist);

        // Find max power in this radial annulus to isolate Bragg spots / powder ring above noise
        let mut ann_max_p = 0.0_f64;
        let mut best_fx = 1.0_f64;
        let mut best_fy = 0.0_f64;
        for ky in 0..height {
            let fy_idx = if ky <= half_h {
                ky as f64
            } else {
                (ky as f64) - (height as f64)
            };
            let fy = fy_idx * inv_h_nm;
            if det_fabs(fy) > ann_hi {
                continue;
            }
            let row = ky * width;
            for kx in 0..width {
                let fx_idx = if kx <= half_w {
                    kx as f64
                } else {
                    (kx as f64) - (width as f64)
                };
                let fx = fx_idx * inv_w_nm;
                let fr = det_hypot(fx, fy);
                if fr >= ann_lo && fr <= ann_hi {
                    let p = power[row + kx];
                    if p > ann_max_p {
                        ann_max_p = p;
                        best_fx = fx;
                        best_fy = fy;
                    }
                }
            }
        }

        // Power-weighted radial frequency centroid over pixels >= 20% of annulus peak
        let p_gate = 0.20 * ann_max_p;
        let mut w_sum = NeumaierSum::new();
        let mut wf_sum = NeumaierSum::new();
        for ky in 0..height {
            let fy_idx = if ky <= half_h {
                ky as f64
            } else {
                (ky as f64) - (height as f64)
            };
            let fy = fy_idx * inv_h_nm;
            if det_fabs(fy) > ann_hi {
                continue;
            }
            let row = ky * width;
            for kx in 0..width {
                let fx_idx = if kx <= half_w {
                    kx as f64
                } else {
                    (kx as f64) - (width as f64)
                };
                let fx = fx_idx * inv_w_nm;
                let fr = det_hypot(fx, fy);
                if fr >= ann_lo && fr <= ann_hi {
                    let p = power[row + kx];
                    if p >= p_gate {
                        let w = p - p_gate;
                        w_sum.add(w);
                        wf_sum.add(w * fr);
                    }
                }
            }
        }

        let refined_freq = if w_sum.total() > 1e-24 {
            wf_sum.total() / w_sum.total()
        } else {
            f_rough
        };
        let d_nm = if refined_freq > 1e-12 {
            1.0 / refined_freq
        } else {
            0.0
        };
        let mut orient = det_atan2(best_fy, best_fx) * (180.0 / PI);
        if orient < 0.0 {
            orient += 180.0;
        }
        if orient >= 180.0 {
            orient -= 180.0;
        }

        peaks.push(LatticePeak {
            spatial_freq_inv_nm: refined_freq,
            d_spacing_nm: d_nm,
            d_spacing_angstrom: d_nm * 10.0,
            radial_power,
            snr,
            orientation_deg: orient,
        });
    }

    let primary_d_spacing_nm = peaks.first().map(|p| p.d_spacing_nm);
    let primary_d_spacing_angstrom = peaks.first().map(|p| p.d_spacing_angstrom);

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(nm);
    db.push_usize(peaks.len());
    for pk in &peaks {
        db.push_f64(pk.spatial_freq_inv_nm);
        db.push_f64(pk.d_spacing_nm);
        db.push_f64(pk.snr);
        db.push_f64(pk.orientation_deg);
    }
    let report_sha256 = db.finish();

    Ok(FftDSpacingReport {
        width,
        height,
        nm_per_px: nm,
        nyquist_inv_nm: nyquist,
        primary_d_spacing_nm,
        primary_d_spacing_angstrom,
        peaks,
        radial_profile,
        power_spectrum_log,
        report_sha256,
    })
}
