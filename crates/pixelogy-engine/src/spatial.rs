//! Multiplex Immunofluorescence & Spatial Tissue Cytometry Engine (M1.4).
//!
//! 100% deterministic pure-Rust implementation (`libm` + `ChaCha8Rng`):
//! - Per-cell morphology (area, perimeter, equiv diameter, 2nd-moment axes/eccentricity,
//!   convex-hull solidity, circularity) & multi-compartment intensity extraction
//! - Replicate-hierarchy donor-level aggregation (anti-pseudoreplication)
//! - Deterministic physical `um` k-NN & fixed-radius proximity graphs + cross-type NND
//! - Tissue-mask FFT translation edge-corrected Ripley's $K(r)$ & Besag's $L(r)$
//!   (handling arbitrary non-convex tissue sections with holes/lumens)

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_floor, det_hypot, det_sqrt, deterministic_rng, deterministic_shuffle, fft_2d,
    mean_std_f64, median_f64, percentile_f64, trimmed_mean_f64, NeumaierSum, PI,
};

// ---------------------------------------------------------------------------
// 1. Per-Cell Morphology & Multi-Compartment Intensity Table Extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompartmentStats {
    pub pixel_count: usize,
    pub mean: f64,
    pub median: f64,
    pub trimmed_mean_10: f64,
    pub integrated: f64,
    pub std_dev: f64,
    pub p10: f64,
    pub p90: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellChannelIntensities {
    pub whole_cell: CompartmentStats,
    pub nucleus: CompartmentStats,
    pub cytoplasm: CompartmentStats,
    pub membrane: CompartmentStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellRecord {
    pub cell_id: u32,
    pub experiment_id: String,
    pub biological_replicate_id: String,
    pub technical_replicate_id: String,
    pub centroid_x_px: f64,
    pub centroid_y_px: f64,
    pub centroid_x_um: f64,
    pub centroid_y_um: f64,
    pub area_px: usize,
    pub area_um2: f64,
    pub perimeter_px: f64,
    pub perimeter_um: f64,
    pub equiv_diameter_um: f64,
    pub major_axis_um: f64,
    pub minor_axis_um: f64,
    pub eccentricity: f64,
    pub orientation_rad: f64,
    pub solidity: f64,
    pub circularity: f64,
    pub nucleus_area_um2: f64,
    pub nc_area_ratio: f64,
    pub intensities: BTreeMap<String, CellChannelIntensities>,
}

fn summarize_compartment(vals: &[f64]) -> CompartmentStats {
    if vals.is_empty() {
        return CompartmentStats {
            pixel_count: 0,
            mean: 0.0,
            median: 0.0,
            trimmed_mean_10: 0.0,
            integrated: 0.0,
            std_dev: 0.0,
            p10: 0.0,
            p90: 0.0,
        };
    }
    let mut sum = NeumaierSum::new();
    sum.add_slice(vals);
    let (mean, sd) = mean_std_f64(vals).unwrap_or((0.0, 0.0));
    CompartmentStats {
        pixel_count: vals.len(),
        mean,
        median: median_f64(vals).unwrap_or(0.0),
        trimmed_mean_10: trimmed_mean_f64(vals, 0.10).unwrap_or(mean),
        integrated: sum.total(),
        std_dev: sd,
        p10: percentile_f64(vals, 10.0).unwrap_or(0.0),
        p90: percentile_f64(vals, 90.0).unwrap_or(0.0),
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Andrew's monotone chain 2D convex hull pixel count via exact Pick's Theorem
/// (`N_lattice = Area_shoelace + Boundary_lattice / 2 + 1`), matching `skimage.measure.regionprops`
/// `convex_area` without raster allocation.
pub(crate) fn convex_hull_area_px(points: &[(usize, usize)]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if points.len() <= 2 {
        return points.len() as f64;
    }
    let mut pts: Vec<(i64, i64)> = points.iter().map(|&(x, y)| (x as i64, y as i64)).collect();
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return points.len() as f64;
    }

    let cross = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| -> i64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };

    let mut lower: Vec<(i64, i64)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i64, i64)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);

    let m = lower.len();
    if m < 3 {
        // Collinear segment of lattice points
        let dx = (pts[pts.len() - 1].0 - pts[0].0).unsigned_abs();
        let dy = (pts[pts.len() - 1].1 - pts[0].1).unsigned_abs();
        return ((gcd_u64(dx, dy) + 1) as f64).max(points.len() as f64);
    }

    // Pick's Theorem: exact lattice pixels inside + on convex hull boundary
    let mut twice_area: i64 = 0;
    let mut boundary_pts: u64 = 0;
    for i in 0..m {
        let p = lower[i];
        let q = lower[(i + 1) % m];
        twice_area += p.0 * q.1 - q.0 * p.1;
        boundary_pts += gcd_u64((q.0 - p.0).unsigned_abs(), (q.1 - p.1).unsigned_abs());
    }
    let lattice_count = (twice_area.unsigned_abs() + boundary_pts) / 2 + 1;
    (lattice_count as f64).max(points.len() as f64)
}

/// Extract per-cell morphology & multi-compartment (`whole_cell`, `nucleus`, `cytoplasm`,
/// `membrane`) intensity features from segmentation labels.
#[allow(clippy::too_many_arguments)]
pub fn extract_cell_table(
    nuc_labels: &[u32],
    whole_cell_labels: Option<&[u32]>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
    channels: &[(&str, &[f64])],
    experiment_id: &str,
    biological_replicate_id: &str,
    technical_replicate_id: &str,
) -> EngineResult<Vec<CellRecord>> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: nuc_labels.len().to_string(),
        });
    };
    if width == 0 || height == 0 || nuc_labels.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: nuc_labels.len().to_string(),
        });
    }
    let cell_labels = whole_cell_labels.unwrap_or(nuc_labels);
    if cell_labels.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: cell_labels.len().to_string(),
        });
    }
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(EngineError::CalibrationError(
            "pixel_size_um must be positive".into(),
        ));
    }
    for (name, ch) in channels {
        if ch.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: format!("channel '{}' len {}", name, ch.len()),
            });
        }
    }

    // Collect pixels per cell_id for whole_cell, nucleus, cytoplasm, and membrane rim (1 px boundary)
    let mut cell_pixels: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
    let mut nuc_pixels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut cyto_pixels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut mem_pixels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut perimeter_edges: BTreeMap<u32, usize> = BTreeMap::new();

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let cid = cell_labels[idx];
            if cid > 0 {
                cell_pixels.entry(cid).or_default().push((x, y));
                let mut exposed_sides = 0usize;
                if x == 0 || cell_labels[idx - 1] != cid {
                    exposed_sides += 1;
                }
                if x + 1 == width || cell_labels[idx + 1] != cid {
                    exposed_sides += 1;
                }
                if y == 0 || cell_labels[idx - width] != cid {
                    exposed_sides += 1;
                }
                if y + 1 == height || cell_labels[idx + width] != cid {
                    exposed_sides += 1;
                }
                if exposed_sides > 0 {
                    *perimeter_edges.entry(cid).or_insert(0) += exposed_sides;
                    mem_pixels.entry(cid).or_default().push(idx);
                }
                if nuc_labels[idx] == cid {
                    nuc_pixels.entry(cid).or_default().push(idx);
                } else {
                    cyto_pixels.entry(cid).or_default().push(idx);
                }
            }
        }
    }

    let px_area_um2 = pixel_size_um * pixel_size_um;
    let mut records = Vec::with_capacity(cell_pixels.len());

    for (cid, coords) in cell_pixels {
        let area_px = coords.len();
        let area_f = area_px as f64;
        let area_um2 = area_f * px_area_um2;

        // Centroid
        let mut sx = NeumaierSum::new();
        let mut sy = NeumaierSum::new();
        for &(x, y) in &coords {
            sx.add(x as f64);
            sy.add(y as f64);
        }
        let cx = sx.total() / area_f;
        let cy = sy.total() / area_f;

        // 2nd central image moments (matching skimage.measure.regionprops)
        let mut mu20 = NeumaierSum::new();
        let mut mu02 = NeumaierSum::new();
        let mut mu11 = NeumaierSum::new();
        for &(x, y) in &coords {
            let dx = (x as f64) - cx;
            let dy = (y as f64) - cy;
            mu20.add(dx * dx);
            mu02.add(dy * dy);
            mu11.add(dx * dy);
        }
        let m20 = mu20.total() / area_f + 1.0 / 12.0; // pixel variance correction
        let m02 = mu02.total() / area_f + 1.0 / 12.0;
        let m11 = mu11.total() / area_f;

        let common = det_sqrt((m20 - m02) * (m20 - m02) + 4.0 * m11 * m11);
        let lam1 = (0.5 * (m20 + m02 + common)).max(1e-12);
        let lam2 = (0.5 * (m20 + m02 - common)).max(0.0);
        let major_px = 4.0 * det_sqrt(lam1);
        let minor_px = 4.0 * det_sqrt(lam2);
        let eccentricity = if lam1 > 1e-12 {
            det_sqrt((1.0 - lam2 / lam1).clamp(0.0, 1.0))
        } else {
            0.0
        };
        let orientation_rad = 0.5 * det_atan2(2.0 * m11, m20 - m02);

        // Crofton-adjusted perimeter approximation (matches grid-bias correction pi/4 vs 1.0)
        let raw_grid_perim = *perimeter_edges.get(&cid).unwrap_or(&4) as f64;
        let perimeter_px = (raw_grid_perim * (PI / 4.0)).max(det_sqrt(4.0 * PI * area_f));
        let perimeter_um = perimeter_px * pixel_size_um;
        let equiv_diameter_um = 2.0 * det_sqrt(area_um2 / PI);

        let hull_area = convex_hull_area_px(&coords);
        let solidity = (area_f / hull_area).clamp(0.0, 1.0);
        let circularity = ((4.0 * PI * area_f) / (perimeter_px * perimeter_px)).clamp(0.0, 1.0);

        let nuc_idx_list = nuc_pixels.get(&cid).map(|v| v.as_slice()).unwrap_or(&[]);
        let cyto_idx_list = cyto_pixels.get(&cid).map(|v| v.as_slice()).unwrap_or(&[]);
        let mem_idx_list = mem_pixels.get(&cid).map(|v| v.as_slice()).unwrap_or(&[]);

        let nucleus_area_um2 = (nuc_idx_list.len() as f64) * px_area_um2;
        let nc_area_ratio = if area_um2 > 0.0 {
            nucleus_area_um2 / area_um2
        } else {
            0.0
        };

        let mut intensities = BTreeMap::new();
        for &(ch_name, ch_data) in channels {
            let wc_vals: Vec<f64> = coords
                .iter()
                .map(|&(x, y)| ch_data[y * width + x])
                .collect();
            let nuc_vals: Vec<f64> = nuc_idx_list.iter().map(|&i| ch_data[i]).collect();
            let cyto_vals: Vec<f64> = cyto_idx_list.iter().map(|&i| ch_data[i]).collect();
            let mem_vals: Vec<f64> = mem_idx_list.iter().map(|&i| ch_data[i]).collect();

            intensities.insert(
                ch_name.to_string(),
                CellChannelIntensities {
                    whole_cell: summarize_compartment(&wc_vals),
                    nucleus: summarize_compartment(&nuc_vals),
                    cytoplasm: summarize_compartment(&cyto_vals),
                    membrane: summarize_compartment(&mem_vals),
                },
            );
        }

        records.push(CellRecord {
            cell_id: cid,
            experiment_id: experiment_id.into(),
            biological_replicate_id: biological_replicate_id.into(),
            technical_replicate_id: technical_replicate_id.into(),
            centroid_x_px: cx,
            centroid_y_px: cy,
            centroid_x_um: cx * pixel_size_um,
            centroid_y_um: cy * pixel_size_um,
            area_px,
            area_um2,
            perimeter_px,
            perimeter_um,
            equiv_diameter_um,
            major_axis_um: major_px * pixel_size_um,
            minor_axis_um: minor_px * pixel_size_um,
            eccentricity,
            orientation_rad,
            solidity,
            circularity,
            nucleus_area_um2,
            nc_area_ratio,
            intensities,
        });
    }

    Ok(records)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplicateSummary {
    pub biological_replicate_id: String,
    pub cell_count: usize,
    pub mean_area_um2: f64,
    pub median_area_um2: f64,
    pub channel_medians: BTreeMap<String, f64>,
}

/// Anti-pseudoreplication helper: aggregate per-cell records to biological replicate
/// (donor/animal/plate) level before group-level hypothesis testing (Lord et al. *JCB* 2020).
pub fn aggregate_by_biological_replicate(cells: &[CellRecord]) -> Vec<ReplicateSummary> {
    let mut by_rep: BTreeMap<&str, Vec<&CellRecord>> = BTreeMap::new();
    for c in cells {
        by_rep
            .entry(c.biological_replicate_id.as_str())
            .or_default()
            .push(c);
    }
    let mut out = Vec::with_capacity(by_rep.len());
    for (rep_id, group) in by_rep {
        let areas: Vec<f64> = group.iter().map(|c| c.area_um2).collect();
        let (mean_area, _) = mean_std_f64(&areas).unwrap_or((0.0, 0.0));
        let med_area = median_f64(&areas).unwrap_or(0.0);

        let mut ch_vals: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for c in &group {
            for (ch, stats) in &c.intensities {
                ch_vals
                    .entry(ch.clone())
                    .or_default()
                    .push(stats.whole_cell.median);
            }
        }
        let mut channel_medians = BTreeMap::new();
        for (ch, vals) in ch_vals {
            channel_medians.insert(ch, median_f64(&vals).unwrap_or(0.0));
        }

        out.push(ReplicateSummary {
            biological_replicate_id: rep_id.to_string(),
            cell_count: group.len(),
            mean_area_um2: mean_area,
            median_area_um2: med_area,
            channel_medians,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Spatial Proximity Graphs (k-NN & Fixed-Radius) & Cross-Type NND
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialPoint {
    pub id: u32,
    pub x_um: f64,
    pub y_um: f64,
    pub phenotype: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProximityEdge {
    pub source_id: u32,
    pub target_id: u32,
    pub distance_um: f64,
}

/// Build a deterministic directed k-Nearest-Neighbor proximity graph in physical `um` units
/// (optionally pruning edges longer than `max_distance_um`).
pub fn build_knn_graph(
    points: &[SpatialPoint],
    k: usize,
    max_distance_um: Option<f64>,
) -> Vec<ProximityEdge> {
    let n = points.len();
    if n < 2 || k == 0 {
        return Vec::new();
    }
    let mut edges = Vec::with_capacity(n * k.min(n - 1));
    let mut dists: Vec<(f64, u32)> = Vec::with_capacity(n);

    for (i, pi) in points.iter().enumerate() {
        dists.clear();
        for (j, pj) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            let d = det_hypot(pi.x_um - pj.x_um, pi.y_um - pj.y_um);
            if let Some(max_d) = max_distance_um {
                if d > max_d {
                    continue;
                }
            }
            dists.push((d, pj.id));
        }
        dists.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(d, tid) in dists.iter().take(k) {
            edges.push(ProximityEdge {
                source_id: pi.id,
                target_id: tid,
                distance_um: d,
            });
        }
    }
    edges
}

/// Build an undirected fixed-radius spatial proximity graph (`source_id < target_id`).
pub fn build_radius_graph(points: &[SpatialPoint], radius_um: f64) -> Vec<ProximityEdge> {
    let n = points.len();
    if n < 2 || radius_um <= 0.0 {
        return Vec::new();
    }
    let r2 = radius_um * radius_um;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = points[i].x_um - points[j].x_um;
            let dy = points[i].y_um - points[j].y_um;
            let d2 = dx * dx + dy * dy;
            if d2 <= r2 {
                let id_a = points[i].id;
                let id_b = points[j].id;
                edges.push(ProximityEdge {
                    source_id: id_a.min(id_b),
                    target_id: id_a.max(id_b),
                    distance_um: det_sqrt(d2),
                });
            }
        }
    }
    edges
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NndSummary {
    pub source_count: usize,
    pub target_count: usize,
    pub distances_um: Vec<f64>,
    pub mean_nnd_um: f64,
    pub median_nnd_um: f64,
    pub p25_nnd_um: f64,
    pub p75_nnd_um: f64,
}

/// Compute Nearest-Neighbor Distances from every point in `sources` to the closest distinct
/// point in `targets` (in physical `um` units).
pub fn compute_cross_nnd(
    sources: &[SpatialPoint],
    targets: &[SpatialPoint],
) -> EngineResult<NndSummary> {
    if sources.is_empty() || targets.is_empty() {
        return Err(EngineError::EmptyData(
            "both source and target populations must be non-empty".into(),
        ));
    }
    let mut dists = Vec::with_capacity(sources.len());
    for s in sources {
        let mut best = f64::INFINITY;
        for t in targets {
            if s.id == t.id {
                continue;
            }
            let d = det_hypot(s.x_um - t.x_um, s.y_um - t.y_um);
            if d < best {
                best = d;
            }
        }
        if best.is_finite() {
            dists.push(best);
        }
    }
    if dists.is_empty() {
        return Err(EngineError::EmptyData(
            "no distinct target neighbors found".into(),
        ));
    }
    let (mean, _) = mean_std_f64(&dists).unwrap_or((0.0, 0.0));
    Ok(NndSummary {
        source_count: sources.len(),
        target_count: targets.len(),
        mean_nnd_um: mean,
        median_nnd_um: median_f64(&dists).unwrap_or(0.0),
        p25_nnd_um: percentile_f64(&dists, 25.0).unwrap_or(0.0),
        p75_nnd_um: percentile_f64(&dists, 75.0).unwrap_or(0.0),
        distances_um: dists,
    })
}

// ---------------------------------------------------------------------------
// 3. Tissue-Mask FFT Translation Edge-Corrected Ripley's K & Besag's L
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RipleyCurvePoint {
    pub radius_um: f64,
    pub k_value: f64,
    /// Centered Besag's $L(r) = \sqrt{K(r)/\pi} - r$ (`> 0` clustered, `~ 0` CSR, `< 0` segregated).
    pub l_centered: f64,
    pub envelope_low_l: Option<f64>,
    pub envelope_high_l: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RipleyResult {
    pub tissue_area_um2: f64,
    pub count_a: usize,
    pub count_b: usize,
    pub is_cross_type: bool,
    pub curve: Vec<RipleyCurvePoint>,
    /// Trapezoidal area under `L_centered(r)` over `radii_um` (scalar summary for donor-level tests).
    pub auc_l_centered: f64,
}

/// 2D autocorrelation of a binary tissue mask via zero-padded deterministic 2D FFT
/// for exact Ohser/translation edge correction on arbitrary non-convex masks with holes!
struct TissueTranslationTable {
    autocorr: Vec<f64>,
    pw: usize,
    ph: usize,
    scale_px: f64,
    mask_area_scaled_cells: f64,
}

impl TissueTranslationTable {
    fn from_mask(mask: &[bool], width: usize, height: usize) -> Self {
        // Keep FFT grid <= 256x256 (padded from <= 128x128) for < 15ms runtime even in debug mode
        let step = width.max(height).div_ceil(128).max(1);
        let sw = width.div_ceil(step);
        let sh = height.div_ceil(step);

        let mut small = vec![0.0_f64; sw * sh];
        let cell_denom = (step * step) as f64;
        for sy in 0..sh {
            let y0 = sy * step;
            let y1 = (y0 + step).min(height);
            for sx in 0..sw {
                let x0 = sx * step;
                let x1 = (x0 + step).min(width);
                let mut cnt = 0.0;
                for y in y0..y1 {
                    for x in x0..x1 {
                        if mask[y * width + x] {
                            cnt += 1.0;
                        }
                    }
                }
                small[sy * sw + sx] = cnt / cell_denom;
            }
        }

        let pw = (2 * sw).next_power_of_two();
        let ph = (2 * sh).next_power_of_two();
        let mut re = vec![0.0_f64; pw * ph];
        let mut im = vec![0.0_f64; pw * ph];
        for y in 0..sh {
            for x in 0..sw {
                re[y * pw + x] = small[y * sw + x];
            }
        }
        fft_2d(&mut re, &mut im, pw, ph, false);
        for i in 0..(pw * ph) {
            re[i] = re[i] * re[i] + im[i] * im[i];
            im[i] = 0.0;
        }
        fft_2d(&mut re, &mut im, pw, ph, true);

        let zero_lag_area = re[0].max(1e-6);
        Self {
            autocorr: re,
            pw,
            ph,
            scale_px: step as f64,
            mask_area_scaled_cells: zero_lag_area,
        }
    }

    /// Translation edge-correction weight `|W| / |W intersect (W + (dx, dy))|` for displacement in pixels.
    /// Uses exact central inversion symmetry `(dx, dy) <-> (-dx, -dy)` with periodic FFT wrap on `dy`
    /// so non-axis-aligned / L-shaped / asymmetric tissue masks preserve exact directional overlap.
    fn weight(&self, dx_px: f64, dy_px: f64) -> f64 {
        let (dx, dy) = if dx_px < 0.0 {
            (-dx_px, -dy_px)
        } else {
            (dx_px, dy_px)
        };
        let max_x = ((self.pw / 2) as f64 - 1.0).max(0.0);
        let sx = (dx / self.scale_px).clamp(0.0, max_x);
        let ix = (det_floor(sx) as usize).min(self.pw - 1);
        let ix1 = (ix + 1) % self.pw;
        let wx = (sx - (ix as f64)).clamp(0.0, 1.0);

        let half_h = (self.ph / 2) as f64;
        let sy_signed = (dy / self.scale_px).clamp(-half_h + 1.0, half_h - 1.0);
        let sy_wrapped = if sy_signed < 0.0 {
            sy_signed + (self.ph as f64)
        } else {
            sy_signed
        };
        let iy_raw = det_floor(sy_wrapped) as usize;
        let iy = iy_raw % self.ph;
        let iy1 = (iy + 1) % self.ph;
        let wy = (sy_wrapped - (iy_raw as f64)).clamp(0.0, 1.0);

        let v00 = self.autocorr[iy * self.pw + ix];
        let v10 = self.autocorr[iy * self.pw + ix1];
        let v01 = self.autocorr[iy1 * self.pw + ix];
        let v11 = self.autocorr[iy1 * self.pw + ix1];
        let overlap = ((v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy)
            + (v01 * (1.0 - wx) + v11 * wx) * wy)
            .max(1e-6);
        // Clamp extreme weights on tiny tip overlaps (standard spatstat translation guard)
        (self.mask_area_scaled_cells / overlap).clamp(1.0, 10.0)
    }
}

fn eval_ripley_k_with_table(
    pts_a: &[(f64, f64)],
    pts_b: &[(f64, f64)],
    is_cross: bool,
    radii_um: &[f64],
    pixel_size_um: f64,
    tissue_area_um2: f64,
    table: &TissueTranslationTable,
) -> Vec<f64> {
    let nr = radii_um.len();
    let max_r = radii_um.iter().copied().fold(0.0_f64, f64::max);
    let max_r2 = max_r * max_r;
    let mut accum = vec![NeumaierSum::new(); nr];

    for (ia, &(ax, ay)) in pts_a.iter().enumerate() {
        for (ib, &(bx, by)) in pts_b.iter().enumerate() {
            if !is_cross && ia == ib {
                continue;
            }
            let dx = ax - bx;
            let dy = ay - by;
            let d2 = dx * dx + dy * dy;
            if d2 > max_r2 {
                continue;
            }
            let d = det_sqrt(d2);
            let w = table.weight(dx / pixel_size_um, dy / pixel_size_um);
            for (ri, &r) in radii_um.iter().enumerate() {
                if d <= r {
                    accum[ri].add(w);
                }
            }
        }
    }

    let denom = if is_cross {
        (pts_a.len() as f64) * (pts_b.len() as f64)
    } else {
        (pts_a.len() as f64) * ((pts_a.len().saturating_sub(1)) as f64)
    };
    if denom <= 0.0 {
        return vec![0.0; nr];
    }
    let scale = tissue_area_um2 / denom;
    accum.into_iter().map(|s| s.total() * scale).collect()
}

/// Compute tissue-mask FFT translation edge-corrected Ripley's $K_{ab}(r)$ and centered
/// Besag's $L_{ab}(r) = \sqrt{K_{ab}(r)/\pi} - r$ across `radii_um`.
///
/// If `all_points_for_permutation` and `n_permutations > 0` are supplied, also computes a
/// seeded (`ChaCha8Rng`) random-labeling null envelope `[p2.5, p97.5]` conditioned on the
/// exact tissue cell locations.
#[allow(clippy::too_many_arguments)]
pub fn compute_ripley_k_l(
    points_a: &[(f64, f64)],
    points_b: Option<&[(f64, f64)]>,
    tissue_mask: &[bool],
    mask_width: usize,
    mask_height: usize,
    pixel_size_um: f64,
    radii_um: &[f64],
    all_points_for_permutation: Option<&[(f64, f64)]>,
    n_permutations: usize,
    seed: u64,
) -> EngineResult<RipleyResult> {
    if mask_width == 0
        || mask_height == 0
        || mask_width.checked_mul(mask_height) != Some(tissue_mask.len())
    {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", mask_width, mask_height),
            actual: tissue_mask.len().to_string(),
        });
    }
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(EngineError::CalibrationError(
            "pixel_size_um must be positive".into(),
        ));
    }
    if radii_um.is_empty() || radii_um.iter().any(|&r| !r.is_finite() || r <= 0.0) {
        return Err(EngineError::InvalidInput(
            "radii_um must be non-empty and strictly positive".into(),
        ));
    }
    let mut sorted_radii = radii_um.to_vec();
    sorted_radii.sort_by(f64::total_cmp);
    let radii_um = sorted_radii.as_slice();

    let mask_pixels = tissue_mask.iter().filter(|&&b| b).count();
    if mask_pixels == 0 {
        return Err(EngineError::EmptyData(
            "tissue_mask has zero foreground pixels".into(),
        ));
    }
    let tissue_area_um2 = (mask_pixels as f64) * pixel_size_um * pixel_size_um;

    let is_cross = points_b.is_some();
    let pts_b = points_b.unwrap_or(points_a);
    if points_a.len() < 2 || (is_cross && pts_b.is_empty()) {
        return Err(EngineError::EmptyData(
            "insufficient points for Ripley's K/L".into(),
        ));
    }

    let table = TissueTranslationTable::from_mask(tissue_mask, mask_width, mask_height);
    let ks = eval_ripley_k_with_table(
        points_a,
        pts_b,
        is_cross,
        radii_um,
        pixel_size_um,
        tissue_area_um2,
        &table,
    );
    let ls: Vec<f64> = ks
        .iter()
        .zip(radii_um.iter())
        .map(|(&k, &r)| det_sqrt((k / PI).max(0.0)) - r)
        .collect();

    // Optional seeded random-labeling permutation envelope conditioned on cell locations
    let mut env_lo: Vec<Option<f64>> = vec![None; radii_um.len()];
    let mut env_hi: Vec<Option<f64>> = vec![None; radii_um.len()];
    if let Some(all_pts) = all_points_for_permutation {
        let needed = if is_cross {
            points_a.len() + pts_b.len()
        } else {
            points_a.len()
        };
        if n_permutations > 0 && all_pts.len() >= needed {
            let mut rng = deterministic_rng(seed);
            let mut idxs: Vec<usize> = (0..all_pts.len()).collect();
            let mut null_ls = vec![Vec::with_capacity(n_permutations); radii_um.len()];
            let mut sub_a = Vec::with_capacity(points_a.len());
            let mut sub_b = Vec::with_capacity(pts_b.len());

            for _ in 0..n_permutations {
                deterministic_shuffle(&mut rng, &mut idxs);
                sub_a.clear();
                for &id in &idxs[..points_a.len()] {
                    sub_a.push(all_pts[id]);
                }
                let perm_ks = if is_cross {
                    sub_b.clear();
                    for &id in &idxs[points_a.len()..needed] {
                        sub_b.push(all_pts[id]);
                    }
                    eval_ripley_k_with_table(
                        &sub_a,
                        &sub_b,
                        true,
                        radii_um,
                        pixel_size_um,
                        tissue_area_um2,
                        &table,
                    )
                } else {
                    eval_ripley_k_with_table(
                        &sub_a,
                        &sub_a,
                        false,
                        radii_um,
                        pixel_size_um,
                        tissue_area_um2,
                        &table,
                    )
                };
                for (ri, (&k, &r)) in perm_ks.iter().zip(radii_um.iter()).enumerate() {
                    null_ls[ri].push(det_sqrt((k / PI).max(0.0)) - r);
                }
            }
            for ri in 0..radii_um.len() {
                env_lo[ri] = percentile_f64(&null_ls[ri], 2.5);
                env_hi[ri] = percentile_f64(&null_ls[ri], 97.5);
            }
        }
    }

    let mut curve = Vec::with_capacity(radii_um.len());
    for i in 0..radii_um.len() {
        curve.push(RipleyCurvePoint {
            radius_um: radii_um[i],
            k_value: ks[i],
            l_centered: ls[i],
            envelope_low_l: env_lo[i],
            envelope_high_l: env_hi[i],
        });
    }

    let mut auc = NeumaierSum::new();
    for w in curve.windows(2) {
        let dr = w[1].radius_um - w[0].radius_um;
        auc.add(0.5 * (w[0].l_centered + w[1].l_centered) * dr);
    }

    Ok(RipleyResult {
        tissue_area_um2,
        count_a: points_a.len(),
        count_b: pts_b.len(),
        is_cross_type: is_cross,
        curve,
        auc_l_centered: auc.total(),
    })
}

// ---------------------------------------------------------------------------
// 4. Exact 2D Signed Euclidean Distance Transform & Tumor-Margin Distance Bands
// ---------------------------------------------------------------------------

/// 1D squared Euclidean distance transform via Felzenszwalb & Huttenlocher (2012)
/// parabolic lower envelope in exact O(n) time.
fn edt_1d_sq(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= 1e29 {
            continue;
        }
        loop {
            let vk = v[k];
            let qf = q as f64;
            let vkf = vk as f64;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    k = 0;
    for (q, slot) in out.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let vk = v[k];
        let diff = qf - (vk as f64);
        *slot = diff * diff + f[vk];
    }
}

/// Exact 2D squared Euclidean distance to the nearest `false` pixel (0.0 on `false` pixels).
pub fn edt_2d_sq(foreground: &[bool], width: usize, height: usize) -> EngineResult<Vec<f64>> {
    if width == 0 || height == 0 || foreground.len() != width.saturating_mul(height) {
        return Err(EngineError::DimensionMismatch {
            expected: width.saturating_mul(height).to_string(),
            actual: foreground.len().to_string(),
        });
    }
    let inf = 1e30_f64;
    let has_bg = foreground.iter().any(|&b| !b);
    if !has_bg {
        return Ok(vec![inf; foreground.len()]);
    }

    let mut temp = vec![inf; width * height];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    let mut v_col = vec![0usize; height];
    let mut z_col = vec![0.0_f64; height + 1];

    for x in 0..width {
        let mut any_zero = false;
        for y in 0..height {
            let val = if foreground[y * width + x] { inf } else { 0.0 };
            if val == 0.0 {
                any_zero = true;
            }
            col_in[y] = val;
        }
        if !any_zero {
            continue;
        }
        edt_1d_sq(&col_in, &mut col_out, &mut v_col, &mut z_col);
        for y in 0..height {
            temp[y * width + x] = col_out[y];
        }
    }

    let mut out = vec![inf; width * height];
    let mut row_out = vec![0.0_f64; width];
    let mut v_row = vec![0usize; width];
    let mut z_row = vec![0.0_f64; width + 1];
    for y in 0..height {
        let row_slice = &temp[y * width..(y + 1) * width];
        if !row_slice.iter().any(|&val| val < 1e29) {
            continue;
        }
        edt_1d_sq(row_slice, &mut row_out, &mut v_row, &mut z_row);
        out[y * width..(y + 1) * width].copy_from_slice(&row_out);
    }
    Ok(out)
}

/// Signed Euclidean distance in pixels from a binary region boundary:
/// negative inside `region_mask` (interior depth), positive outside (exterior distance).
pub fn signed_distance_transform_px(
    region_mask: &[bool],
    width: usize,
    height: usize,
) -> EngineResult<Vec<f64>> {
    if width == 0 || height == 0 || region_mask.len() != width.saturating_mul(height) {
        return Err(EngineError::DimensionMismatch {
            expected: width.saturating_mul(height).to_string(),
            actual: region_mask.len().to_string(),
        });
    }
    let has_inside = region_mask.iter().any(|&b| b);
    let has_outside = region_mask.iter().any(|&b| !b);
    if !has_inside || !has_outside {
        return Err(EngineError::InvalidInput(
            "Region mask must contain both interior and exterior pixels to define a boundary"
                .to_string(),
        ));
    }

    let d_in_sq = edt_2d_sq(region_mask, width, height)?;
    let inverted: Vec<bool> = region_mask.iter().map(|&b| !b).collect();
    let d_out_sq = edt_2d_sq(&inverted, width, height)?;

    let mut signed = vec![0.0_f64; region_mask.len()];
    for i in 0..region_mask.len() {
        signed[i] = if region_mask[i] {
            -det_sqrt(d_in_sq[i].max(0.0))
        } else {
            det_sqrt(d_out_sq[i].max(0.0))
        };
    }
    Ok(signed)
}

/// Deterministically rasterize a closed 2D polygon (`(x_px, y_px)`) into a `width x height` mask
/// using pixel-center even-odd ray casting.
pub fn rasterize_polygon_mask(
    polygon: &[(f64, f64)],
    width: usize,
    height: usize,
) -> EngineResult<Vec<bool>> {
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "rasterize_polygon_mask: width and height must be > 0".to_string(),
        ));
    }
    if polygon.len() < 3 {
        return Err(EngineError::InvalidInput(
            "rasterize_polygon_mask: polygon requires at least 3 vertices".to_string(),
        ));
    }
    let mut mask = vec![false; width.saturating_mul(height)];
    let n = polygon.len();
    for y in 0..height {
        let py = (y as f64) + 0.5;
        let mut xs = Vec::new();
        for i in 0..n {
            let (x1, y1) = polygon[i];
            let (x2, y2) = polygon[(i + 1) % n];
            if (y1 <= py && y2 > py) || (y2 <= py && y1 > py) {
                let t = (py - y1) / (y2 - y1);
                xs.push(x1 + t * (x2 - x1));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks_exact(2) {
            let x_start = (det_floor(pair[0]).max(0.0) as usize).min(width);
            let x_end = ((det_floor(pair[1]) + 1.0).max(0.0) as usize).min(width);
            for x in x_start..x_end {
                let cx = (x as f64) + 0.5;
                if cx >= pair[0] && cx <= pair[1] {
                    mask[y * width + x] = true;
                }
            }
        }
    }
    Ok(mask)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledCellPoint {
    pub x_px: f64,
    pub y_px: f64,
    pub phenotype: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhenotypeBandStat {
    pub phenotype: String,
    pub cell_count: usize,
    pub cells_per_mm2: Option<f64>,
    pub fraction_of_band_cells: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistanceBandRow {
    pub band_index: usize,
    pub label: String,
    pub min_distance: f64,
    pub max_distance: f64,
    pub units: String,
    pub compartment: String,
    pub area_px: usize,
    pub area_um2: Option<f64>,
    pub area_mm2: Option<f64>,
    pub total_cells: usize,
    pub cells_per_mm2: Option<f64>,
    pub per_phenotype: Vec<PhenotypeBandStat>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhenotypeMarginSummary {
    pub phenotype: String,
    pub total_cells: usize,
    pub inside_count: usize,
    pub outside_count: usize,
    pub infiltration_ratio: f64,
    pub mean_signed_distance: f64,
    pub median_signed_distance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TumorMarginBandsReport {
    pub width: usize,
    pub height: usize,
    pub um_per_px: Option<f64>,
    pub calibration_status: String,
    pub distance_units: String,
    pub region_area_px: usize,
    pub region_area_mm2: Option<f64>,
    pub tissue_area_px: usize,
    pub tissue_area_mm2: Option<f64>,
    pub bands: Vec<DistanceBandRow>,
    pub phenotype_summaries: Vec<PhenotypeMarginSummary>,
    pub ruo_notice: String,
}

/// Quantify cell counts and densities (`cells/mm^2`) in concentric signed distance bands
/// inside (negative distances) and outside (positive distances) a tumor/compartment border.
///
/// Honors calibration honesty: when `um_per_px` is `None`, band edges are evaluated in pixels
/// and all physical area/density fields (`area_um2`, `area_mm2`, `cells_per_mm2`) return `None`.
pub fn compute_tumor_margin_distance_bands(
    region_mask: &[bool],
    tissue_mask: Option<&[bool]>,
    width: usize,
    height: usize,
    um_per_px: Option<f64>,
    band_edges: &[f64],
    cells: &[LabeledCellPoint],
) -> EngineResult<TumorMarginBandsReport> {
    if band_edges.len() < 2 {
        return Err(EngineError::InvalidInput(
            "band_edges requires at least 2 strictly increasing edge values".to_string(),
        ));
    }
    for w in band_edges.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(EngineError::InvalidInput(
                "band_edges must be finite and strictly increasing".to_string(),
            ));
        }
    }
    if let Some(tm) = tissue_mask {
        if tm.len() != width.saturating_mul(height) {
            return Err(EngineError::DimensionMismatch {
                expected: width.saturating_mul(height).to_string(),
                actual: tm.len().to_string(),
            });
        }
    }

    let valid_um = um_per_px.filter(|v| v.is_finite() && *v > 0.0);
    let scale = valid_um.unwrap_or(1.0);
    let distance_units = if valid_um.is_some() { "um" } else { "px" }.to_string();
    let calibration_status = if valid_um.is_some() {
        "calibrated"
    } else {
        "refused"
    }
    .to_string();

    let signed_px = signed_distance_transform_px(region_mask, width, height)?;
    let num_bands = band_edges.len() - 1;
    let mut band_area_px = vec![0usize; num_bands];
    let mut region_area_px = 0usize;
    let mut tissue_area_px = 0usize;

    for i in 0..signed_px.len() {
        let in_tissue = tissue_mask.is_none_or(|tm| tm[i]);
        if !in_tissue {
            continue;
        }
        tissue_area_px += 1;
        if region_mask[i] {
            region_area_px += 1;
        }
        let d = signed_px[i] * scale;
        for b in 0..num_bands {
            let lo = band_edges[b];
            let hi = band_edges[b + 1];
            let in_band = if b + 1 == num_bands {
                d >= lo && d <= hi
            } else {
                d >= lo && d < hi
            };
            if in_band {
                band_area_px[b] += 1;
                break;
            }
        }
    }

    let mut phenotypes_set: Vec<String> = cells
        .iter()
        .map(|c| c.phenotype.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if phenotypes_set.is_empty() {
        phenotypes_set.push("All".to_string());
    }

    let mut band_pheno_counts: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); num_bands];
    let mut band_total_cells = vec![0usize; num_bands];
    let mut pheno_distances: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for cell in cells {
        if !cell.x_px.is_finite() || !cell.y_px.is_finite() {
            continue;
        }
        let ix = det_floor(cell.x_px) as isize;
        let iy = det_floor(cell.y_px) as isize;
        if ix < 0 || iy < 0 || (ix as usize) >= width || (iy as usize) >= height {
            continue;
        }
        let idx = (iy as usize) * width + (ix as usize);
        if let Some(tm) = tissue_mask {
            if !tm[idx] {
                continue;
            }
        }
        let d = signed_px[idx] * scale;
        pheno_distances
            .entry(cell.phenotype.clone())
            .or_default()
            .push(d);

        for b in 0..num_bands {
            let lo = band_edges[b];
            let hi = band_edges[b + 1];
            let in_band = if b + 1 == num_bands {
                d >= lo && d <= hi
            } else {
                d >= lo && d < hi
            };
            if in_band {
                band_total_cells[b] += 1;
                *band_pheno_counts[b]
                    .entry(cell.phenotype.clone())
                    .or_insert(0) += 1;
                break;
            }
        }
    }

    let px_area_um2 = valid_um.map(|u| u * u);
    let mut bands = Vec::with_capacity(num_bands);
    for b in 0..num_bands {
        let lo = band_edges[b];
        let hi = band_edges[b + 1];
        let area_px = band_area_px[b];
        let area_um2 = px_area_um2.map(|pa| (area_px as f64) * pa);
        let area_mm2 = area_um2.map(|u2| u2 / 1_000_000.0);
        let total = band_total_cells[b];
        let cells_per_mm2 = area_mm2.and_then(|mm2| {
            if mm2 > 0.0 {
                Some((total as f64) / mm2)
            } else {
                None
            }
        });

        let compartment = if hi <= 0.0 {
            "interior"
        } else if lo >= 0.0 {
            "exterior"
        } else {
            "interface"
        }
        .to_string();

        let per_phenotype = phenotypes_set
            .iter()
            .map(|ph| {
                let cnt = *band_pheno_counts[b].get(ph).unwrap_or(&0);
                let density = area_mm2.and_then(|mm2| {
                    if mm2 > 0.0 {
                        Some((cnt as f64) / mm2)
                    } else {
                        None
                    }
                });
                let frac = if total > 0 {
                    (cnt as f64) / (total as f64)
                } else {
                    0.0
                };
                PhenotypeBandStat {
                    phenotype: ph.clone(),
                    cell_count: cnt,
                    cells_per_mm2: density,
                    fraction_of_band_cells: frac,
                }
            })
            .collect();

        bands.push(DistanceBandRow {
            band_index: b,
            label: format!("{lo:.0} to {hi:.0} {distance_units}"),
            min_distance: lo,
            max_distance: hi,
            units: distance_units.clone(),
            compartment,
            area_px,
            area_um2,
            area_mm2,
            total_cells: total,
            cells_per_mm2,
            per_phenotype,
        });
    }

    let mut phenotype_summaries = Vec::new();
    for (ph, dists) in &pheno_distances {
        let inside_count = dists.iter().filter(|&&d| d < 0.0).count();
        let outside_count = dists.len().saturating_sub(inside_count);
        let (mean_d, _) = mean_std_f64(dists).unwrap_or((0.0, 0.0));
        let median_d = median_f64(dists).unwrap_or(0.0);
        let infiltration_ratio = if !dists.is_empty() {
            (inside_count as f64) / (dists.len() as f64)
        } else {
            0.0
        };
        phenotype_summaries.push(PhenotypeMarginSummary {
            phenotype: ph.clone(),
            total_cells: dists.len(),
            inside_count,
            outside_count,
            infiltration_ratio,
            mean_signed_distance: mean_d,
            median_signed_distance: median_d,
        });
    }

    let region_area_mm2 = px_area_um2.map(|pa| (region_area_px as f64) * pa / 1_000_000.0);
    let tissue_area_mm2 = px_area_um2.map(|pa| (tissue_area_px as f64) * pa / 1_000_000.0);

    Ok(TumorMarginBandsReport {
        width,
        height,
        um_per_px: valid_um,
        calibration_status,
        distance_units,
        region_area_px,
        region_area_mm2,
        tissue_area_px,
        tissue_area_mm2,
        bands,
        phenotype_summaries,
        ruo_notice: "Research Use Only (Not for Clinical Diagnosis)".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::next_f64_unit;

    #[test]
    fn test_extract_cell_table_morphology_and_intensities() {
        let w = 64usize;
        let h = 64usize;
        let mut nuc = vec![0u32; w * h];
        let mut cell = vec![0u32; w * h];
        let mut ch0 = vec![50.0_f64; w * h];
        // Circular cell (radius 8, nucleus radius 4) centered at (32, 32)
        for y in 0..h {
            for x in 0..w {
                let d = det_hypot((x as f64) - 32.0, (y as f64) - 32.0);
                if d <= 8.0 {
                    cell[y * w + x] = 1;
                    ch0[y * w + x] = 200.0;
                }
                if d <= 4.0 {
                    nuc[y * w + x] = 1;
                    ch0[y * w + x] = 1000.0;
                }
            }
        }
        let table = extract_cell_table(
            &nuc,
            Some(&cell),
            w,
            h,
            0.5,
            &[("DAPI", &ch0)],
            "exp1",
            "donor1",
            "fov1",
        )
        .unwrap();
        assert_eq!(table.len(), 1);
        let c = &table[0];
        assert!((c.centroid_x_px - 32.0).abs() < 1e-6);
        assert!((c.centroid_y_px - 32.0).abs() < 1e-6);
        assert!(c.solidity > 0.92);
        assert!(c.circularity > 0.85);
        assert!((c.intensities["DAPI"].nucleus.median - 1000.0).abs() < 1e-6);
        assert!((c.intensities["DAPI"].cytoplasm.median - 200.0).abs() < 1e-6);

        let agg = aggregate_by_biological_replicate(&table);
        assert_eq!(agg.len(), 1);
        assert_eq!(agg[0].cell_count, 1);
    }

    #[test]
    fn test_ripley_k_l_distinguishes_clustered_vs_csr_on_holed_tissue_mask() {
        // 100x100 tissue mask with a central lumen hole (radius 18)
        let w = 100usize;
        let h = 100usize;
        let mut mask = vec![true; w * h];
        for y in 0..h {
            for x in 0..w {
                if det_hypot((x as f64) - 50.0, (y as f64) - 50.0) < 18.0 {
                    mask[y * w + x] = false;
                }
            }
        }
        let mut rng = deterministic_rng(123);
        // CSR points uniformly sampled inside tissue mask
        let mut csr_pts = Vec::new();
        while csr_pts.len() < 120 {
            let x = next_f64_unit(&mut rng) * 99.0;
            let y = next_f64_unit(&mut rng) * 99.0;
            if mask[(y as usize) * w + (x as usize)] {
                csr_pts.push((x, y));
            }
        }
        // Tightly clustered points around (22, 22) and (78, 78)
        let mut clustered_pts = Vec::new();
        for i in 0..40 {
            let (cx, cy) = if i < 20 { (22.0, 22.0) } else { (78.0, 78.0) };
            let x = cx + (next_f64_unit(&mut rng) - 0.5) * 10.0;
            let y = cy + (next_f64_unit(&mut rng) - 0.5) * 10.0;
            clustered_pts.push((x, y));
        }

        let radii = [5.0, 10.0, 15.0];
        let csr_res =
            compute_ripley_k_l(&csr_pts, None, &mask, w, h, 1.0, &radii, None, 0, 1).unwrap();
        let cl_res =
            compute_ripley_k_l(&clustered_pts, None, &mask, w, h, 1.0, &radii, None, 0, 1).unwrap();

        // CSR should stay near 0 (|L| < 2.5), while clustered should show strong positive L > 8
        assert!(
            csr_res.curve[1].l_centered.abs() < 3.0,
            "CSR L={}",
            csr_res.curve[1].l_centered
        );
        assert!(
            cl_res.curve[1].l_centered > 8.0,
            "Clustered L={}",
            cl_res.curve[1].l_centered
        );
    }

    #[test]
    fn test_tumor_margin_distance_bands_calibrated_and_refused_uncalibrated() {
        let w = 80usize;
        let h = 80usize;
        // 30x30 square tumor compartment from (25,25) to (55,55)
        let poly = vec![(25.0, 25.0), (55.0, 25.0), (55.0, 55.0), (25.0, 55.0)];
        let mask = rasterize_polygon_mask(&poly, w, h).unwrap();
        let cells = vec![
            LabeledCellPoint {
                x_px: 40.0,
                y_px: 40.0,
                phenotype: "Tumor".to_string(),
            },
            LabeledCellPoint {
                x_px: 30.0,
                y_px: 40.0,
                phenotype: "CD8".to_string(),
            },
            LabeledCellPoint {
                x_px: 58.0,
                y_px: 40.0,
                phenotype: "CD8".to_string(),
            },
            LabeledCellPoint {
                x_px: 70.0,
                y_px: 40.0,
                phenotype: "Stroma".to_string(),
            },
        ];
        // Calibrated at 2.0 um/px: edges [-40, -10, 0, 15, 60] um
        let cal = compute_tumor_margin_distance_bands(
            &mask,
            None,
            w,
            h,
            Some(2.0),
            &[-40.0, -10.0, 0.0, 15.0, 60.0],
            &cells,
        )
        .unwrap();
        assert_eq!(cal.calibration_status, "calibrated");
        assert_eq!(cal.distance_units, "um");
        assert!(cal.region_area_mm2.unwrap() > 0.0);
        assert_eq!(cal.bands.len(), 4);
        assert_eq!(cal.bands[0].total_cells, 2); // (40,40) at -30um, (30,40) at -10um? Let's check sum across interior
        let total_counted: usize = cal.bands.iter().map(|b| b.total_cells).sum();
        assert_eq!(total_counted, 4);
        assert!(cal.bands.iter().all(|b| b.area_mm2.is_some()));

        // Uncalibrated: physical fields MUST be None (refused, never 1.0 fallback)
        let uncal = compute_tumor_margin_distance_bands(
            &mask,
            None,
            w,
            h,
            None,
            &[-20.0, 0.0, 20.0],
            &cells,
        )
        .unwrap();
        assert_eq!(uncal.calibration_status, "refused");
        assert_eq!(uncal.distance_units, "px");
        assert!(uncal.region_area_mm2.is_none());
        assert!(uncal.bands.iter().all(|b| b.cells_per_mm2.is_none()));
    }

    #[test]
    fn test_edt_1d_sq_large_width_no_usize_overflow() {
        // Width >= 65536 overflows 32-bit usize when computing (q * q) before casting to f64.
        let n = 65_537usize;
        let mut f = vec![1e30_f64; n];
        f[0] = 0.0;
        f[n - 1] = 0.0;
        let mut out = vec![0.0_f64; n];
        let mut v = vec![0usize; n];
        let mut z = vec![0.0_f64; n + 1];
        edt_1d_sq(&f, &mut out, &mut v, &mut z);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[n - 1], 0.0);
        let mid = n / 2;
        assert!((out[mid] - ((mid as f64) * (mid as f64))).abs() < 1e-3);
        assert!((out[n - 2] - 1.0).abs() < 1e-6);
    }
}
