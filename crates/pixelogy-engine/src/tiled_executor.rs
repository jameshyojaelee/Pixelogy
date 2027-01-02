//! Deterministic out-of-core `HaloTiledExecutor` for 2D gigapixel WSI and 3D teravoxel
//! volumes under strict bounded RAM.
//!
//! # Guarantees
//! - **100% pure Rust, zero `unsafe`**, `BTreeMap`/`BTreeSet`-only, `libm`-backed:
//!   compiles identically on native desktop/HPC and `wasm32-unknown-unknown`.
//! - **0-bit permutation invariance**: processing tiles in canonical, reversed, or
//!   arbitrarily shuffled order yields bit-for-bit identical global instance labels
//!   and continuous field outputs.
//! - **Strict bounded memory**: `TileGridPlan::plan` verifies single-tile working sets
//!   strictly against `max_memory_bytes` before allocation, and both
//!   [`HaloInstanceStitcher`] and [`HaloFieldExecutor`] stream tiles through
//!   [`TileSource`]/[`TileSink`] without ever allocating the full volume in RAM.
//! - **Canonical seam-free instance stitching**: resolves boundary-crossing objects
//!   across 2-way faces, 4-way edges, and 8-way corners via RLE-compressed overlap
//!   IoU and transitive Union-Find, discards halo-only ghost objects, and assigns
//!   dense global `u32` IDs (`1..=N`) sorted canonically by `(min_z, min_y, min_x)`.
//! - **Continuous field blending**: supports both exact core cropping (`ExactCrop`)
//!   for finite-support operators and separable 3D partition-of-unity linear feathering
//!   (`LinearFeather`) for zero seam discontinuity.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::NeumaierSum;

/// Default working-set estimate per halo voxel in [`TileGridPlan::plan`]:
/// `8` bytes (`f64` input tile) + `8` bytes (`f64` output tile or `u32` label + scratch).
pub const DEFAULT_WORKING_SET_BYTES_PER_VOXEL: usize = 16;

// ---------------------------------------------------------------------------
// 1. Geometry Primitives & Configuration
// ---------------------------------------------------------------------------

/// Half-open `[start, end)` coordinate interval along a single volume axis.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct AxisRange {
    pub start: usize,
    pub end: usize,
}

impl AxisRange {
    /// Construct a half-open range `[start, end)`.
    #[inline]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Number of voxels covered by this interval (`end.saturating_sub(start)`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when `start >= end`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` when `coord` lies inside `[start, end)`.
    #[inline]
    pub const fn contains(&self, coord: usize) -> bool {
        coord >= self.start && coord < self.end
    }

    /// Intersection of two intervals, or `None` if disjoint.
    #[inline]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let start = self.start.max(other.start);
        let end = self.end.min(other.end);
        if start < end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// Convert to standard `std::ops::Range<usize>`.
    #[inline]
    pub const fn to_range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// Axis-aligned 3D half-open bounding box in `[z, y, x]` order.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct Bounds3d {
    pub z: AxisRange,
    pub y: AxisRange,
    pub x: AxisRange,
}

impl Bounds3d {
    /// Construct a 3D bounding box from `[z, y, x]` axis ranges.
    #[inline]
    pub const fn new(z: AxisRange, y: AxisRange, x: AxisRange) -> Self {
        Self { z, y, x }
    }

    /// Full volume bounds `[0..nz, 0..ny, 0..nx]`.
    #[inline]
    pub const fn from_shape(shape_zyx: [usize; 3]) -> Self {
        Self {
            z: AxisRange::new(0, shape_zyx[0]),
            y: AxisRange::new(0, shape_zyx[1]),
            x: AxisRange::new(0, shape_zyx[2]),
        }
    }

    /// Dimensions `[nz, ny, nx]`.
    #[inline]
    pub const fn shape_zyx(&self) -> [usize; 3] {
        [self.z.len(), self.y.len(), self.x.len()]
    }

    /// Exact number of voxels inside this box (checked against `usize` overflow).
    #[inline]
    pub fn checked_voxels(&self) -> Option<usize> {
        self.z
            .len()
            .checked_mul(self.y.len())
            .and_then(|zy| zy.checked_mul(self.x.len()))
    }

    /// Total voxels inside this box.
    #[inline]
    pub fn voxels(&self) -> usize {
        self.z.len() * self.y.len() * self.x.len()
    }

    /// Returns `true` if any axis is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.z.is_empty() || self.y.is_empty() || self.x.is_empty()
    }

    /// Returns `true` if `(z, y, x)` lies strictly inside this half-open box.
    #[inline]
    pub const fn contains(&self, z: usize, y: usize, x: usize) -> bool {
        self.z.contains(z) && self.y.contains(y) && self.x.contains(x)
    }

    /// 3D intersection of two bounding boxes, or `None` if disjoint.
    #[inline]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self {
            z: self.z.intersect(&other.z)?,
            y: self.y.intersect(&other.y)?,
            x: self.x.intersect(&other.x)?,
        })
    }

    /// Return axis range by index (`0 => z, 1 => y, 2 => x`).
    #[inline]
    pub const fn axis(&self, d: usize) -> AxisRange {
        match d {
            0 => self.z,
            1 => self.y,
            _ => self.x,
        }
    }
}

/// Seam stitching strategy used by [`HaloInstanceStitcher`] to match boundary-touching
/// instances across neighboring tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeamStitchStrategy {
    /// Match every pair of boundary-touching instances whose overlap-strip IoU is
    /// `>= min_seam_iou` and merge them transitively via Union-Find across 2-way faces,
    /// 4-way edges, and 8-way corners.
    #[default]
    OverlapIouUnionFind,
    /// Require mutual best-match overlap IoU (`>= min_seam_iou`) on each shared seam
    /// before linking via transitive Union-Find.
    MutualBestIou,
    /// Link any pair of boundary-touching instances sharing at least one voxel in their
    /// overlap strip (or abutting directly across a zero-halo seam) via transitive
    /// Union-Find.
    ContactUnionFind,
}

/// Configuration for halo-padded tiled execution on 2D WSI (`tile_shape_zyx[0] == 1`)
/// and 3D teravoxel volumes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HaloTileConfig {
    /// Core (non-overlapping owned) tile dimensions `[tile_z, tile_y, tile_x]`.
    pub tile_shape_zyx: [usize; 3],
    /// Symmetric halo padding `[halo_z, halo_y, halo_x]` read around each core tile
    /// (clamped to volume boundaries).
    pub halo_zyx: [usize; 3],
    /// Strict RAM ceiling in bytes for a single-tile working set.
    pub max_memory_bytes: usize,
    /// Strategy for resolving boundary-crossing object labels across tile seams.
    pub seam_stitch_strategy: SeamStitchStrategy,
    /// Minimum overlap-strip Intersection-over-Union in `[0.0, 1.0]` required to stitch
    /// two boundary instances under IoU-based strategies.
    pub min_seam_iou: f64,
}

impl Default for HaloTileConfig {
    fn default() -> Self {
        Self {
            tile_shape_zyx: [1, 512, 512],
            halo_zyx: [0, 32, 32],
            max_memory_bytes: 256 * 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. TileGridPlan
// ---------------------------------------------------------------------------

/// Specification for a single tile in a [`TileGridPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSpec {
    /// Canonical lexicographic tile ID `(gz * grid_y + gy) * grid_x + gx`.
    pub tile_id: usize,
    /// Tile grid coordinates `[gz, gy, gx]`.
    pub grid_coord: [usize; 3],
    /// Owned core Z range `[start, end)` in global volume coordinates.
    pub core_z: AxisRange,
    /// Owned core Y range `[start, end)` in global volume coordinates.
    pub core_y: AxisRange,
    /// Owned core X range `[start, end)` in global volume coordinates.
    pub core_x: AxisRange,
    /// Halo-padded read Z range `[start, end)` clamped to `[0, volume_z]`.
    pub halo_z: AxisRange,
    /// Halo-padded read Y range `[start, end)` clamped to `[0, volume_y]`.
    pub halo_y: AxisRange,
    /// Halo-padded read X range `[start, end)` clamped to `[0, volume_x]`.
    pub halo_x: AxisRange,
}

impl TileSpec {
    /// Owned core bounding box in global coordinates.
    #[inline]
    pub const fn core_bounds(&self) -> Bounds3d {
        Bounds3d::new(self.core_z, self.core_y, self.core_x)
    }

    /// Halo-padded read bounding box in global coordinates.
    #[inline]
    pub const fn halo_bounds(&self) -> Bounds3d {
        Bounds3d::new(self.halo_z, self.halo_y, self.halo_x)
    }

    /// Core tile dimensions `[cz, cy, cx]`.
    #[inline]
    pub const fn core_shape_zyx(&self) -> [usize; 3] {
        [self.core_z.len(), self.core_y.len(), self.core_x.len()]
    }

    /// Halo-padded tile dimensions `[hz, hy, hx]`.
    #[inline]
    pub const fn halo_shape_zyx(&self) -> [usize; 3] {
        [self.halo_z.len(), self.halo_y.len(), self.halo_x.len()]
    }

    /// Number of voxels inside the owned core region.
    #[inline]
    pub fn core_voxels(&self) -> usize {
        self.core_z.len() * self.core_y.len() * self.core_x.len()
    }

    /// Number of voxels inside the halo-padded read region.
    #[inline]
    pub fn halo_voxels(&self) -> usize {
        self.halo_z.len() * self.halo_y.len() * self.halo_x.len()
    }

    /// Offset `[dz, dy, dx]` of the core origin inside the halo-padded buffer.
    #[inline]
    pub const fn core_offset_in_halo(&self) -> [usize; 3] {
        [
            self.core_z.start - self.halo_z.start,
            self.core_y.start - self.halo_y.start,
            self.core_x.start - self.halo_x.start,
        ]
    }

    /// Returns `true` when this tile is a single 2D slice (`halo_z.len() == 1`).
    #[inline]
    pub const fn is_2d(&self) -> bool {
        self.halo_z.len() == 1
    }
}

/// Deterministic 2D/3D halo-padded tiling plan validated against `max_memory_bytes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileGridPlan {
    volume_shape_zyx: [usize; 3],
    grid_shape_zyx: [usize; 3],
    config: HaloTileConfig,
    bytes_per_voxel: usize,
    max_tile_halo_voxels: usize,
    estimated_single_tile_bytes: usize,
    tiles: Vec<TileSpec>,
}

impl TileGridPlan {
    /// Plan a deterministic halo-padded tile grid using [`DEFAULT_WORKING_SET_BYTES_PER_VOXEL`]
    /// (`16` bytes/voxel) and verify that the largest single tile fits strictly inside
    /// `config.max_memory_bytes`.
    pub fn plan(volume_shape_zyx: [usize; 3], config: HaloTileConfig) -> EngineResult<Self> {
        Self::plan_with_bytes_per_voxel(
            volume_shape_zyx,
            config,
            DEFAULT_WORKING_SET_BYTES_PER_VOXEL,
        )
    }

    /// Plan a deterministic halo-padded tile grid with an explicit per-voxel working-set
    /// byte multiplier.
    pub fn plan_with_bytes_per_voxel(
        volume_shape_zyx: [usize; 3],
        config: HaloTileConfig,
        bytes_per_voxel: usize,
    ) -> EngineResult<Self> {
        for (axis_idx, &dim) in volume_shape_zyx.iter().enumerate() {
            if dim == 0 {
                return Err(EngineError::EmptyData(format!(
                    "volume_shape_zyx[{axis_idx}] must be > 0, got 0"
                )));
            }
        }
        for (axis_idx, &tile_dim) in config.tile_shape_zyx.iter().enumerate() {
            if tile_dim == 0 {
                return Err(EngineError::InvalidInput(format!(
                    "tile_shape_zyx[{axis_idx}] must be > 0, got 0"
                )));
            }
        }
        if config.max_memory_bytes == 0 {
            return Err(EngineError::InvalidInput(
                "max_memory_bytes must be > 0".into(),
            ));
        }
        if bytes_per_voxel == 0 {
            return Err(EngineError::InvalidInput(
                "bytes_per_voxel must be > 0".into(),
            ));
        }
        if !config.min_seam_iou.is_finite()
            || config.min_seam_iou < 0.0
            || config.min_seam_iou > 1.0
        {
            return Err(EngineError::InvalidInput(format!(
                "min_seam_iou must be finite and in [0.0, 1.0], got {}",
                config.min_seam_iou
            )));
        }

        let grid_z = volume_shape_zyx[0].div_ceil(config.tile_shape_zyx[0]);
        let grid_y = volume_shape_zyx[1].div_ceil(config.tile_shape_zyx[1]);
        let grid_x = volume_shape_zyx[2].div_ceil(config.tile_shape_zyx[2]);
        let grid_shape_zyx = [grid_z, grid_y, grid_x];

        // Compute exact worst-case single-tile halo footprint in O(1) before allocating
        // the tile vector, so memory-ceiling violations fail fast even on teravoxel grids.
        let max_hz = max_halo_axis_len(
            volume_shape_zyx[0],
            config.tile_shape_zyx[0],
            config.halo_zyx[0],
            grid_z,
        );
        let max_hy = max_halo_axis_len(
            volume_shape_zyx[1],
            config.tile_shape_zyx[1],
            config.halo_zyx[1],
            grid_y,
        );
        let max_hx = max_halo_axis_len(
            volume_shape_zyx[2],
            config.tile_shape_zyx[2],
            config.halo_zyx[2],
            grid_x,
        );

        let max_tile_halo_voxels = max_hz
            .checked_mul(max_hy)
            .and_then(|zy| zy.checked_mul(max_hx))
            .ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "single-tile halo shape [{max_hz}, {max_hy}, {max_hx}] overflows usize"
                ))
            })?;

        let estimated_single_tile_bytes = max_tile_halo_voxels
            .checked_mul(bytes_per_voxel)
            .ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "single-tile working set overflows usize ({max_tile_halo_voxels} voxels * {bytes_per_voxel} B/voxel)"
                ))
            })?;

        if estimated_single_tile_bytes > config.max_memory_bytes {
            return Err(EngineError::InvalidInput(format!(
                "single-tile working set ({estimated_single_tile_bytes} bytes for max halo shape [{max_hz}, {max_hy}, {max_hx}] @ {bytes_per_voxel} B/voxel) exceeds max_memory_bytes ({})",
                config.max_memory_bytes
            )));
        }

        let total_tiles = grid_z
            .checked_mul(grid_y)
            .and_then(|zy| zy.checked_mul(grid_x))
            .ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "tile grid [{grid_z}, {grid_y}, {grid_x}] overflows usize"
                ))
            })?;

        let mut tiles = Vec::with_capacity(total_tiles);
        for gz in 0..grid_z {
            let (core_z, halo_z) = axis_core_and_halo(
                gz,
                volume_shape_zyx[0],
                config.tile_shape_zyx[0],
                config.halo_zyx[0],
            );
            for gy in 0..grid_y {
                let (core_y, halo_y) = axis_core_and_halo(
                    gy,
                    volume_shape_zyx[1],
                    config.tile_shape_zyx[1],
                    config.halo_zyx[1],
                );
                for gx in 0..grid_x {
                    let (core_x, halo_x) = axis_core_and_halo(
                        gx,
                        volume_shape_zyx[2],
                        config.tile_shape_zyx[2],
                        config.halo_zyx[2],
                    );
                    let tile_id = (gz * grid_y + gy) * grid_x + gx;
                    tiles.push(TileSpec {
                        tile_id,
                        grid_coord: [gz, gy, gx],
                        core_z,
                        core_y,
                        core_x,
                        halo_z,
                        halo_y,
                        halo_x,
                    });
                }
            }
        }

        Ok(Self {
            volume_shape_zyx,
            grid_shape_zyx,
            config,
            bytes_per_voxel,
            max_tile_halo_voxels,
            estimated_single_tile_bytes,
            tiles,
        })
    }

    /// Volume dimensions `[nz, ny, nx]`.
    #[inline]
    pub const fn volume_shape_zyx(&self) -> [usize; 3] {
        self.volume_shape_zyx
    }

    /// Total volume voxels in `u64` (safe for gigapixel/teravoxel volumes on `wasm32`).
    #[inline]
    pub fn total_volume_voxels_u64(&self) -> Option<u64> {
        (self.volume_shape_zyx[0] as u64)
            .checked_mul(self.volume_shape_zyx[1] as u64)
            .and_then(|zy| zy.checked_mul(self.volume_shape_zyx[2] as u64))
    }

    /// Tile grid dimensions `[grid_z, grid_y, grid_x]`.
    #[inline]
    pub const fn grid_shape_zyx(&self) -> [usize; 3] {
        self.grid_shape_zyx
    }

    /// Tile configuration used to construct this plan.
    #[inline]
    pub const fn config(&self) -> &HaloTileConfig {
        &self.config
    }

    /// Per-voxel working-set byte multiplier verified against `max_memory_bytes`.
    #[inline]
    pub const fn bytes_per_voxel(&self) -> usize {
        self.bytes_per_voxel
    }

    /// Maximum halo voxel count across all tiles in the plan.
    #[inline]
    pub const fn max_tile_halo_voxels(&self) -> usize {
        self.max_tile_halo_voxels
    }

    /// Estimated working set in bytes for the largest single tile.
    #[inline]
    pub const fn estimated_single_tile_bytes(&self) -> usize {
        self.estimated_single_tile_bytes
    }

    /// Total number of tiles in the grid.
    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.tiles.len()
    }

    /// Canonical lexicographic slice of all tile specifications.
    #[inline]
    pub fn tiles(&self) -> &[TileSpec] {
        &self.tiles
    }

    /// Retrieve a tile specification by canonical `tile_id`.
    #[inline]
    pub fn tile(&self, tile_id: usize) -> Option<&TileSpec> {
        self.tiles.get(tile_id)
    }

    /// Map grid coordinates `(gz, gy, gx)` to canonical `tile_id`.
    #[inline]
    pub fn tile_id_at(&self, gz: usize, gy: usize, gx: usize) -> Option<usize> {
        if gz < self.grid_shape_zyx[0] && gy < self.grid_shape_zyx[1] && gx < self.grid_shape_zyx[2]
        {
            Some((gz * self.grid_shape_zyx[1] + gy) * self.grid_shape_zyx[2] + gx)
        } else {
            None
        }
    }

    /// Return all valid 26-connected (or 8-connected in 2D) neighbor tile IDs in
    /// strictly ascending canonical order.
    pub fn neighbors_26(&self, tile_id: usize) -> Vec<usize> {
        let Some(tile) = self.tiles.get(tile_id) else {
            return Vec::new();
        };
        let [gz, gy, gx] = tile.grid_coord;
        let [ngz, ngy, ngx] = self.grid_shape_zyx;
        let mut out = Vec::with_capacity(26);
        for dz in -1isize..=1 {
            let nz = gz as isize + dz;
            if nz < 0 || nz >= ngz as isize {
                continue;
            }
            for dy in -1isize..=1 {
                let ny = gy as isize + dy;
                if ny < 0 || ny >= ngy as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dz == 0 && dy == 0 && dx == 0 {
                        continue;
                    }
                    let nx = gx as isize + dx;
                    if nx < 0 || nx >= ngx as isize {
                        continue;
                    }
                    let nb = ((nz as usize) * ngy + (ny as usize)) * ngx + (nx as usize);
                    out.push(nb);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Validate that `tile_order` is an exact permutation of `0..self.num_tiles()`.
    pub fn validate_tile_order(&self, tile_order: &[usize]) -> EngineResult<()> {
        let n = self.num_tiles();
        if tile_order.len() != n {
            return Err(EngineError::InvalidInput(format!(
                "tile_order length ({}) must equal num_tiles ({n})",
                tile_order.len()
            )));
        }
        let mut seen = vec![false; n];
        for &tid in tile_order {
            if tid >= n {
                return Err(EngineError::InvalidInput(format!(
                    "tile_order contains out-of-range tile_id {tid} (num_tiles={n})"
                )));
            }
            if seen[tid] {
                return Err(EngineError::InvalidInput(format!(
                    "tile_order contains duplicate tile_id {tid}"
                )));
            }
            seen[tid] = true;
        }
        Ok(())
    }

    /// Verify that a runtime single-tile working set with `bytes_per_voxel` fits within
    /// `config.max_memory_bytes`.
    pub fn verify_runtime_memory_budget(&self, bytes_per_voxel: usize) -> EngineResult<usize> {
        let needed = self
            .max_tile_halo_voxels
            .checked_mul(bytes_per_voxel)
            .ok_or_else(|| {
                EngineError::InvalidInput("runtime single-tile working set overflows usize".into())
            })?;
        if needed > self.config.max_memory_bytes {
            return Err(EngineError::InvalidInput(format!(
                "runtime single-tile working set ({needed} bytes @ {bytes_per_voxel} B/voxel) exceeds max_memory_bytes ({})",
                self.config.max_memory_bytes
            )));
        }
        Ok(needed)
    }
}

#[inline]
fn axis_core_and_halo(
    grid_idx: usize,
    dim: usize,
    tile_len: usize,
    halo_len: usize,
) -> (AxisRange, AxisRange) {
    let core_start = grid_idx.saturating_mul(tile_len);
    let core_end = (grid_idx + 1).saturating_mul(tile_len).min(dim);
    let halo_start = core_start.saturating_sub(halo_len);
    let halo_end = core_end.saturating_add(halo_len).min(dim);
    (
        AxisRange::new(core_start, core_end),
        AxisRange::new(halo_start, halo_end),
    )
}

fn max_halo_axis_len(dim: usize, tile_len: usize, halo_len: usize, grid_count: usize) -> usize {
    if grid_count == 0 {
        return 0;
    }
    let k = halo_len / tile_len;
    let candidates = [
        0usize,
        1usize.min(grid_count - 1),
        k.min(grid_count - 1),
        k.saturating_add(1).min(grid_count - 1),
        grid_count.saturating_sub(2),
        grid_count - 1,
    ];
    let mut best = 0usize;
    for g in candidates {
        let (_, halo) = axis_core_and_halo(g, dim, tile_len, halo_len);
        if halo.len() > best {
            best = halo.len();
        }
    }
    best
}

// ---------------------------------------------------------------------------
// 3. Streaming Out-of-Core TileSource & TileSink Traits + Adapters
// ---------------------------------------------------------------------------

/// Streaming read source supplying halo-padded tiles on demand without requiring the full
/// volume to reside in RAM.
pub trait TileSource<T> {
    /// Global volume shape `[nz, ny, nx]`.
    fn volume_shape_zyx(&self) -> [usize; 3];

    /// Populate `out` (length `bounds.voxels()`) with row-major `[z][y][x]` voxels from
    /// global coordinates `bounds`.
    fn read_tile(&self, bounds: Bounds3d, out: &mut [T]) -> EngineResult<()>;
}

/// Streaming write sink accepting canonical core tiles one at a time without requiring the
/// full output volume to reside in RAM.
pub trait TileSink<T> {
    /// Write row-major `[z][y][x]` core voxels `data` (length `bounds.voxels()`) at global
    /// coordinates `bounds`.
    fn write_tile(&mut self, bounds: Bounds3d, data: &[T]) -> EngineResult<()>;
}

/// Borrowed in-memory [`TileSource`] over a flat row-major `[z][y][x]` slice.
#[derive(Debug, Clone, Copy)]
pub struct SliceTileSource<'a, T> {
    data: &'a [T],
    shape_zyx: [usize; 3],
}

impl<'a, T: Copy> SliceTileSource<'a, T> {
    /// Create a validated slice-backed [`TileSource`].
    pub fn new(data: &'a [T], shape_zyx: [usize; 3]) -> EngineResult<Self> {
        let expected = shape_zyx[0]
            .checked_mul(shape_zyx[1])
            .and_then(|zy| zy.checked_mul(shape_zyx[2]))
            .ok_or_else(|| {
                EngineError::InvalidInput(format!("shape {:?} overflows usize", shape_zyx))
            })?;
        if expected == 0 {
            return Err(EngineError::EmptyData("slice tile source is empty".into()));
        }
        if data.len() != expected {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{:?} ({expected} voxels)", shape_zyx),
                actual: data.len().to_string(),
            });
        }
        Ok(Self { data, shape_zyx })
    }
}

impl<'a, T: Copy> TileSource<T> for SliceTileSource<'a, T> {
    #[inline]
    fn volume_shape_zyx(&self) -> [usize; 3] {
        self.shape_zyx
    }

    fn read_tile(&self, bounds: Bounds3d, out: &mut [T]) -> EngineResult<()> {
        validate_bounds_inside(bounds, self.shape_zyx, out.len())?;
        let [_, ny, nx] = self.shape_zyx;
        let slice_stride = ny * nx;
        let tile_nx = bounds.x.len();
        let mut dst_off = 0usize;
        for z in bounds.z.start..bounds.z.end {
            let z_base = z * slice_stride;
            for y in bounds.y.start..bounds.y.end {
                let src_start = z_base + y * nx + bounds.x.start;
                out[dst_off..dst_off + tile_nx]
                    .copy_from_slice(&self.data[src_start..src_start + tile_nx]);
                dst_off += tile_nx;
            }
        }
        Ok(())
    }
}

/// Procedural/lazy [`TileSource`] generating voxels on the fly without allocating the
/// full volume in memory.
pub struct FnTileSource<T, F> {
    shape_zyx: [usize; 3],
    eval: F,
    _marker: PhantomData<T>,
}

impl<T, F> FnTileSource<T, F>
where
    F: Fn(usize, usize, usize) -> T,
{
    /// Create a lazy procedural source of shape `[nz, ny, nx]`.
    pub fn new(shape_zyx: [usize; 3], eval: F) -> EngineResult<Self> {
        if shape_zyx[0] == 0 || shape_zyx[1] == 0 || shape_zyx[2] == 0 {
            return Err(EngineError::EmptyData(
                "FnTileSource shape has zero axis".into(),
            ));
        }
        Ok(Self {
            shape_zyx,
            eval,
            _marker: PhantomData,
        })
    }
}

impl<T, F> TileSource<T> for FnTileSource<T, F>
where
    F: Fn(usize, usize, usize) -> T,
{
    #[inline]
    fn volume_shape_zyx(&self) -> [usize; 3] {
        self.shape_zyx
    }

    fn read_tile(&self, bounds: Bounds3d, out: &mut [T]) -> EngineResult<()> {
        validate_bounds_inside(bounds, self.shape_zyx, out.len())?;
        let mut dst = 0usize;
        for z in bounds.z.start..bounds.z.end {
            for y in bounds.y.start..bounds.y.end {
                for x in bounds.x.start..bounds.x.end {
                    out[dst] = (self.eval)(z, y, x);
                    dst += 1;
                }
            }
        }
        Ok(())
    }
}

/// In-memory flat [`TileSink`] for small/medium volumes and verification tests.
#[derive(Debug, Clone)]
pub struct VecTileSink<T> {
    data: Vec<T>,
    shape_zyx: [usize; 3],
}

impl<T: Copy + Default> VecTileSink<T> {
    /// Allocate a zero-initialized sink of shape `[nz, ny, nx]`.
    pub fn new(shape_zyx: [usize; 3]) -> EngineResult<Self> {
        let total = shape_zyx[0]
            .checked_mul(shape_zyx[1])
            .and_then(|zy| zy.checked_mul(shape_zyx[2]))
            .ok_or_else(|| {
                EngineError::InvalidInput(format!("shape {:?} overflows usize", shape_zyx))
            })?;
        if total == 0 {
            return Err(EngineError::EmptyData("VecTileSink shape is empty".into()));
        }
        Ok(Self {
            data: vec![T::default(); total],
            shape_zyx,
        })
    }

    /// Borrow the assembled flat `[z][y][x]` buffer.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Consume the sink and return the assembled flat buffer.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Volume dimensions `[nz, ny, nx]`.
    #[inline]
    pub const fn shape_zyx(&self) -> [usize; 3] {
        self.shape_zyx
    }
}

impl<T: Copy> TileSink<T> for VecTileSink<T> {
    fn write_tile(&mut self, bounds: Bounds3d, data: &[T]) -> EngineResult<()> {
        validate_bounds_inside(bounds, self.shape_zyx, data.len())?;
        let [_, ny, nx] = self.shape_zyx;
        let slice_stride = ny * nx;
        let tile_nx = bounds.x.len();
        let mut src_off = 0usize;
        for z in bounds.z.start..bounds.z.end {
            let z_base = z * slice_stride;
            for y in bounds.y.start..bounds.y.end {
                let dst_start = z_base + y * nx + bounds.x.start;
                self.data[dst_start..dst_start + tile_nx]
                    .copy_from_slice(&data[src_off..src_off + tile_nx]);
                src_off += tile_nx;
            }
        }
        Ok(())
    }
}

/// Callback-driven streaming [`TileSink`] that forwards each core tile without retaining
/// the full volume in memory.
pub struct FnTileSink<T, F> {
    callback: F,
    _marker: PhantomData<T>,
}

impl<T, F> FnTileSink<T, F>
where
    F: FnMut(Bounds3d, &[T]) -> EngineResult<()>,
{
    /// Wrap a streaming tile-write closure as a [`TileSink`].
    pub fn new(callback: F) -> Self {
        Self {
            callback,
            _marker: PhantomData,
        }
    }
}

impl<T, F> TileSink<T> for FnTileSink<T, F>
where
    F: FnMut(Bounds3d, &[T]) -> EngineResult<()>,
{
    fn write_tile(&mut self, bounds: Bounds3d, data: &[T]) -> EngineResult<()> {
        (self.callback)(bounds, data)
    }
}

fn validate_bounds_inside(
    bounds: Bounds3d,
    volume_shape_zyx: [usize; 3],
    buf_len: usize,
) -> EngineResult<()> {
    let expected = bounds.checked_voxels().ok_or_else(|| {
        EngineError::InvalidInput("tile bounds voxel count overflows usize".into())
    })?;
    if buf_len != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{:?} ({expected} voxels)", bounds.shape_zyx()),
            actual: buf_len.to_string(),
        });
    }
    if bounds.z.end > volume_shape_zyx[0]
        || bounds.y.end > volume_shape_zyx[1]
        || bounds.x.end > volume_shape_zyx[2]
        || bounds.z.start > bounds.z.end
        || bounds.y.start > bounds.y.end
        || bounds.x.start > bounds.x.end
    {
        return Err(EngineError::InvalidInput(format!(
            "bounds {:?} out of volume range {:?}",
            bounds, volume_shape_zyx
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Compact RLE Seam Strips & Union-Find
// ---------------------------------------------------------------------------

/// Run-length encoded label strip for bounded-RAM seam overlap matching.
#[derive(Debug, Clone, Default)]
struct RleStrip {
    /// `(label, run_length)` pairs; runs longer than `u32::MAX` are split automatically.
    runs: Vec<(u32, u32)>,
    total_voxels: usize,
}

impl RleStrip {
    fn new(total_voxels: usize) -> Self {
        Self {
            runs: Vec::new(),
            total_voxels,
        }
    }

    #[inline]
    fn push(&mut self, label: u32) {
        if let Some((last_lbl, last_len)) = self.runs.last_mut() {
            if *last_lbl == label && *last_len < u32::MAX {
                *last_len += 1;
                return;
            }
        }
        self.runs.push((label, 1));
    }

    /// Collapse all-zero strips to zero heap allocation.
    fn compact_if_empty(&mut self) {
        if self.runs.iter().all(|&(lbl, _)| lbl == 0) {
            self.runs.clear();
            self.runs.shrink_to_fit();
        }
    }

    #[inline]
    fn is_all_zero(&self) -> bool {
        self.runs.is_empty()
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.runs.capacity() * size_of::<(u32, u32)>()
    }
}

/// Deterministic disjoint-set Union-Find with path compression and union-by-rank.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[x] != root {
            let next = self.parent[x];
            self.parent[x] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            Ordering::Less => self.parent[ra] = rb,
            Ordering::Greater => self.parent[rb] = ra,
            Ordering::Equal => {
                // Canonical tie-breaker: smaller index stays root.
                if ra < rb {
                    self.parent[rb] = ra;
                    self.rank[ra] = self.rank[ra].saturating_add(1);
                } else {
                    self.parent[ra] = rb;
                    self.rank[rb] = self.rank[rb].saturating_add(1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Canonical Seam-Free Instance Stitching (`HaloInstanceStitcher`)
// ---------------------------------------------------------------------------

/// Per-tile ingestion telemetry returned by [`HaloInstanceStitcher::ingest_tile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileIngestSummary {
    pub tile_id: usize,
    /// Number of retained core-owning local instances in this tile.
    pub retained_instances: usize,
    /// Number of halo-only ghost instances discarded in this tile.
    pub discarded_ghosts: usize,
    /// Number of neighbor seam pairs resolved immediately upon ingesting this tile.
    pub seams_resolved: usize,
    /// Current heap bytes occupied by pending unresolved seam RLE strips.
    pub active_seam_bytes: usize,
}

/// Summary metadata for a canonical stitched global instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlobalInstanceSummary {
    /// Canonical dense global instance ID (`1..=num_objects`), ordered by
    /// `(min_z, min_y, min_x)` (tie-broken by lexicographically smallest voxel).
    pub global_id: u32,
    /// Exact total voxel count across all tiles' owned core regions.
    pub voxel_count: u64,
    /// Inclusive minimum bounding-box coordinate `[min_z, min_y, min_x]`.
    pub min_zyx: [usize; 3],
    /// Inclusive maximum bounding-box coordinate `[max_z, max_y, max_x]`.
    pub max_zyx: [usize; 3],
    /// Lexicographically smallest global voxel `[z, y, x]` belonging to this instance.
    pub first_voxel_zyx: [usize; 3],
    /// Exact global centroid `[cz, cy, cx]` in global voxel coordinates.
    pub centroid_zyx: [f64; 3],
    /// Number of distinct tiles contributing core voxels to this global instance.
    pub tile_count: usize,
}

/// Completed canonical instance stitching resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchResolution {
    plan: TileGridPlan,
    /// Total number of canonical global instances (`1..=num_objects`).
    pub num_objects: u32,
    /// Global instance summaries sorted by `global_id = 1..=num_objects`.
    pub objects: Vec<GlobalInstanceSummary>,
    /// Total halo-only ghost objects discarded across all tiles.
    pub discarded_ghosts: usize,
    /// Total matched seam edges across adjacent tile pairs.
    pub stitched_seam_pairs: usize,
    /// Peak heap bytes held in pending RLE seam strips during streaming ingestion.
    pub peak_seam_bytes: usize,
    /// Canonical lookup `(tile_id, local_label) -> global_id`.
    label_map: BTreeMap<(usize, u32), u32>,
}

impl StitchResolution {
    /// Map a `(tile_id, local_label)` pair to its canonical global `u32` ID (`0` for
    /// background or discarded halo-only ghosts).
    #[inline]
    pub fn remap_label(&self, tile_id: usize, local_label: u32) -> u32 {
        if local_label == 0 {
            return 0;
        }
        self.label_map
            .get(&(tile_id, local_label))
            .copied()
            .unwrap_or(0)
    }

    /// Crop the owned core region out of `halo_labels` for `tile_id` and write canonical
    /// global `u32` instance IDs into `out_core`.
    pub fn remap_core_tile(
        &self,
        tile_id: usize,
        halo_labels: &[u32],
        out_core: &mut [u32],
    ) -> EngineResult<()> {
        let tile = self
            .plan
            .tile(tile_id)
            .ok_or_else(|| EngineError::InvalidInput(format!("unknown tile_id {tile_id}")))?;
        let expected_halo = tile.halo_voxels();
        if halo_labels.len() != expected_halo {
            return Err(EngineError::DimensionMismatch {
                expected: format!("halo voxels {expected_halo}"),
                actual: halo_labels.len().to_string(),
            });
        }
        let expected_core = tile.core_voxels();
        if out_core.len() != expected_core {
            return Err(EngineError::DimensionMismatch {
                expected: format!("core voxels {expected_core}"),
                actual: out_core.len().to_string(),
            });
        }

        let [_, hy, hx] = tile.halo_shape_zyx();
        let [cz, cy, cx] = tile.core_shape_zyx();
        let [oz, oy, ox] = tile.core_offset_in_halo();
        let h_slice = hy * hx;

        // Cache per-tile remapping in a local table if small, or direct BTreeMap lookup.
        let mut dst = 0usize;
        for z in 0..cz {
            let hz_base = (oz + z) * h_slice;
            for y in 0..cy {
                let row_start = hz_base + (oy + y) * hx + ox;
                let row = &halo_labels[row_start..row_start + cx];
                for &lbl in row {
                    out_core[dst] = self.remap_label(tile_id, lbl);
                    dst += 1;
                }
            }
        }
        Ok(())
    }

    /// Remap a tile's core label slice in place from local IDs to canonical global IDs.
    pub fn remap_core_slice(&self, tile_id: usize, core_labels: &mut [u32]) {
        for lbl in core_labels.iter_mut() {
            *lbl = self.remap_label(tile_id, *lbl);
        }
    }

    /// Reference to the tiling plan used for this resolution.
    #[inline]
    pub fn plan(&self) -> &TileGridPlan {
        &self.plan
    }
}

#[derive(Debug, Clone)]
struct LocalLabelMeta {
    core_voxels: u64,
    core_min_zyx: [usize; 3],
    core_max_zyx: [usize; 3],
    core_first_voxel_zyx: [usize; 3],
    core_coord_sum_zyx: [u128; 3],
}

#[derive(Debug, Clone)]
struct LocalLabelAccum {
    core_voxels: u64,
    halo_only_voxels: u64,
    core_min_zyx: [usize; 3],
    core_max_zyx: [usize; 3],
    core_first_voxel_zyx: [usize; 3],
    core_coord_sum_zyx: [u128; 3],
    touches_internal_core_boundary: bool,
}

impl LocalLabelAccum {
    fn new() -> Self {
        Self {
            core_voxels: 0,
            halo_only_voxels: 0,
            core_min_zyx: [usize::MAX; 3],
            core_max_zyx: [0; 3],
            core_first_voxel_zyx: [usize::MAX; 3],
            core_coord_sum_zyx: [0; 3],
            touches_internal_core_boundary: false,
        }
    }

    #[inline]
    fn record_core(&mut self, gz: usize, gy: usize, gx: usize, on_internal_boundary: bool) {
        if self.core_voxels == 0 {
            self.core_first_voxel_zyx = [gz, gy, gx];
        }
        self.core_voxels += 1;
        if gz < self.core_min_zyx[0] {
            self.core_min_zyx[0] = gz;
        }
        if gy < self.core_min_zyx[1] {
            self.core_min_zyx[1] = gy;
        }
        if gx < self.core_min_zyx[2] {
            self.core_min_zyx[2] = gx;
        }
        if gz > self.core_max_zyx[0] {
            self.core_max_zyx[0] = gz;
        }
        if gy > self.core_max_zyx[1] {
            self.core_max_zyx[1] = gy;
        }
        if gx > self.core_max_zyx[2] {
            self.core_max_zyx[2] = gx;
        }
        self.core_coord_sum_zyx[0] += gz as u128;
        self.core_coord_sum_zyx[1] += gy as u128;
        self.core_coord_sum_zyx[2] += gx as u128;
        if on_internal_boundary {
            self.touches_internal_core_boundary = true;
        }
    }

    #[inline]
    fn record_halo_only(&mut self) {
        self.halo_only_voxels += 1;
    }
}

/// Out-of-core streaming instance stitcher resolving boundary-crossing objects across
/// 2D and 3D halo-padded tiles with 0-bit permutation invariance.
pub struct HaloInstanceStitcher {
    plan: TileGridPlan,
    ingested_tiles: BTreeSet<usize>,
    retained_instances: BTreeMap<(usize, u32), LocalLabelMeta>,
    /// Pending RLE seam strips keyed by canonical ordered neighbor pair `(lo_tile, hi_tile)`
    /// together with the tile ID that produced the stored strip.
    pending_seams: BTreeMap<(usize, usize), (usize, RleStrip)>,
    /// Canonical undirected seam match edges `((lo_tile, lo_lbl), (hi_tile, hi_lbl))`.
    seam_edges: BTreeSet<((usize, u32), (usize, u32))>,
    discarded_ghosts: usize,
    active_seam_bytes: usize,
    peak_seam_bytes: usize,
}

impl HaloInstanceStitcher {
    /// Create a new streaming instance stitcher for `plan`.
    pub fn new(plan: TileGridPlan) -> Self {
        Self {
            plan,
            ingested_tiles: BTreeSet::new(),
            retained_instances: BTreeMap::new(),
            pending_seams: BTreeMap::new(),
            seam_edges: BTreeSet::new(),
            discarded_ghosts: 0,
            active_seam_bytes: 0,
            peak_seam_bytes: 0,
        }
    }

    /// Number of tiles ingested so far.
    #[inline]
    pub fn ingested_count(&self) -> usize {
        self.ingested_tiles.len()
    }

    /// Current heap bytes occupied by unresolved RLE seam strips.
    #[inline]
    pub fn active_seam_bytes(&self) -> usize {
        self.active_seam_bytes
    }

    /// Peak heap bytes occupied by unresolved RLE seam strips so far.
    #[inline]
    pub fn peak_seam_bytes(&self) -> usize {
        self.peak_seam_bytes
    }

    /// Reference to the underlying [`TileGridPlan`].
    #[inline]
    pub fn plan(&self) -> &TileGridPlan {
        &self.plan
    }

    /// Ingest a single tile's halo-padded local label buffer (`0` = background, `> 0` = local
    /// instance IDs), immediately discarding halo-only ghosts and resolving any seams whose
    /// neighboring tile has already been ingested.
    pub fn ingest_tile(
        &mut self,
        tile_id: usize,
        halo_labels: &[u32],
    ) -> EngineResult<TileIngestSummary> {
        let tile = *self.plan.tile(tile_id).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "tile_id {tile_id} out of range (num_tiles={})",
                self.plan.num_tiles()
            ))
        })?;
        if self.ingested_tiles.contains(&tile_id) {
            return Err(EngineError::InvalidInput(format!(
                "tile_id {tile_id} has already been ingested"
            )));
        }
        let expected_voxels = tile.halo_voxels();
        if halo_labels.len() != expected_voxels {
            return Err(EngineError::DimensionMismatch {
                expected: format!(
                    "halo shape {:?} ({expected_voxels} voxels)",
                    tile.halo_shape_zyx()
                ),
                actual: halo_labels.len().to_string(),
            });
        }

        let [vol_z, vol_y, vol_x] = self.plan.volume_shape_zyx();
        let core = tile.core_bounds();
        let halo = tile.halo_bounds();
        let [hz, hy, hx] = tile.halo_shape_zyx();

        let has_minus_z = core.z.start > 0;
        let has_plus_z = core.z.end < vol_z;
        let has_minus_y = core.y.start > 0;
        let has_plus_y = core.y.end < vol_y;
        let has_minus_x = core.x.start > 0;
        let has_plus_x = core.x.end < vol_x;

        // Scan halo labels in canonical global row-major order (gz, gy, gx).
        let mut accums: BTreeMap<u32, LocalLabelAccum> = BTreeMap::new();
        let mut idx = 0usize;
        for lz in 0..hz {
            let gz = halo.z.start + lz;
            let in_cz = core.z.contains(gz);
            let bnd_z = (has_minus_z && gz == core.z.start) || (has_plus_z && gz + 1 == core.z.end);
            for ly in 0..hy {
                let gy = halo.y.start + ly;
                let in_cy = in_cz && core.y.contains(gy);
                let bnd_zy = bnd_z
                    || (has_minus_y && gy == core.y.start)
                    || (has_plus_y && gy + 1 == core.y.end);
                for lx in 0..hx {
                    let lbl = halo_labels[idx];
                    idx += 1;
                    if lbl == 0 {
                        continue;
                    }
                    let gx = halo.x.start + lx;
                    let acc = accums.entry(lbl).or_insert_with(LocalLabelAccum::new);
                    if in_cy && core.x.contains(gx) {
                        let on_bnd = bnd_zy
                            || (has_minus_x && gx == core.x.start)
                            || (has_plus_x && gx + 1 == core.x.end);
                        acc.record_core(gz, gy, gx, on_bnd);
                    } else {
                        acc.record_halo_only();
                    }
                }
            }
        }

        // Partition into retained core-owning instances vs. halo-only ghosts.
        let mut retained_this_tile = 0usize;
        let mut ghosts_this_tile = 0usize;
        let mut seam_eligible: BTreeSet<u32> = BTreeSet::new();

        for (lbl, acc) in accums {
            if acc.core_voxels == 0 {
                // Halo-only ghost object (zero voxels inside owned core region, centroid
                // outside owned core): discard completely.
                ghosts_this_tile += 1;
                continue;
            }
            retained_this_tile += 1;
            if acc.halo_only_voxels > 0 || acc.touches_internal_core_boundary {
                seam_eligible.insert(lbl);
            }
            self.retained_instances.insert(
                (tile_id, lbl),
                LocalLabelMeta {
                    core_voxels: acc.core_voxels,
                    core_min_zyx: acc.core_min_zyx,
                    core_max_zyx: acc.core_max_zyx,
                    core_first_voxel_zyx: acc.core_first_voxel_zyx,
                    core_coord_sum_zyx: acc.core_coord_sum_zyx,
                },
            );
        }
        self.discarded_ghosts += ghosts_this_tile;

        // Extract compact RLE seam strips for each 26-neighbor and match immediately when
        // both sides of a seam pair have arrived.
        let neighbors = self.plan.neighbors_26(tile_id);
        let mut seams_resolved = 0usize;
        let strategy = self.plan.config().seam_stitch_strategy;
        let min_iou = self.plan.config().min_seam_iou;

        for nb_id in neighbors {
            let nb_tile = self.plan.tiles()[nb_id];
            let my_box = seam_extraction_box(&tile, &nb_tile);
            let strip = extract_rle_strip(&tile, halo_labels, my_box, &seam_eligible);
            let pair_key = if tile_id < nb_id {
                (tile_id, nb_id)
            } else {
                (nb_id, tile_id)
            };

            if let Some((other_id, other_strip)) = self.pending_seams.remove(&pair_key) {
                self.active_seam_bytes = self
                    .active_seam_bytes
                    .saturating_sub(other_strip.heap_bytes());
                let (lo_strip, hi_strip) = if tile_id < other_id {
                    (&strip, &other_strip)
                } else {
                    (&other_strip, &strip)
                };
                match_seam_strips(
                    pair_key.0,
                    pair_key.1,
                    lo_strip,
                    hi_strip,
                    strategy,
                    min_iou,
                    &mut self.seam_edges,
                );
                seams_resolved += 1;
                // Both strips drop here immediately, freeing seam RAM.
            } else {
                let bytes = strip.heap_bytes();
                self.active_seam_bytes += bytes;
                if self.active_seam_bytes > self.peak_seam_bytes {
                    self.peak_seam_bytes = self.active_seam_bytes;
                }
                self.pending_seams.insert(pair_key, (tile_id, strip));
            }
        }

        self.ingested_tiles.insert(tile_id);

        Ok(TileIngestSummary {
            tile_id,
            retained_instances: retained_this_tile,
            discarded_ghosts: ghosts_this_tile,
            seams_resolved,
            active_seam_bytes: self.active_seam_bytes,
        })
    }

    /// Ingest a batch of `(tile_id, halo_labels)` pairs sequentially in the provided order.
    pub fn ingest_batch(
        &mut self,
        tiles: &[(usize, &[u32])],
    ) -> EngineResult<Vec<TileIngestSummary>> {
        let mut summaries = Vec::with_capacity(tiles.len());
        for &(tile_id, halo_labels) in tiles {
            summaries.push(self.ingest_tile(tile_id, halo_labels)?);
        }
        Ok(summaries)
    }

    /// Finalize transitive Union-Find stitching across all tiles and assign canonical
    /// global `u32` IDs sorted by `(min_z, min_y, min_x)`.
    pub fn finalize(self) -> EngineResult<StitchResolution> {
        let expected_tiles = self.plan.num_tiles();
        if self.ingested_tiles.len() != expected_tiles {
            return Err(EngineError::InvalidInput(format!(
                "cannot finalize stitcher: ingested {} of {expected_tiles} tiles",
                self.ingested_tiles.len()
            )));
        }

        let keys: Vec<(usize, u32)> = self.retained_instances.keys().copied().collect();
        let key_to_idx: BTreeMap<(usize, u32), usize> =
            keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();

        let mut uf = UnionFind::new(keys.len());
        for &(u_key, v_key) in &self.seam_edges {
            if let (Some(&ui), Some(&vi)) = (key_to_idx.get(&u_key), key_to_idx.get(&v_key)) {
                uf.union(ui, vi);
            }
        }

        struct CompAccum {
            voxel_count: u64,
            min_zyx: [usize; 3],
            max_zyx: [usize; 3],
            first_voxel_zyx: [usize; 3],
            coord_sum_zyx: [u128; 3],
            tile_ids: BTreeSet<usize>,
            members: Vec<(usize, u32)>,
        }

        let mut components: BTreeMap<usize, CompAccum> = BTreeMap::new();
        for (idx, &key) in keys.iter().enumerate() {
            let root = uf.find(idx);
            let meta = &self.retained_instances[&key];
            let entry = components.entry(root).or_insert_with(|| CompAccum {
                voxel_count: 0,
                min_zyx: [usize::MAX; 3],
                max_zyx: [0; 3],
                first_voxel_zyx: [usize::MAX; 3],
                coord_sum_zyx: [0; 3],
                tile_ids: BTreeSet::new(),
                members: Vec::new(),
            });
            entry.voxel_count += meta.core_voxels;
            for d in 0..3 {
                if meta.core_min_zyx[d] < entry.min_zyx[d] {
                    entry.min_zyx[d] = meta.core_min_zyx[d];
                }
                if meta.core_max_zyx[d] > entry.max_zyx[d] {
                    entry.max_zyx[d] = meta.core_max_zyx[d];
                }
                entry.coord_sum_zyx[d] += meta.core_coord_sum_zyx[d];
            }
            if meta.core_first_voxel_zyx < entry.first_voxel_zyx {
                entry.first_voxel_zyx = meta.core_first_voxel_zyx;
            }
            entry.tile_ids.insert(key.0);
            entry.members.push(key);
        }

        // Canonical strict total ordering: primary `(min_z, min_y, min_x)`, tie-broken by
        // unique lexicographically smallest voxel `(first_z, first_y, first_x)`.
        let mut ordered: Vec<CompAccum> = components.into_values().collect();
        ordered.sort_by(|a, b| {
            a.min_zyx
                .cmp(&b.min_zyx)
                .then_with(|| a.first_voxel_zyx.cmp(&b.first_voxel_zyx))
        });

        if ordered.len() > u32::MAX as usize {
            return Err(EngineError::NumericalError(format!(
                "global instance count ({}) exceeds u32::MAX",
                ordered.len()
            )));
        }

        let mut label_map: BTreeMap<(usize, u32), u32> = BTreeMap::new();
        let mut objects = Vec::with_capacity(ordered.len());

        for (rank, comp) in ordered.into_iter().enumerate() {
            let global_id = (rank + 1) as u32;
            for member in comp.members {
                label_map.insert(member, global_id);
            }
            let denom = comp.voxel_count as f64;
            let centroid_zyx = [
                (comp.coord_sum_zyx[0] as f64) / denom,
                (comp.coord_sum_zyx[1] as f64) / denom,
                (comp.coord_sum_zyx[2] as f64) / denom,
            ];
            objects.push(GlobalInstanceSummary {
                global_id,
                voxel_count: comp.voxel_count,
                min_zyx: comp.min_zyx,
                max_zyx: comp.max_zyx,
                first_voxel_zyx: comp.first_voxel_zyx,
                centroid_zyx,
                tile_count: comp.tile_ids.len(),
            });
        }

        Ok(StitchResolution {
            plan: self.plan,
            num_objects: objects.len() as u32,
            objects,
            discarded_ghosts: self.discarded_ghosts,
            stitched_seam_pairs: self.seam_edges.len(),
            peak_seam_bytes: self.peak_seam_bytes,
            label_map,
        })
    }
}

/// Compute the 3D extraction box inside `me.halo_bounds()` that aligns 1-to-1 with
/// `other.halo_bounds()` (either their exact halo intersection, or 1-voxel abutting
/// slices along any zero-halo seam axis).
fn seam_extraction_box(me: &TileSpec, other: &TileSpec) -> Bounds3d {
    let my_halo = me.halo_bounds();
    let nb_halo = other.halo_bounds();
    let mut axes = [AxisRange::new(0, 0); 3];
    for (d, slot) in axes.iter_mut().enumerate() {
        let a = my_halo.axis(d);
        let b = nb_halo.axis(d);
        *slot = if let Some(inter) = a.intersect(&b) {
            inter
        } else if a.end == b.start {
            AxisRange::new(a.end - 1, a.end)
        } else {
            AxisRange::new(a.start, a.start + 1)
        };
    }
    Bounds3d::new(axes[0], axes[1], axes[2])
}

fn extract_rle_strip(
    tile: &TileSpec,
    halo_labels: &[u32],
    box3d: Bounds3d,
    seam_eligible: &BTreeSet<u32>,
) -> RleStrip {
    let total = box3d.voxels();
    if seam_eligible.is_empty() || total == 0 {
        return RleStrip::new(total);
    }
    let halo = tile.halo_bounds();
    let [_, hy, hx] = tile.halo_shape_zyx();
    let h_slice = hy * hx;
    let mut strip = RleStrip::new(total);
    for gz in box3d.z.start..box3d.z.end {
        let lz_base = (gz - halo.z.start) * h_slice;
        for gy in box3d.y.start..box3d.y.end {
            let row_base = lz_base + (gy - halo.y.start) * hx + (box3d.x.start - halo.x.start);
            let row = &halo_labels[row_base..row_base + box3d.x.len()];
            for &lbl in row {
                let emitted = if lbl != 0 && seam_eligible.contains(&lbl) {
                    lbl
                } else {
                    0
                };
                strip.push(emitted);
            }
        }
    }
    strip.compact_if_empty();
    strip
}

type SeamEdge = ((usize, u32), (usize, u32));

/// Lockstep RLE overlap comparison between canonical `(lo_tile < hi_tile)` seam strips.
fn match_seam_strips(
    lo_tile: usize,
    hi_tile: usize,
    lo_strip: &RleStrip,
    hi_strip: &RleStrip,
    strategy: SeamStitchStrategy,
    min_seam_iou: f64,
    seam_edges: &mut BTreeSet<SeamEdge>,
) {
    if lo_strip.is_all_zero() || hi_strip.is_all_zero() || lo_strip.total_voxels == 0 {
        return;
    }

    let mut area_lo: BTreeMap<u32, u64> = BTreeMap::new();
    let mut area_hi: BTreeMap<u32, u64> = BTreeMap::new();
    let mut inter: BTreeMap<(u32, u32), u64> = BTreeMap::new();

    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut rem_a = lo_strip.runs.first().map_or(0u32, |r| r.1);
    let mut rem_b = hi_strip.runs.first().map_or(0u32, |r| r.1);

    while ia < lo_strip.runs.len() && ib < hi_strip.runs.len() {
        let la = lo_strip.runs[ia].0;
        let lb = hi_strip.runs[ib].0;
        let step = rem_a.min(rem_b);
        let step_u64 = step as u64;

        if la != 0 {
            *area_lo.entry(la).or_insert(0) += step_u64;
        }
        if lb != 0 {
            *area_hi.entry(lb).or_insert(0) += step_u64;
        }
        if la != 0 && lb != 0 {
            *inter.entry((la, lb)).or_insert(0) += step_u64;
        }

        rem_a -= step;
        rem_b -= step;
        if rem_a == 0 {
            ia += 1;
            if ia < lo_strip.runs.len() {
                rem_a = lo_strip.runs[ia].1;
            }
        }
        if rem_b == 0 {
            ib += 1;
            if ib < hi_strip.runs.len() {
                rem_b = hi_strip.runs[ib].1;
            }
        }
    }

    match strategy {
        SeamStitchStrategy::ContactUnionFind => {
            for (&(la, lb), &inter_vox) in &inter {
                if inter_vox > 0 {
                    seam_edges.insert(((lo_tile, la), (hi_tile, lb)));
                }
            }
        }
        SeamStitchStrategy::OverlapIouUnionFind => {
            for (&(la, lb), &inter_vox) in &inter {
                let union_vox = area_lo[&la] + area_hi[&lb] - inter_vox;
                if union_vox > 0 && (inter_vox as f64) / (union_vox as f64) >= min_seam_iou {
                    seam_edges.insert(((lo_tile, la), (hi_tile, lb)));
                }
            }
        }
        SeamStitchStrategy::MutualBestIou => {
            // Exact rational IoU comparison via u128 cross-multiplication:
            // inter1 / union1 vs inter2 / union2.
            let mut best_for_lo: BTreeMap<u32, (u32, u64, u64)> = BTreeMap::new();
            let mut best_for_hi: BTreeMap<u32, (u32, u64, u64)> = BTreeMap::new();

            for (&(la, lb), &inter_vox) in &inter {
                let union_vox = area_lo[&la] + area_hi[&lb] - inter_vox;
                if union_vox == 0 || (inter_vox as f64) / (union_vox as f64) < min_seam_iou {
                    continue;
                }
                update_best_match(&mut best_for_lo, la, lb, inter_vox, union_vox);
                update_best_match(&mut best_for_hi, lb, la, inter_vox, union_vox);
            }

            for (&la, &(best_lb, _, _)) in &best_for_lo {
                if let Some(&(best_la_back, _, _)) = best_for_hi.get(&best_lb) {
                    if best_la_back == la {
                        seam_edges.insert(((lo_tile, la), (hi_tile, best_lb)));
                    }
                }
            }
        }
    }
}

fn update_best_match(
    best_map: &mut BTreeMap<u32, (u32, u64, u64)>,
    src: u32,
    cand: u32,
    inter: u64,
    union: u64,
) {
    match best_map.get_mut(&src) {
        None => {
            best_map.insert(src, (cand, inter, union));
        }
        Some(cur) => {
            let lhs = (inter as u128) * (cur.2 as u128);
            let rhs = (cur.1 as u128) * (union as u128);
            let better = match lhs.cmp(&rhs) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => inter > cur.1 || (inter == cur.1 && cand < cur.0),
            };
            if better {
                *cur = (cand, inter, union);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Continuous Field Blending (`HaloFieldExecutor`)
// ---------------------------------------------------------------------------

/// Overlap blending strategy for continuous scalar fields (`f64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldBlendMode {
    /// Crop strictly to each tile's owned core region (exact for finite-support operators
    /// whose kernel radius is `<= halo`).
    ExactCrop,
    /// Separable 3D partition-of-unity linear ramp feathering across every internal tile
    /// seam (eliminates seam discontinuities for global/iterative operators such as
    /// deconvolution or per-tile shading correction).
    #[default]
    LinearFeather,
}

/// Execution telemetry returned by [`HaloFieldExecutor::execute`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldExecutionReport {
    pub tiles_processed: usize,
    pub tiles_written: usize,
    pub blend_mode: FieldBlendMode,
    pub effective_feather_zyx: [usize; 3],
    pub peak_pending_bytes: usize,
}

/// 1D seam feathering geometry along a single volume axis.
#[derive(Debug, Clone)]
struct AxisFeatherTable {
    grid_count: usize,
    /// Seam position `S = core_end(s) = core_start(s + 1)` for `s in 0..grid_count - 1`.
    seam_pos: Vec<usize>,
    /// Ramp half-width extending left into tile `s` from `seam_pos[s]`.
    r_left: Vec<usize>,
    /// Ramp half-width extending right into tile `s + 1` from `seam_pos[s]`.
    r_right: Vec<usize>,
    /// Effective feather support `[f_start, f_end)` for each tile `g in 0..grid_count`.
    support: Vec<AxisRange>,
}

impl AxisFeatherTable {
    fn build(
        dim: usize,
        tile_len: usize,
        halo_len: usize,
        grid_count: usize,
        feather_len: usize,
        blend_mode: FieldBlendMode,
    ) -> Self {
        let mut core = Vec::with_capacity(grid_count);
        let mut halo = Vec::with_capacity(grid_count);
        for g in 0..grid_count {
            let (c, h) = axis_core_and_halo(g, dim, tile_len, halo_len);
            core.push(c);
            halo.push(h);
        }

        let num_seams = grid_count.saturating_sub(1);
        let mut seam_pos = Vec::with_capacity(num_seams);
        let mut r_left = Vec::with_capacity(num_seams);
        let mut r_right = Vec::with_capacity(num_seams);

        for s in 0..num_seams {
            let pos = core[s].end;
            seam_pos.push(pos);
            if blend_mode == FieldBlendMode::ExactCrop || feather_len == 0 {
                r_left.push(0);
                r_right.push(0);
                continue;
            }
            let left_core_cap = if s == 0 {
                core[s].len()
            } else {
                core[s].len() / 2
            };
            let right_core_cap = if s + 1 == grid_count - 1 {
                core[s + 1].len()
            } else {
                core[s + 1].len() / 2
            };
            let left_halo_cap = pos.saturating_sub(halo[s + 1].start);
            let right_halo_cap = halo[s].end.saturating_sub(pos);

            r_left.push(feather_len.min(left_core_cap).min(left_halo_cap));
            r_right.push(feather_len.min(right_core_cap).min(right_halo_cap));
        }

        let mut support = Vec::with_capacity(grid_count);
        for g in 0..grid_count {
            let f_start = if g == 0 {
                core[g].start
            } else {
                seam_pos[g - 1] - r_left[g - 1]
            };
            let f_end = if g + 1 == grid_count {
                core[g].end
            } else {
                seam_pos[g] + r_right[g]
            };
            support.push(AxisRange::new(f_start, f_end));
        }

        Self {
            grid_count,
            seam_pos,
            r_left,
            r_right,
            support,
        }
    }

    /// Evaluate exact partition-of-unity 1D weight for tile `g` at global coordinate `coord`
    /// inside `self.support[g]`.
    #[inline]
    fn weight(&self, g: usize, coord: usize) -> f64 {
        if g > 0 {
            let s = g - 1;
            let span = self.r_left[s] + self.r_right[s];
            if span > 0 && coord < self.seam_pos[s] + self.r_right[s] {
                let ramp_start = (self.seam_pos[s] - self.r_left[s]) as f64;
                return ((coord as f64 + 0.5) - ramp_start) / (span as f64);
            }
        }
        if g + 1 < self.grid_count {
            let s = g;
            let span = self.r_left[s] + self.r_right[s];
            if span > 0 && coord >= self.seam_pos[s] - self.r_left[s] {
                let ramp_end = (self.seam_pos[s] + self.r_right[s]) as f64;
                return (ramp_end - (coord as f64 + 0.5)) / (span as f64);
            }
        }
        1.0
    }
}

struct FeatherPatch {
    bounds: Bounds3d,
    values: Vec<f64>,
}

impl FeatherPatch {
    #[inline]
    fn heap_bytes(&self) -> usize {
        self.values.capacity() * size_of::<f64>()
    }
}

/// Out-of-core continuous field executor supporting halo-padded exact cropping and
/// separable 3D linear feathering with 0-bit permutation invariance.
#[derive(Debug, Clone)]
pub struct HaloFieldExecutor {
    plan: TileGridPlan,
    blend_mode: FieldBlendMode,
    feather_zyx: [usize; 3],
    axis_tables: [AxisFeatherTable; 3],
}

impl HaloFieldExecutor {
    /// Create a continuous field executor using `plan.config().halo_zyx` as the default
    /// feather width (automatically clamped per seam to prevent multi-seam collisions).
    pub fn new(plan: TileGridPlan, blend_mode: FieldBlendMode) -> Self {
        let feather_zyx = match blend_mode {
            FieldBlendMode::ExactCrop => [0, 0, 0],
            FieldBlendMode::LinearFeather => plan.config().halo_zyx,
        };
        let axis_tables = build_axis_feather_tables(&plan, feather_zyx, blend_mode);
        Self {
            plan,
            blend_mode,
            feather_zyx,
            axis_tables,
        }
    }

    /// Override the linear feather width `[fz, fy, fx]` (each axis must be `<= halo_zyx[d]`).
    pub fn with_feather_zyx(mut self, feather_zyx: [usize; 3]) -> EngineResult<Self> {
        let halo = self.plan.config().halo_zyx;
        for d in 0..3 {
            if feather_zyx[d] > halo[d] {
                return Err(EngineError::InvalidInput(format!(
                    "feather_zyx[{d}] ({}) cannot exceed halo_zyx[{d}] ({})",
                    feather_zyx[d], halo[d]
                )));
            }
        }
        self.feather_zyx = feather_zyx;
        self.axis_tables = build_axis_feather_tables(&self.plan, feather_zyx, self.blend_mode);
        Ok(self)
    }

    /// Active blending mode.
    #[inline]
    pub const fn blend_mode(&self) -> FieldBlendMode {
        self.blend_mode
    }

    /// Configured feather width `[fz, fy, fx]`.
    #[inline]
    pub const fn feather_zyx(&self) -> [usize; 3] {
        self.feather_zyx
    }

    /// Underlying tile grid plan.
    #[inline]
    pub const fn plan(&self) -> &TileGridPlan {
        &self.plan
    }

    /// Feather support bounding box for `tile_id`.
    pub fn feather_bounds(&self, tile_id: usize) -> Option<Bounds3d> {
        let tile = self.plan.tile(tile_id)?;
        let [gz, gy, gx] = tile.grid_coord;
        Some(Bounds3d::new(
            self.axis_tables[0].support[gz],
            self.axis_tables[1].support[gy],
            self.axis_tables[2].support[gx],
        ))
    }

    /// Execute a continuous halo-padded scalar operator in canonical tile order.
    pub fn execute<S, K, F>(
        &self,
        source: &S,
        sink: &mut K,
        operator: F,
    ) -> EngineResult<FieldExecutionReport>
    where
        S: TileSource<f64>,
        K: TileSink<f64>,
        F: FnMut(&TileSpec, &[f64]) -> EngineResult<Vec<f64>>,
    {
        let order: Vec<usize> = (0..self.plan.num_tiles()).collect();
        self.execute_in_order(&order, source, sink, operator)
    }

    /// Execute a continuous halo-padded scalar operator in an arbitrary tile permutation
    /// `tile_order`, producing 0-bit identical output regardless of order.
    pub fn execute_in_order<S, K, F>(
        &self,
        tile_order: &[usize],
        source: &S,
        sink: &mut K,
        mut operator: F,
    ) -> EngineResult<FieldExecutionReport>
    where
        S: TileSource<f64>,
        K: TileSink<f64>,
        F: FnMut(&TileSpec, &[f64]) -> EngineResult<Vec<f64>>,
    {
        self.plan.validate_tile_order(tile_order)?;
        if source.volume_shape_zyx() != self.plan.volume_shape_zyx() {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{:?}", self.plan.volume_shape_zyx()),
                actual: format!("{:?}", source.volume_shape_zyx()),
            });
        }
        // Single-tile working set: 1 f64 input halo + 1 f64 output halo = 16 B/voxel.
        self.plan
            .verify_runtime_memory_budget(2 * size_of::<f64>())?;

        let n_tiles = self.plan.num_tiles();
        let mut expected_contributors = vec![0usize; n_tiles];
        for (u, slot) in expected_contributors.iter_mut().enumerate().take(n_tiles) {
            let u_core = self.plan.tiles()[u].core_bounds();
            let mut count = 1usize; // self always contributes
            for nb in self.plan.neighbors_26(u) {
                if let Some(fbox) = self.feather_bounds(nb) {
                    if u_core.intersect(&fbox).is_some() {
                        count += 1;
                    }
                }
            }
            *slot = count;
        }

        let mut halo_in = vec![0.0f64; self.plan.max_tile_halo_voxels()];
        let mut pending: BTreeMap<usize, BTreeMap<usize, FeatherPatch>> = BTreeMap::new();
        let mut active_pending_bytes = 0usize;
        let mut peak_pending_bytes = 0usize;
        let mut tiles_written = 0usize;

        for &t in tile_order {
            let tile = self.plan.tiles()[t];
            let halo_vox = tile.halo_voxels();
            let in_slice = &mut halo_in[..halo_vox];
            source.read_tile(tile.halo_bounds(), in_slice)?;
            let halo_out = operator(&tile, in_slice)?;
            if halo_out.len() != halo_vox {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("operator output length {halo_vox}"),
                    actual: halo_out.len().to_string(),
                });
            }

            // Fast path when no blending is needed for this tile or its neighbors.
            if self.blend_mode == FieldBlendMode::ExactCrop
                || (self.feather_zyx == [0, 0, 0] && expected_contributors[t] == 1)
            {
                let core_out = crop_halo_f64(&tile, &halo_out);
                sink.write_tile(tile.core_bounds(), &core_out)?;
                tiles_written += 1;
                continue;
            }

            let t_feather = self.feather_bounds(t).unwrap_or_else(|| tile.core_bounds());
            let mut targets = Vec::with_capacity(27);
            targets.push(t);
            for nb in self.plan.neighbors_26(t) {
                targets.push(nb);
            }

            for u in targets {
                let u_core = self.plan.tiles()[u].core_bounds();
                let Some(patch_bounds) = u_core.intersect(&t_feather) else {
                    continue;
                };
                let patch = extract_f64_patch(&tile, &halo_out, patch_bounds);
                active_pending_bytes += patch.heap_bytes();
                if active_pending_bytes > peak_pending_bytes {
                    peak_pending_bytes = active_pending_bytes;
                }
                pending.entry(u).or_default().insert(t, patch);

                if pending[&u].len() == expected_contributors[u] {
                    let patches = pending.remove(&u).expect("checked present");
                    for p in patches.values() {
                        active_pending_bytes = active_pending_bytes.saturating_sub(p.heap_bytes());
                    }
                    let blended = self.blend_core_tile(u, &patches);
                    sink.write_tile(u_core, &blended)?;
                    tiles_written += 1;
                }
            }
        }

        debug_assert!(pending.is_empty(), "all pending feather tiles must flush");
        Ok(FieldExecutionReport {
            tiles_processed: n_tiles,
            tiles_written,
            blend_mode: self.blend_mode,
            effective_feather_zyx: self.feather_zyx,
            peak_pending_bytes,
        })
    }

    fn blend_core_tile(
        &self,
        target_tile_id: usize,
        patches: &BTreeMap<usize, FeatherPatch>,
    ) -> Vec<f64> {
        let target_tile = self.plan.tiles()[target_tile_id];
        let core = target_tile.core_bounds();
        let [_, cy, cx] = target_tile.core_shape_zyx();
        let c_slice = cy * cx;
        let core_vox = target_tile.core_voxels();

        if patches.len() == 1 {
            if let Some(only) = patches.get(&target_tile_id) {
                if only.bounds == core {
                    return only.values.clone();
                }
            }
        }

        let mut num_acc = vec![NeumaierSum::new(); core_vox];
        let mut den_acc = vec![NeumaierSum::new(); core_vox];

        // Iterate in strictly ascending canonical contributor tile_id order (BTreeMap).
        for (&src_tile_id, patch) in patches {
            let [sgz, sgy, sgx] = self.plan.tiles()[src_tile_id].grid_coord;
            let pb = patch.bounds;
            let [pz, py, px] = pb.shape_zyx();

            let wz_vec: Vec<f64> = (0..pz)
                .map(|dz| self.axis_tables[0].weight(sgz, pb.z.start + dz))
                .collect();
            let wy_vec: Vec<f64> = (0..py)
                .map(|dy| self.axis_tables[1].weight(sgy, pb.y.start + dy))
                .collect();
            let wx_vec: Vec<f64> = (0..px)
                .map(|dx| self.axis_tables[2].weight(sgx, pb.x.start + dx))
                .collect();

            let mut src_idx = 0usize;
            for (dz, &wz) in wz_vec.iter().enumerate().take(pz) {
                let dst_z_base = (pb.z.start + dz - core.z.start) * c_slice;
                for (dy, &wy) in wy_vec.iter().enumerate().take(py) {
                    let wzy = wz * wy;
                    let dst_y_base = dst_z_base + (pb.y.start + dy - core.y.start) * cx;
                    let x_off = pb.x.start - core.x.start;
                    for (dx, &wx) in wx_vec.iter().enumerate() {
                        let w = wzy * wx;
                        let dst_idx = dst_y_base + x_off + dx;
                        num_acc[dst_idx].add(w * patch.values[src_idx]);
                        den_acc[dst_idx].add(w);
                        src_idx += 1;
                    }
                }
            }
        }

        let mut out = vec![0.0f64; core_vox];
        for i in 0..core_vox {
            let w_sum = den_acc[i].total();
            out[i] = if w_sum > 0.0 {
                num_acc[i].total() / w_sum
            } else {
                0.0
            };
        }
        out
    }
}

fn build_axis_feather_tables(
    plan: &TileGridPlan,
    feather_zyx: [usize; 3],
    blend_mode: FieldBlendMode,
) -> [AxisFeatherTable; 3] {
    let vol = plan.volume_shape_zyx();
    let tile = plan.config().tile_shape_zyx;
    let halo = plan.config().halo_zyx;
    let grid = plan.grid_shape_zyx();
    [
        AxisFeatherTable::build(
            vol[0],
            tile[0],
            halo[0],
            grid[0],
            feather_zyx[0],
            blend_mode,
        ),
        AxisFeatherTable::build(
            vol[1],
            tile[1],
            halo[1],
            grid[1],
            feather_zyx[1],
            blend_mode,
        ),
        AxisFeatherTable::build(
            vol[2],
            tile[2],
            halo[2],
            grid[2],
            feather_zyx[2],
            blend_mode,
        ),
    ]
}

fn crop_halo_f64(tile: &TileSpec, halo_out: &[f64]) -> Vec<f64> {
    let [_, hy, hx] = tile.halo_shape_zyx();
    let [cz, cy, cx] = tile.core_shape_zyx();
    let [oz, oy, ox] = tile.core_offset_in_halo();
    let h_slice = hy * hx;
    let mut out = vec![0.0f64; tile.core_voxels()];
    let mut dst = 0usize;
    for z in 0..cz {
        let z_base = (oz + z) * h_slice;
        for y in 0..cy {
            let src_start = z_base + (oy + y) * hx + ox;
            out[dst..dst + cx].copy_from_slice(&halo_out[src_start..src_start + cx]);
            dst += cx;
        }
    }
    out
}

fn extract_f64_patch(tile: &TileSpec, halo_out: &[f64], patch_bounds: Bounds3d) -> FeatherPatch {
    let halo = tile.halo_bounds();
    let [_, hy, hx] = tile.halo_shape_zyx();
    let h_slice = hy * hx;
    let px = patch_bounds.x.len();
    let mut values = vec![0.0f64; patch_bounds.voxels()];
    let mut dst = 0usize;
    for gz in patch_bounds.z.start..patch_bounds.z.end {
        let z_base = (gz - halo.z.start) * h_slice;
        for gy in patch_bounds.y.start..patch_bounds.y.end {
            let src_start =
                z_base + (gy - halo.y.start) * hx + (patch_bounds.x.start - halo.x.start);
            values[dst..dst + px].copy_from_slice(&halo_out[src_start..src_start + px]);
            dst += px;
        }
    }
    FeatherPatch {
        bounds: patch_bounds,
        values,
    }
}

// ---------------------------------------------------------------------------
// 7. Unified Top-Level `HaloTiledExecutor`
// ---------------------------------------------------------------------------

/// Summary report returned by [`HaloTiledExecutor::execute_instance_segmentation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchExecutionReport {
    pub tiles_processed: usize,
    pub resolution: StitchResolution,
}

/// Unified deterministic out-of-core executor orchestrating halo-padded tiled
/// instance segmentation ([`HaloInstanceStitcher`]) and continuous field blending
/// ([`HaloFieldExecutor`]) under strict bounded RAM.
#[derive(Debug, Clone)]
pub struct HaloTiledExecutor {
    plan: TileGridPlan,
}

impl HaloTiledExecutor {
    /// Validate configuration and construct a [`HaloTiledExecutor`] for `volume_shape_zyx`.
    pub fn new(volume_shape_zyx: [usize; 3], config: HaloTileConfig) -> EngineResult<Self> {
        let plan = TileGridPlan::plan(volume_shape_zyx, config)?;
        Ok(Self { plan })
    }

    /// Construct a [`HaloTiledExecutor`] from a precomputed [`TileGridPlan`].
    #[inline]
    pub fn from_plan(plan: TileGridPlan) -> Self {
        Self { plan }
    }

    /// Access the validated [`TileGridPlan`].
    #[inline]
    pub const fn plan(&self) -> &TileGridPlan {
        &self.plan
    }

    /// Create a low-level streaming [`HaloInstanceStitcher`] for manual/batched ingestion.
    #[inline]
    pub fn new_instance_stitcher(&self) -> HaloInstanceStitcher {
        HaloInstanceStitcher::new(self.plan.clone())
    }

    /// Create a [`HaloFieldExecutor`] with the requested blending mode.
    #[inline]
    pub fn new_field_executor(&self, blend_mode: FieldBlendMode) -> HaloFieldExecutor {
        HaloFieldExecutor::new(self.plan.clone(), blend_mode)
    }

    /// Execute two-pass out-of-core tiled instance segmentation in canonical tile order
    /// without ever allocating the full volume in RAM.
    ///
    /// - **Pass 1**: streams each halo tile from `source`, runs `segment_tile`, extracts
    ///   compact RLE seam strips and core metadata into [`HaloInstanceStitcher`], and drops
    ///   tile buffers immediately.
    /// - **Finalize**: resolves transitive seam Union-Find and assigns canonical global
    ///   `u32` IDs sorted by `(min_z, min_y, min_x)`.
    /// - **Pass 2**: streams each tile, remaps owned core pixels to canonical global IDs
    ///   (discarding halo-only ghosts), and writes core tiles to `sink`.
    pub fn execute_instance_segmentation<T, S, K, F>(
        &self,
        source: &S,
        sink: &mut K,
        segment_tile: F,
    ) -> EngineResult<StitchExecutionReport>
    where
        T: Copy + Default,
        S: TileSource<T>,
        K: TileSink<u32>,
        F: FnMut(&TileSpec, &[T]) -> EngineResult<Vec<u32>>,
    {
        let order: Vec<usize> = (0..self.plan.num_tiles()).collect();
        self.execute_instance_segmentation_in_order(&order, source, sink, segment_tile)
    }

    /// Execute two-pass out-of-core tiled instance segmentation following an explicit
    /// permutation `tile_order` of `0..num_tiles`. Output global labels are 0-bit
    /// identical across all permutations.
    pub fn execute_instance_segmentation_in_order<T, S, K, F>(
        &self,
        tile_order: &[usize],
        source: &S,
        sink: &mut K,
        mut segment_tile: F,
    ) -> EngineResult<StitchExecutionReport>
    where
        T: Copy + Default,
        S: TileSource<T>,
        K: TileSink<u32>,
        F: FnMut(&TileSpec, &[T]) -> EngineResult<Vec<u32>>,
    {
        self.plan.validate_tile_order(tile_order)?;
        if source.volume_shape_zyx() != self.plan.volume_shape_zyx() {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{:?}", self.plan.volume_shape_zyx()),
                actual: format!("{:?}", source.volume_shape_zyx()),
            });
        }
        // Verify runtime single-tile working set: input T halo + u32 output halo.
        let runtime_bpv = size_of::<T>().saturating_add(size_of::<u32>());
        self.plan.verify_runtime_memory_budget(runtime_bpv)?;

        let mut halo_in = vec![T::default(); self.plan.max_tile_halo_voxels()];
        let mut stitcher = HaloInstanceStitcher::new(self.plan.clone());

        // Pass 1: streaming segmentation + bounded-RAM seam resolution.
        for &tile_id in tile_order {
            let tile = self.plan.tiles()[tile_id];
            let hvox = tile.halo_voxels();
            let in_slice = &mut halo_in[..hvox];
            source.read_tile(tile.halo_bounds(), in_slice)?;
            let local_labels = segment_tile(&tile, in_slice)?;
            stitcher.ingest_tile(tile_id, &local_labels)?;
        }

        let resolution = stitcher.finalize()?;

        // Pass 2: streaming canonical global relabeling & core tile write-out.
        let max_core_vox = self
            .plan
            .tiles()
            .iter()
            .map(TileSpec::core_voxels)
            .max()
            .unwrap_or(0);
        let mut core_out = vec![0u32; max_core_vox];

        for &tile_id in tile_order {
            let tile = self.plan.tiles()[tile_id];
            let hvox = tile.halo_voxels();
            let cvox = tile.core_voxels();
            let in_slice = &mut halo_in[..hvox];
            source.read_tile(tile.halo_bounds(), in_slice)?;
            let local_labels = segment_tile(&tile, in_slice)?;
            resolution.remap_core_tile(tile_id, &local_labels, &mut core_out[..cvox])?;
            sink.write_tile(tile.core_bounds(), &core_out[..cvox])?;
        }

        Ok(StitchExecutionReport {
            tiles_processed: self.plan.num_tiles(),
            resolution,
        })
    }

    /// Execute a halo-padded continuous scalar operator in canonical tile order.
    pub fn execute_field<S, K, F>(
        &self,
        blend_mode: FieldBlendMode,
        source: &S,
        sink: &mut K,
        operator: F,
    ) -> EngineResult<FieldExecutionReport>
    where
        S: TileSource<f64>,
        K: TileSink<f64>,
        F: FnMut(&TileSpec, &[f64]) -> EngineResult<Vec<f64>>,
    {
        self.new_field_executor(blend_mode)
            .execute(source, sink, operator)
    }

    /// Execute a halo-padded continuous scalar operator in an explicit tile permutation
    /// `tile_order`.
    pub fn execute_field_in_order<S, K, F>(
        &self,
        blend_mode: FieldBlendMode,
        tile_order: &[usize],
        source: &S,
        sink: &mut K,
        operator: F,
    ) -> EngineResult<FieldExecutionReport>
    where
        S: TileSource<f64>,
        K: TileSink<f64>,
        F: FnMut(&TileSpec, &[f64]) -> EngineResult<Vec<f64>>,
    {
        self.new_field_executor(blend_mode)
            .execute_in_order(tile_order, source, sink, operator)
    }
}

// ---------------------------------------------------------------------------
// 8. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_exp, deterministic_rng, deterministic_shuffle};
    use crate::microscopy::connected_components_2d;
    use crate::objects3d::{connected_components_3d, Connectivity3d};

    /// Canonicalize any ground-truth label volume by `(min_z, min_y, min_x)` (tie-broken by
    /// lexicographically smallest voxel) for exact 1-to-1 comparison against stitched output.
    fn canonicalize_labels(labels: &[u32], shape_zyx: [usize; 3]) -> (Vec<u32>, u32) {
        let [nz, ny, nx] = shape_zyx;
        let mut stats: BTreeMap<u32, ([usize; 3], [usize; 3])> = BTreeMap::new();
        let mut idx = 0usize;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let lbl = labels[idx];
                    idx += 1;
                    if lbl == 0 {
                        continue;
                    }
                    let entry = stats.entry(lbl).or_insert(([usize::MAX; 3], [z, y, x]));
                    if z < entry.0[0] {
                        entry.0[0] = z;
                    }
                    if y < entry.0[1] {
                        entry.0[1] = y;
                    }
                    if x < entry.0[2] {
                        entry.0[2] = x;
                    }
                }
            }
        }
        let mut ordered: Vec<(u32, [usize; 3], [usize; 3])> = stats
            .into_iter()
            .map(|(lbl, (min_zyx, first_zyx))| (lbl, min_zyx, first_zyx))
            .collect();
        ordered.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));

        let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
        for (rank, (orig, _, _)) in ordered.iter().enumerate() {
            remap.insert(*orig, (rank + 1) as u32);
        }
        let out: Vec<u32> = labels
            .iter()
            .map(|&l| if l == 0 { 0 } else { remap[&l] })
            .collect();
        (out, ordered.len() as u32)
    }

    /// Compute exact per-object IoU between two canonicalized label arrays (returns minimum IoU).
    fn min_object_iou(gt: &[u32], pred: &[u32], num_objects: u32) -> f64 {
        assert_eq!(gt.len(), pred.len());
        let mut inter = vec![0u64; (num_objects + 1) as usize];
        let mut union = vec![0u64; (num_objects + 1) as usize];
        for (&g, &p) in gt.iter().zip(pred.iter()) {
            if g != 0 && g == p {
                inter[g as usize] += 1;
                union[g as usize] += 1;
            } else {
                if g != 0 {
                    union[g as usize] += 1;
                }
                if p != 0 {
                    union[p as usize] += 1;
                }
            }
        }
        let mut min_iou = 1.0f64;
        for id in 1..=(num_objects as usize) {
            let iou = if union[id] == 0 {
                0.0
            } else {
                (inter[id] as f64) / (union[id] as f64)
            };
            if iou < min_iou {
                min_iou = iou;
            }
        }
        min_iou
    }

    /// Generate synthetic 2D binary image of crowded circles straddling vertical seams,
    /// horizontal seams, and 4-way tile corners.
    fn build_2d_crowded_circles_scene() -> (Vec<f64>, [usize; 3]) {
        let shape = [1, 160, 160];
        let mut img = vec![0.0f64; 160 * 160];
        // Tile seams are at y = 40, 80, 120 and x = 40, 80, 120.
        let circles: &[(f64, f64, f64)] = &[
            // 4-way corner straddlers!
            (40.0, 40.0, 9.5),
            (40.0, 80.0, 8.5),
            (80.0, 40.0, 9.0),
            (80.0, 80.0, 10.0),
            (80.0, 120.0, 8.0),
            (120.0, 80.0, 8.5),
            (120.0, 120.0, 9.5),
            // Vertical seam straddlers (x = 40, 80, 120)
            (18.0, 39.0, 7.0),
            (60.0, 41.0, 6.5),
            (102.0, 40.5, 7.5),
            (142.0, 39.5, 7.0),
            (19.0, 81.0, 6.5),
            (143.0, 80.0, 7.5),
            (22.0, 119.5, 7.0),
            (144.0, 120.5, 6.5),
            // Horizontal seam straddlers (y = 40, 80, 120)
            (39.0, 17.0, 7.0),
            (41.0, 61.0, 6.0),
            (40.0, 101.0, 6.5),
            (40.5, 143.0, 7.0),
            (80.0, 19.0, 6.5),
            (120.0, 18.0, 7.5),
            (119.5, 142.0, 6.5),
            // Crowded near-seam interior circles (trigger halo-only ghosts in neighbor tiles!)
            (14.0, 14.0, 6.0),
            (28.0, 56.0, 5.5),
            (55.0, 26.0, 5.5),
            (64.0, 64.0, 5.0),
            (98.0, 63.0, 5.5),
            (100.0, 100.0, 6.0),
            (136.0, 15.0, 6.0),
            (146.0, 146.0, 6.5),
        ];

        for y in 0..160 {
            for x in 0..160 {
                for &(cy, cx, r) in circles {
                    let dy = y as f64 - cy;
                    let dx = x as f64 - cx;
                    if dy * dy + dx * dx <= r * r {
                        img[y * 160 + x] = 1.0;
                        break;
                    }
                }
            }
        }
        (img, shape)
    }

    /// Generate synthetic 3D binary volume of ellipsoids straddling Z/Y/X brick faces,
    /// 4-way edges, and the central 8-way corner `(24, 24, 24)`.
    fn build_3d_ellipsoids_scene() -> (Vec<f64>, [usize; 3]) {
        let shape = [48, 48, 48];
        let mut vol = vec![0.0f64; 48 * 48 * 48];
        // Tile brick seams are at z = 24, y = 24, x = 24.
        let ellipsoids: &[(f64, f64, f64, f64, f64, f64)] = &[
            // Central 8-way corner straddler
            (24.0, 24.0, 24.0, 5.5, 6.0, 5.0),
            // 2-way Z-face straddlers
            (24.0, 9.0, 9.0, 5.0, 4.0, 4.5),
            (23.5, 38.0, 39.0, 4.5, 5.0, 4.0),
            // 2-way Y-face straddlers
            (9.0, 24.0, 10.0, 4.0, 5.5, 4.0),
            (38.0, 24.5, 38.0, 4.5, 5.0, 4.5),
            // 2-way X-face straddlers
            (10.0, 38.0, 24.0, 4.0, 4.0, 5.5),
            (39.0, 10.0, 23.5, 4.5, 4.0, 5.0),
            // 4-way edge straddlers (ZY, ZX, YX)
            (24.0, 24.0, 8.0, 4.0, 4.5, 3.5),
            (24.0, 9.0, 24.0, 4.0, 3.5, 4.5),
            (9.0, 24.0, 24.0, 3.5, 4.5, 4.0),
            // Near-seam interior ellipsoids (become halo-only ghosts in adjacent bricks)
            (12.0, 12.0, 12.0, 3.5, 3.5, 3.5),
            (37.0, 37.0, 11.0, 4.0, 3.5, 3.5),
            (11.0, 37.0, 38.0, 3.5, 4.0, 3.5),
        ];

        for z in 0..48 {
            for y in 0..48 {
                for x in 0..48 {
                    let idx = (z * 48 + y) * 48 + x;
                    for &(cz, cy, cx, rz, ry, rx) in ellipsoids {
                        let dz = (z as f64 - cz) / rz;
                        let dy = (y as f64 - cy) / ry;
                        let dx = (x as f64 - cx) / rx;
                        if dz * dz + dy * dy + dx * dx <= 1.0 {
                            vol[idx] = 1.0;
                            break;
                        }
                    }
                }
            }
        }
        (vol, shape)
    }

    #[test]
    fn test_2d_crowded_circles_matches_whole_image_ground_truth_exact() {
        let (img, shape) = build_2d_crowded_circles_scene();
        let mask_gt: Vec<bool> = img.iter().map(|&v| v > 0.5).collect();
        let (gt_raw, _) = connected_components_2d(&mask_gt, shape[2], shape[1]);
        let (gt_canon, gt_count) = canonicalize_labels(&gt_raw, shape);
        assert!(gt_count >= 25, "expected crowded scene, got {gt_count}");

        let cfg = HaloTileConfig {
            tile_shape_zyx: [1, 40, 40],
            halo_zyx: [0, 16, 16],
            max_memory_bytes: 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let executor = HaloTiledExecutor::new(shape, cfg).expect("valid 2D plan");
        assert_eq!(executor.plan().num_tiles(), 16);

        let src = SliceTileSource::new(&img, shape).unwrap();
        let mut sink = VecTileSink::<u32>::new(shape).unwrap();

        let report = executor
            .execute_instance_segmentation(&src, &mut sink, |tile, halo_buf| {
                let [_, hy, hx] = tile.halo_shape_zyx();
                let mask: Vec<bool> = halo_buf.iter().map(|&v| v > 0.5).collect();
                let (labels, _) = connected_components_2d(&mask, hx, hy);
                Ok(labels)
            })
            .expect("2D tiled segmentation succeeds");

        assert_eq!(report.resolution.num_objects, gt_count);
        assert!(
            report.resolution.discarded_ghosts > 0,
            "expected halo-only ghosts to be encountered and discarded"
        );
        assert!(
            report.resolution.stitched_seam_pairs > 0,
            "expected boundary objects to be stitched across seams"
        );

        let pred = sink.as_slice();
        assert_eq!(min_object_iou(&gt_canon, pred, gt_count), 1.0);
        assert_eq!(
            pred,
            gt_canon.as_slice(),
            "0-bit exact match with ground truth"
        );

        // Verify canonical (min_z, min_y, min_x) ordering of global IDs.
        for win in report.resolution.objects.windows(2) {
            assert!(
                (win[0].min_zyx, win[0].first_voxel_zyx) < (win[1].min_zyx, win[1].first_voxel_zyx),
                "global objects must be strictly sorted by (min_z, min_y, min_x)"
            );
        }
    }

    #[test]
    fn test_3d_ellipsoids_straddling_brick_faces_matches_ground_truth_exact() {
        let (vol, shape) = build_3d_ellipsoids_scene();
        let mask_gt: Vec<bool> = vol.iter().map(|&v| v > 0.5).collect();
        let (gt_raw, _) = connected_components_3d(
            &mask_gt,
            shape[2],
            shape[1],
            shape[0],
            Connectivity3d::TwentySix,
        )
        .unwrap();
        let (gt_canon, gt_count) = canonicalize_labels(&gt_raw, shape);
        assert_eq!(gt_count, 13, "expected 13 distinct 3D ellipsoids");

        let cfg = HaloTileConfig {
            tile_shape_zyx: [24, 24, 24],
            halo_zyx: [10, 10, 10],
            max_memory_bytes: 8 * 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let executor = HaloTiledExecutor::new(shape, cfg).expect("valid 3D plan");
        assert_eq!(executor.plan().num_tiles(), 8);

        let src = SliceTileSource::new(&vol, shape).unwrap();
        let mut sink = VecTileSink::<u32>::new(shape).unwrap();

        let report = executor
            .execute_instance_segmentation(&src, &mut sink, |tile, halo_buf| {
                let [hz, hy, hx] = tile.halo_shape_zyx();
                let mask: Vec<bool> = halo_buf.iter().map(|&v| v > 0.5).collect();
                let (labels, _) =
                    connected_components_3d(&mask, hx, hy, hz, Connectivity3d::TwentySix)?;
                Ok(labels)
            })
            .expect("3D tiled segmentation succeeds");

        assert_eq!(report.resolution.num_objects, gt_count);
        assert!(report.resolution.discarded_ghosts > 0);
        // The central 8-way ellipsoid must span all 8 bricks.
        assert!(
            report.resolution.objects.iter().any(|o| o.tile_count == 8),
            "central ellipsoid must transitively stitch across all 8 bricks"
        );

        let pred = sink.as_slice();
        assert_eq!(min_object_iou(&gt_canon, pred, gt_count), 1.0);
        assert_eq!(pred, gt_canon.as_slice(), "0-bit exact match in 3D");
    }

    #[test]
    fn test_strict_memory_ceiling_rejection_and_boundary_exactness() {
        // 1. Gigapixel 2D WSI rejected when single tile exceeds max_memory_bytes.
        let tile_w = 512usize;
        let halo_w = 32usize;
        // Worst-case interior halo is 576 x 576 = 331,776 voxels * 16 B = 5,308,416 bytes.
        let exact_bytes =
            (tile_w + 2 * halo_w) * (tile_w + 2 * halo_w) * DEFAULT_WORKING_SET_BYTES_PER_VOXEL;

        let too_small_cfg = HaloTileConfig {
            tile_shape_zyx: [1, tile_w, tile_w],
            halo_zyx: [0, halo_w, halo_w],
            max_memory_bytes: exact_bytes - 1,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let err = TileGridPlan::plan([1, 100_000, 100_000], too_small_cfg)
            .expect_err("must reject when 1 tile exceeds max_memory_bytes by 1 byte");
        match err {
            EngineError::InvalidInput(msg) => {
                assert!(
                    msg.contains("exceeds max_memory_bytes"),
                    "unexpected error message: {msg}"
                );
            }
            other => panic!("expected EngineError::InvalidInput, got {other:?}"),
        }

        // Exact boundary succeeds cleanly for a 16,384 x 16,384 (268 MP) WSI.
        let exact_cfg = HaloTileConfig {
            tile_shape_zyx: [1, tile_w, tile_w],
            halo_zyx: [0, halo_w, halo_w],
            max_memory_bytes: exact_bytes,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let plan = TileGridPlan::plan([1, 16_384, 16_384], exact_cfg)
            .expect("exact single-tile ceiling must succeed");
        assert_eq!(plan.estimated_single_tile_bytes(), exact_bytes);
        assert_eq!(plan.num_tiles(), 32 * 32);

        // 2. Teravoxel 3D volume rejected when 1 brick exceeds ceiling.
        let bad_3d = HaloTileConfig {
            tile_shape_zyx: [128, 128, 128],
            halo_zyx: [16, 16, 16],
            max_memory_bytes: 16 * 1024 * 1024, // 160^3 * 16 = 65.5 MB > 16 MB
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        assert!(matches!(
            TileGridPlan::plan([4096, 4096, 4096], bad_3d),
            Err(EngineError::InvalidInput(_))
        ));

        // 3. Invalid config validations.
        let bad_iou = HaloTileConfig {
            min_seam_iou: 1.5,
            ..Default::default()
        };
        assert!(matches!(
            TileGridPlan::plan([1, 64, 64], bad_iou),
            Err(EngineError::InvalidInput(_))
        ));
        assert!(matches!(
            TileGridPlan::plan([0, 64, 64], HaloTileConfig::default()),
            Err(EngineError::EmptyData(_))
        ));
    }

    #[test]
    fn test_permutation_invariance_2d_and_3d_zero_bit_identical() {
        // --- 2D permutation invariance across forward, reversed, and 3 random shuffles ---
        let (img2d, shape2d) = build_2d_crowded_circles_scene();
        let cfg2d = HaloTileConfig {
            tile_shape_zyx: [1, 40, 40],
            halo_zyx: [0, 16, 16],
            max_memory_bytes: 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::MutualBestIou,
            min_seam_iou: 0.5,
        };
        let exec2d = HaloTiledExecutor::new(shape2d, cfg2d).unwrap();
        let src2d = SliceTileSource::new(&img2d, shape2d).unwrap();
        let n2d = exec2d.plan().num_tiles();

        let seg2d = |tile: &TileSpec, halo_buf: &[f64]| -> EngineResult<Vec<u32>> {
            let [_, hy, hx] = tile.halo_shape_zyx();
            let mask: Vec<bool> = halo_buf.iter().map(|&v| v > 0.5).collect();
            Ok(connected_components_2d(&mask, hx, hy).0)
        };

        let mut sink_fwd = VecTileSink::<u32>::new(shape2d).unwrap();
        let rep_fwd = exec2d
            .execute_instance_segmentation(&src2d, &mut sink_fwd, seg2d)
            .unwrap();

        let rev_order: Vec<usize> = (0..n2d).rev().collect();
        let mut sink_rev = VecTileSink::<u32>::new(shape2d).unwrap();
        let rep_rev = exec2d
            .execute_instance_segmentation_in_order(&rev_order, &src2d, &mut sink_rev, seg2d)
            .unwrap();
        assert_eq!(sink_fwd.as_slice(), sink_rev.as_slice());
        assert_eq!(rep_fwd.resolution.objects, rep_rev.resolution.objects);

        let mut rng = deterministic_rng(0x5EED_C0DE_2027);
        for _ in 0..3 {
            let mut shuf: Vec<usize> = (0..n2d).collect();
            deterministic_shuffle(&mut rng, &mut shuf);
            let mut sink_s = VecTileSink::<u32>::new(shape2d).unwrap();
            let rep_s = exec2d
                .execute_instance_segmentation_in_order(&shuf, &src2d, &mut sink_s, seg2d)
                .unwrap();
            assert_eq!(sink_fwd.as_slice(), sink_s.as_slice());
            assert_eq!(rep_fwd.resolution.objects, rep_s.resolution.objects);
        }

        // --- 3D permutation invariance across forward, reversed, and shuffled brick orders ---
        let (vol3d, shape3d) = build_3d_ellipsoids_scene();
        let cfg3d = HaloTileConfig {
            tile_shape_zyx: [24, 24, 24],
            halo_zyx: [10, 10, 10],
            max_memory_bytes: 8 * 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let exec3d = HaloTiledExecutor::new(shape3d, cfg3d).unwrap();
        let src3d = SliceTileSource::new(&vol3d, shape3d).unwrap();
        let n3d = exec3d.plan().num_tiles();

        let seg3d = |tile: &TileSpec, halo_buf: &[f64]| -> EngineResult<Vec<u32>> {
            let [hz, hy, hx] = tile.halo_shape_zyx();
            let mask: Vec<bool> = halo_buf.iter().map(|&v| v > 0.5).collect();
            Ok(connected_components_3d(&mask, hx, hy, hz, Connectivity3d::TwentySix)?.0)
        };

        let mut sink3_fwd = VecTileSink::<u32>::new(shape3d).unwrap();
        let rep3_fwd = exec3d
            .execute_instance_segmentation(&src3d, &mut sink3_fwd, seg3d)
            .unwrap();

        let mut shuf3: Vec<usize> = (0..n3d).collect();
        deterministic_shuffle(&mut rng, &mut shuf3);
        let mut sink3_shuf = VecTileSink::<u32>::new(shape3d).unwrap();
        let rep3_shuf = exec3d
            .execute_instance_segmentation_in_order(&shuf3, &src3d, &mut sink3_shuf, seg3d)
            .unwrap();

        assert_eq!(sink3_fwd.as_slice(), sink3_shuf.as_slice());
        assert_eq!(rep3_fwd.resolution.objects, rep3_shuf.resolution.objects);
    }

    #[test]
    fn test_continuous_field_exact_crop_and_linear_feather_seamless() {
        // 1. ExactCrop with 2D Gaussian blur (radius = 4 <= halo = 8) matches full-image blur.
        let shape = [1, 73, 85]; // intentionally non-divisible remainder dimensions
        let [_, h, w] = shape;
        let mut img = vec![0.0f64; h * w];
        for y in 0..h {
            for x in 0..w {
                img[y * w + x] = ((y * 7 + x * 13) % 29) as f64 / 29.0;
            }
        }

        let gaussian_2d = |buf: &[f64], bh: usize, bw: usize| -> Vec<f64> {
            let r = 4isize;
            let sigma = 1.5f64;
            let mut k = Vec::with_capacity((2 * r + 1) as usize);
            let mut ksum = 0.0;
            for d in -r..=r {
                let v = det_exp(-((d * d) as f64) / (2.0 * sigma * sigma));
                k.push(v);
                ksum += v;
            }
            for v in &mut k {
                *v /= ksum;
            }
            let mut tmp = vec![0.0; bh * bw];
            for y in 0..bh {
                for x in 0..bw {
                    let mut acc = NeumaierSum::new();
                    for d in -r..=r {
                        let sx = (x as isize + d).clamp(0, bw as isize - 1) as usize;
                        acc.add(buf[y * bw + sx] * k[(d + r) as usize]);
                    }
                    tmp[y * bw + x] = acc.total();
                }
            }
            let mut out = vec![0.0; bh * bw];
            for y in 0..bh {
                for x in 0..bw {
                    let mut acc = NeumaierSum::new();
                    for d in -r..=r {
                        let sy = (y as isize + d).clamp(0, bh as isize - 1) as usize;
                        acc.add(tmp[sy * bw + x] * k[(d + r) as usize]);
                    }
                    out[y * bw + x] = acc.total();
                }
            }
            out
        };

        let gt_blur = gaussian_2d(&img, h, w);
        let cfg = HaloTileConfig {
            tile_shape_zyx: [1, 32, 32],
            halo_zyx: [0, 8, 8],
            max_memory_bytes: 1024 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::OverlapIouUnionFind,
            min_seam_iou: 0.5,
        };
        let exec = HaloTiledExecutor::new(shape, cfg).unwrap();
        let src = SliceTileSource::new(&img, shape).unwrap();
        let mut sink_crop = VecTileSink::<f64>::new(shape).unwrap();
        exec.execute_field(
            FieldBlendMode::ExactCrop,
            &src,
            &mut sink_crop,
            |tile, buf| {
                let [_, hy, hx] = tile.halo_shape_zyx();
                Ok(gaussian_2d(buf, hy, hx))
            },
        )
        .unwrap();

        let max_err = gt_blur
            .iter()
            .zip(sink_crop.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-14,
            "ExactCrop finite-support Gaussian must match full image (max_err={max_err})"
        );

        // 2. LinearFeather removes tile-bias cliffs smoothly & is 0-bit permutation-invariant.
        let bias_op = |tile: &TileSpec, buf: &[f64]| -> EngineResult<Vec<f64>> {
            let bias = (tile.grid_coord[1] * 10 + tile.grid_coord[2] * 10) as f64;
            Ok(buf.iter().map(|&v| v + bias).collect())
        };
        let const_src = FnTileSource::new(shape, |_, _, _| 5.0f64).unwrap();

        let mut sink_hard = VecTileSink::<f64>::new(shape).unwrap();
        exec.execute_field(
            FieldBlendMode::ExactCrop,
            &const_src,
            &mut sink_hard,
            bias_op,
        )
        .unwrap();
        let mut sink_feath = VecTileSink::<f64>::new(shape).unwrap();
        exec.execute_field(
            FieldBlendMode::LinearFeather,
            &const_src,
            &mut sink_feath,
            bias_op,
        )
        .unwrap();

        // Check max adjacent-pixel step across the X seam at x = 31 -> 32 on row y = 10.
        let hard_step =
            (sink_hard.as_slice()[10 * w + 32] - sink_hard.as_slice()[10 * w + 31]).abs();
        let feath_step =
            (sink_feath.as_slice()[10 * w + 32] - sink_feath.as_slice()[10 * w + 31]).abs();
        assert!((hard_step - 10.0).abs() < 1e-12, "hard crop has 10.0 cliff");
        // Over feather span 2 * 8 = 16 pixels, linear ramp step is 10 / 16 = 0.625.
        assert!(
            (feath_step - 0.625).abs() < 1e-12,
            "LinearFeather must transition smoothly across seam (got step={feath_step})"
        );

        // Verify 0-bit permutation invariance of LinearFeather under reversed + shuffled orders.
        let mut rng = deterministic_rng(0xF3A7_4E80);
        let mut shuf: Vec<usize> = (0..exec.plan().num_tiles()).collect();
        deterministic_shuffle(&mut rng, &mut shuf);
        let mut sink_shuf = VecTileSink::<f64>::new(shape).unwrap();
        exec.execute_field_in_order(
            FieldBlendMode::LinearFeather,
            &shuf,
            &const_src,
            &mut sink_shuf,
            bias_op,
        )
        .unwrap();
        let bits_fwd: Vec<u64> = sink_feath.as_slice().iter().map(|v| v.to_bits()).collect();
        let bits_shuf: Vec<u64> = sink_shuf.as_slice().iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits_fwd, bits_shuf,
            "LinearFeather must be 0-bit permutation-invariant"
        );

        // Verify exact constant preservation (partition of unity == 1.0 everywhere including corners).
        let mut sink_const = VecTileSink::<f64>::new(shape).unwrap();
        exec.execute_field(
            FieldBlendMode::LinearFeather,
            &const_src,
            &mut sink_const,
            |_tile, buf| Ok(buf.to_vec()),
        )
        .unwrap();
        for &v in sink_const.as_slice() {
            assert!((v - 5.0).abs() < 1e-14, "constant field drift: {v}");
        }
    }

    #[test]
    fn test_zero_halo_contact_union_find_and_out_of_core_streaming() {
        // Test streaming with FnTileSource + FnTileSink (zero full-volume allocation!)
        // and ContactUnionFind with zero halo on a long diagonal bar crossing 4 tiles.
        let shape = [1, 64, 64];
        let src = FnTileSource::new(shape, |_z, y, x| {
            if (y as isize - x as isize).abs() <= 2 {
                1.0f64
            } else {
                0.0f64
            }
        })
        .unwrap();

        let cfg = HaloTileConfig {
            tile_shape_zyx: [1, 32, 32],
            halo_zyx: [0, 0, 0],
            max_memory_bytes: 64 * 1024,
            seam_stitch_strategy: SeamStitchStrategy::ContactUnionFind,
            min_seam_iou: 0.0,
        };
        let exec = HaloTiledExecutor::new(shape, cfg).unwrap();

        let mut tiles_written = 0usize;
        let mut total_fg_voxels = 0u64;
        let mut sink = FnTileSink::new(|_bounds, core_labels: &[u32]| {
            tiles_written += 1;
            for &lbl in core_labels {
                if lbl != 0 {
                    assert_eq!(lbl, 1, "diagonal bar across all tiles must stitch to ID 1");
                    total_fg_voxels += 1;
                }
            }
            Ok(())
        });

        let rep = exec
            .execute_instance_segmentation(&src, &mut sink, |tile, buf| {
                let [_, hy, hx] = tile.halo_shape_zyx();
                let mask: Vec<bool> = buf.iter().map(|&v| v > 0.5).collect();
                Ok(connected_components_2d(&mask, hx, hy).0)
            })
            .unwrap();

        assert_eq!(tiles_written, 4);
        assert_eq!(rep.resolution.num_objects, 1);
        assert_eq!(rep.resolution.objects[0].voxel_count, total_fg_voxels);
        assert_eq!(rep.resolution.objects[0].min_zyx, [0, 0, 0]);
        assert_eq!(rep.resolution.objects[0].max_zyx, [0, 63, 63]);
    }
}
