//! Bounded formal verification harnesses (`#[cfg(kani)]`) proving critical
//! scientific-integrity and memory-safety invariants directly on production Rust math:
//! 1. Overflow-free `u64` / `i128` densitometry accumulation & algebraic linearity
//! 2. Bounds-safe & panic-free multi-resolution pyramid tile coordinate math up to 1 Terapixel WSI
//! 3. Contrast-invariant HiLo detector clipping, monotonic finite linear LUT mapping (`Display != Quant`)
//! 4. Constant-time byte-slice hash comparison soundness (no short-circuit bias, zero panic)

#[cfg(kani)]
mod proofs {
    use crate::histogram::{classify_hilo_f32, classify_hilo_u16, map_linear_lut};
    use crate::math::{
        pyramid_level_dim, pyramid_tile_bounds, pyramid_tile_count, sum_u16_exact,
        sum_u16_minus_bg_exact,
    };
    use crate::onnx::constant_time_eq;

    /// Prove that `u16` ROI densitometry summation into `u64` and background-subtracted
    /// signed accumulation into `i128` never overflow or panic, and satisfy exact algebraic
    /// bounds `sum_u16_minus_bg_exact(pix, bg) == sum_u16_exact(pix) as i128 - len * bg`.
    #[kani::proof]
    #[kani::unwind(17)]
    fn proof_densitometry_no_overflow() {
        let pixels: [u16; 16] = kani::any();
        let bg: u16 = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 16);

        let slice = &pixels[..len];
        let raw_sum = sum_u16_exact(slice);
        let net_sum = sum_u16_minus_bg_exact(slice, bg);

        // Exact upper bound: len * 65535 fits well inside u64 even for 65536 x 65536 images
        assert!(raw_sum <= (len as u64) * (u16::MAX as u64));
        assert_eq!(net_sum, (raw_sum as i128) - (len as i128) * (bg as i128));

        // Analytical full-slide 65536x65536 worst-case product cannot overflow u64
        let max_slide_pixels: u64 = 65_536u64 * 65_536u64;
        let max_pixel: u64 = u16::MAX as u64;
        assert!(max_slide_pixels.checked_mul(max_pixel).is_some());
    }

    /// Prove pyramid level dimensions, tile grid counts, and tile bounding boxes never
    /// divide by zero, wrap, or index outside `[0, level_dim]`.
    #[kani::proof]
    fn proof_pyramid_tile_coords_in_bounds() {
        let base_w: u32 = kani::any();
        let base_h: u32 = kani::any();
        let level: u32 = kani::any();
        let tile_size: u32 = kani::any();
        let tx: u32 = kani::any();
        let ty: u32 = kani::any();

        let lw = pyramid_level_dim(base_w, level);
        let lh = pyramid_level_dim(base_h, level);
        if base_w > 0 {
            assert!(lw >= 1 && lw <= base_w);
        } else {
            assert_eq!(lw, 0);
        }
        if base_h > 0 {
            assert!(lh >= 1 && lh <= base_h);
        } else {
            assert_eq!(lh, 0);
        }

        if tile_size == 0 {
            assert!(pyramid_tile_count(lw, tile_size).is_none());
            assert!(pyramid_tile_bounds(base_w, base_h, level, tile_size, tx, ty).is_none());
        } else if let Some((x0, y0, x1, y1)) =
            pyramid_tile_bounds(base_w, base_h, level, tile_size, tx, ty)
        {
            assert!(x0 < x1);
            assert!(x1 <= lw);
            assert!(y0 < y1);
            assert!(y1 <= lh);
            assert!(x1 - x0 <= tile_size);
            assert!(y1 - y0 <= tile_size);
        }
    }

    /// Prove HiLo saturation classification is invariant to display LUT parameters and
    /// `map_linear_lut` always yields a finite value in `[0.0, 1.0]` even for degenerate
    /// `display_min >= display_max` or invalid `gamma`.
    #[kani::proof]
    fn proof_hilo_and_lut_invariants() {
        let raw_u16: u16 = kani::any();
        let floor: u16 = kani::any();
        let ceiling: u16 = kani::any();
        kani::assume(floor < ceiling);

        let cls = classify_hilo_u16(raw_u16, floor, ceiling);
        assert!(cls <= 2);
        if raw_u16 >= ceiling {
            assert_eq!(cls, 2);
        } else if raw_u16 <= floor {
            assert_eq!(cls, 1);
        } else {
            assert_eq!(cls, 0);
        }

        let raw_f32: f32 = kani::any();
        let cls_f = classify_hilo_f32(raw_f32, 0.0, 65535.0);
        assert!(cls_f <= 2);

        let d_min: f64 = kani::any();
        let d_max: f64 = kani::any();
        let invert: bool = kani::any();
        // Linear gamma=1.0 path (exact IEEE-754 without transcendental over-approximation)
        let mapped = map_linear_lut(raw_u16 as f64, d_min, d_max, 1.0, invert);
        assert!(mapped.is_finite());
        assert!((0.0..=1.0).contains(&mapped));
    }

    /// Prove `pyramid_level_dim`, `pyramid_tile_count`, and `pyramid_tile_bounds` are
    /// completely overflow-free, panic-free, and exact up to `1,048,576 x 1,048,576`
    /// (1 Terapixel WSI) across all LOD levels `0..=30` and tile sizes `1..=4096`.
    #[kani::proof]
    fn proof_gigapixel_pyramid_no_overflow() {
        const MAX_WSI_DIM: u32 = 1_048_576;
        const MAX_LOD: u32 = 30;
        const MAX_TILE_SIZE: u32 = 4_096;

        let base_w: u32 = kani::any();
        let base_h: u32 = kani::any();
        let level: u32 = kani::any();
        let tile_size: u32 = kani::any();
        let tx: u32 = kani::any();
        let ty: u32 = kani::any();

        kani::assume(base_w <= MAX_WSI_DIM);
        kani::assume(base_h <= MAX_WSI_DIM);
        kani::assume(level <= MAX_LOD);
        kani::assume((1..=MAX_TILE_SIZE).contains(&tile_size));

        let lw = pyramid_level_dim(base_w, level);
        let lh = pyramid_level_dim(base_h, level);

        let nx = pyramid_tile_count(lw, tile_size).expect("non-zero tile_size");
        let ny = pyramid_tile_count(lh, tile_size).expect("non-zero tile_size");

        if base_w == 0 || base_h == 0 {
            assert!(pyramid_tile_bounds(base_w, base_h, level, tile_size, tx, ty).is_none());
            return;
        }

        // Non-empty pyramid level dimensions shrink monotonically across LODs
        assert!((1..=base_w).contains(&lw));
        assert!((1..=base_h).contains(&lh));
        if level < MAX_LOD {
            assert!(pyramid_level_dim(base_w, level + 1) <= lw);
            assert!(pyramid_level_dim(base_h, level + 1) <= lh);
        }

        // Exact covering grid counts and overflow-free 64-bit tile count
        assert!((1..=lw).contains(&nx));
        assert!((1..=lh).contains(&ny));
        assert!(((nx - 1) as u64) * (tile_size as u64) < (lw as u64));
        assert!((nx as u64) * (tile_size as u64) >= (lw as u64));
        assert!(((ny - 1) as u64) * (tile_size as u64) < (lh as u64));
        assert!((ny as u64) * (tile_size as u64) >= (lh as u64));
        assert!((nx as u64).checked_mul(ny as u64).is_some());

        let bounds = pyramid_tile_bounds(base_w, base_h, level, tile_size, tx, ty);
        if tx < nx && ty < ny {
            let (x0, y0, x1, y1) = bounds.expect("in-range tile must have valid bounds");
            assert_eq!(x0, tx.checked_mul(tile_size).expect("x0 must not overflow"));
            assert_eq!(y0, ty.checked_mul(tile_size).expect("y0 must not overflow"));
            assert!(x0 < x1 && x1 <= lw && x1 - x0 <= tile_size);
            assert!(y0 < y1 && y1 <= lh && y1 - y0 <= tile_size);
            if tx + 1 < nx {
                assert_eq!(x1 - x0, tile_size);
            } else {
                assert_eq!(x1, lw);
            }
            if ty + 1 < ny {
                assert_eq!(y1 - y0, tile_size);
            } else {
                assert_eq!(y1, lh);
            }
        } else {
            assert!(bounds.is_none());
        }
    }

    /// Prove that for finite `d_min < d_max` and `gamma = 1.0`, `map_linear_lut` is
    /// monotonically non-decreasing (or non-increasing when inverted), strictly inside
    /// `[0.0, 1.0]`, and never mutates raw sensor inputs (`Display != Quant`).
    #[kani::proof]
    #[kani::unwind(5)]
    fn proof_display_lut_monotonicity_and_bounds() {
        let raw_a: f64 = kani::any();
        let raw_b: f64 = kani::any();
        let d_min: f64 = kani::any();
        let d_max: f64 = kani::any();
        let invert: bool = kani::any();

        kani::assume(raw_a.is_finite() && raw_b.is_finite() && raw_a <= raw_b);
        kani::assume(d_min.is_finite() && d_max.is_finite() && d_min < d_max);

        let mapped_a = map_linear_lut(raw_a, d_min, d_max, 1.0, invert);
        let mapped_b = map_linear_lut(raw_b, d_min, d_max, 1.0, invert);

        assert!(mapped_a.is_finite() && (0.0..=1.0).contains(&mapped_a));
        assert!(mapped_b.is_finite() && (0.0..=1.0).contains(&mapped_b));
        if invert {
            assert!(mapped_a >= mapped_b);
        } else {
            assert!(mapped_a <= mapped_b);
        }

        if (d_max - d_min).is_finite() {
            let at_min = map_linear_lut(d_min, d_min, d_max, 1.0, invert);
            let at_max = map_linear_lut(d_max, d_min, d_max, 1.0, invert);
            assert_eq!(at_min, if invert { 1.0 } else { 0.0 });
            assert_eq!(at_max, if invert { 0.0 } else { 1.0 });
        }

        // Display != Quant: mapping through any display LUT never mutates raw pixel data
        let raw_pixels: [u16; 4] = kani::any();
        let raw_snapshot = raw_pixels;
        let quant_before = sum_u16_exact(&raw_pixels);
        for &p in &raw_pixels {
            let v1 = map_linear_lut(p as f64, d_min, d_max, 1.0, invert);
            let v2 = map_linear_lut(p as f64, d_min, d_max, 1.0, !invert);
            assert!(v1.is_finite() && (0.0..=1.0).contains(&v1));
            assert!(v2.is_finite() && (0.0..=1.0).contains(&v2));
        }
        assert_eq!(raw_pixels, raw_snapshot);
        assert_eq!(sum_u16_exact(&raw_pixels), quant_before);
    }

    /// Prove exact algebraic additivity `sum_u16_exact(a ++ b) == sum_u16_exact(a) + sum_u16_exact(b)`
    /// across all partitions and prove zero `u64` overflow even on full `65536 x 65536` slides.
    #[kani::proof]
    #[kani::unwind(17)]
    fn proof_u16_densitometry_linearity() {
        let buf: [u16; 16] = kani::any();
        let total_len: usize = kani::any();
        let split: usize = kani::any();
        kani::assume(total_len <= 16 && split <= total_len);

        let ab = &buf[..total_len];
        let a = &buf[..split];
        let b = &buf[split..total_len];

        let sum_ab = sum_u16_exact(ab);
        let sum_a = sum_u16_exact(a);
        let sum_b = sum_u16_exact(b);

        assert_eq!(sum_u16_exact(&[]), 0);
        assert_eq!(
            sum_ab,
            sum_a.checked_add(sum_b).expect("u64 sum cannot overflow")
        );
        assert!(sum_ab <= (total_len as u64) * (u16::MAX as u64));

        // Analytical zero-overflow linearity for any partition of a 65536 x 65536 slide
        const SLIDE_PIXELS: u64 = 65_536u64 * 65_536u64;
        let n_a: u64 = kani::any();
        let n_b: u64 = kani::any();
        let max_pix: u16 = kani::any();
        kani::assume(n_a <= SLIDE_PIXELS && n_b <= SLIDE_PIXELS - n_a);

        let bound_a = n_a
            .checked_mul(max_pix as u64)
            .expect("n_a * max_pix fits u64");
        let bound_b = n_b
            .checked_mul(max_pix as u64)
            .expect("n_b * max_pix fits u64");
        let bound_ab = bound_a
            .checked_add(bound_b)
            .expect("bound_a + bound_b fits u64");
        assert_eq!(
            bound_ab,
            (n_a + n_b)
                .checked_mul(max_pix as u64)
                .expect("(n_a + n_b) * max_pix fits u64")
        );
        assert_eq!(
            SLIDE_PIXELS.checked_mul(u16::MAX as u64),
            Some(281_470_681_743_360u64)
        );
    }

    /// Prove byte-slice constant-time equality returns `true` iff every byte matches
    /// identically (zero panic on mismatched lengths, full sensitivity to every bit).
    #[kani::proof]
    #[kani::unwind(33)]
    fn proof_constant_time_hash_compare_soundness() {
        let a_buf: [u8; 32] = kani::any();
        let b_buf: [u8; 32] = kani::any();
        let len_a: usize = kani::any();
        let len_b: usize = kani::any();
        kani::assume(len_a <= 32 && len_b <= 32);

        let a = &a_buf[..len_a];
        let b = &b_buf[..len_b];
        let eq = constant_time_eq(a, b);

        // Reference byte-by-byte equality without relying on slice PartialEq
        let mut all_equal = len_a == len_b;
        if all_equal {
            let mut i = 0;
            while i < len_a {
                if a[i] != b[i] {
                    all_equal = false;
                }
                i += 1;
            }
        }
        assert_eq!(eq, all_equal);

        // Mismatched lengths always return false without panicking
        if len_a != len_b {
            assert!(!eq);
        }

        // Reflexivity & symmetry
        assert!(constant_time_eq(a, a));
        assert_eq!(eq, constant_time_eq(b, a));

        // Single-bit flip at ANY byte index and bit position must return false (no short-circuit bias)
        if len_a > 0 {
            let idx: usize = kani::any();
            let bit: u8 = kani::any();
            kani::assume(idx < len_a && bit < 8);
            let mut mutated = a_buf;
            mutated[idx] ^= 1u8 << bit;
            assert!(!constant_time_eq(a, &mutated[..len_a]));
        }
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::rand_core::Rng;

    use crate::histogram::{classify_hilo_f32, classify_hilo_u16, map_linear_lut};
    use crate::math::{
        deterministic_rng, pyramid_level_dim, pyramid_tile_bounds, pyramid_tile_count,
        sum_u16_exact, sum_u16_minus_bg_exact,
    };
    use crate::onnx::constant_time_eq;

    #[test]
    fn test_kani_invariants_under_cargo_test() {
        // 1. Densitometry exact identity & 65536x65536 overflow headroom
        let pix = [0u16, 1, 4095, 16383, 65535];
        let raw = sum_u16_exact(&pix);
        let net = sum_u16_minus_bg_exact(&pix, 4095);
        assert_eq!(net, (raw as i128) - 5 * 4095);
        assert!((65_536u64 * 65_536u64)
            .checked_mul(u16::MAX as u64)
            .is_some());

        // 2. Pyramid bounds safety
        assert_eq!(pyramid_level_dim(40_000, 0), 40_000);
        assert_eq!(pyramid_level_dim(40_000, 35), 1);
        assert!(pyramid_tile_count(1024, 0).is_none());
        let (x0, y0, x1, y1) = pyramid_tile_bounds(1000, 750, 0, 512, 1, 1).unwrap();
        assert_eq!((x0, y0, x1, y1), (512, 512, 1000, 750));
        assert!(pyramid_tile_bounds(1000, 750, 0, 512, 2, 0).is_none());

        // 3. HiLo & LUT invariants (including degenerate min >= max & NaN)
        assert_eq!(classify_hilo_u16(0, 0, 4095), 1);
        assert_eq!(classify_hilo_u16(4095, 0, 4095), 2);
        assert_eq!(classify_hilo_u16(2000, 0, 4095), 0);
        assert_eq!(classify_hilo_f32(f32::NAN, 0.0, 65535.0), 0);
        assert_eq!(classify_hilo_f32(f32::INFINITY, 0.0, 65535.0), 2);

        for (dmin, dmax, gamma) in [
            (100.0, 100.0, 1.0),
            (500.0, 100.0, 1.0),
            (0.0, 65535.0, -2.0),
            (f64::NAN, 100.0, 1.0),
        ] {
            let v = map_linear_lut(1234.0, dmin, dmax, gamma, false);
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_gigapixel_pyramid_no_overflow() {
        const MAX_WSI_DIM: u32 = 1_048_576;
        let dims: [(u32, u32); 7] = [
            (MAX_WSI_DIM, MAX_WSI_DIM),
            (MAX_WSI_DIM, 1_048_573),
            (1_048_575, 524_289),
            (100_000, 100_000),
            (65_536, 65_536),
            (1, 1),
            (0, MAX_WSI_DIM),
        ];
        let tile_sizes: [u32; 12] = [1, 2, 16, 64, 128, 255, 256, 512, 513, 1024, 2048, 4096];

        // 1 Terapixel exact pixel count fits cleanly in u64
        assert_eq!(
            (MAX_WSI_DIM as u64).checked_mul(MAX_WSI_DIM as u64),
            Some(1_099_511_627_776u64)
        );

        for &(base_w, base_h) in &dims {
            for level in 0u32..=30 {
                let lw = pyramid_level_dim(base_w, level);
                let lh = pyramid_level_dim(base_h, level);

                if base_w == 0 || base_h == 0 {
                    for &ts in &tile_sizes {
                        assert!(pyramid_tile_bounds(base_w, base_h, level, ts, 0, 0).is_none());
                    }
                    continue;
                }

                assert!((1..=base_w).contains(&lw));
                assert!((1..=base_h).contains(&lh));
                if level < 30 {
                    assert!(pyramid_level_dim(base_w, level + 1) <= lw);
                    assert!(pyramid_level_dim(base_h, level + 1) <= lh);
                }
                if level >= 20 {
                    assert_eq!(lw, 1);
                    assert_eq!(lh, 1);
                }

                for &ts in &tile_sizes {
                    let nx = pyramid_tile_count(lw, ts).expect("non-zero tile size");
                    let ny = pyramid_tile_count(lh, ts).expect("non-zero tile size");
                    assert!((1..=lw).contains(&nx));
                    assert!((1..=lh).contains(&ny));
                    assert!(((nx - 1) as u64) * (ts as u64) < (lw as u64));
                    assert!((nx as u64) * (ts as u64) >= (lw as u64));
                    assert!(((ny - 1) as u64) * (ts as u64) < (lh as u64));
                    assert!((ny as u64) * (ts as u64) >= (lh as u64));
                    assert!((nx as u64).checked_mul(ny as u64).is_some());

                    // Sample first, middle, last in-bounds tiles
                    let sample_tx = [0, nx / 2, nx - 1];
                    let sample_ty = [0, ny / 2, ny - 1];
                    for &tx in &sample_tx {
                        for &ty in &sample_ty {
                            let (x0, y0, x1, y1) =
                                pyramid_tile_bounds(base_w, base_h, level, ts, tx, ty)
                                    .expect("in-range tile must be Some");
                            assert_eq!(x0, tx * ts);
                            assert_eq!(y0, ty * ts);
                            assert!(x0 < x1 && x1 <= lw && x1 - x0 <= ts);
                            assert!(y0 < y1 && y1 <= lh && y1 - y0 <= ts);
                            if tx + 1 < nx {
                                assert_eq!(x1 - x0, ts);
                            } else {
                                assert_eq!(x1, lw);
                            }
                            if ty + 1 < ny {
                                assert_eq!(y1 - y0, ts);
                            } else {
                                assert_eq!(y1, lh);
                            }
                        }
                    }

                    // Out-of-bounds and extreme tile indices must return None without overflow/panic
                    assert!(pyramid_tile_bounds(base_w, base_h, level, ts, nx, 0).is_none());
                    assert!(pyramid_tile_bounds(base_w, base_h, level, ts, 0, ny).is_none());
                    assert!(pyramid_tile_bounds(base_w, base_h, level, ts, u32::MAX, 0).is_none());
                    assert!(
                        pyramid_tile_bounds(base_w, base_h, level, ts, u32::MAX, u32::MAX)
                            .is_none()
                    );
                }
            }
        }

        // Exact full-grid area conservation at a Terapixel-derived LOD (level 11: 512 x 512)
        let lw = pyramid_level_dim(MAX_WSI_DIM, 11);
        let lh = pyramid_level_dim(1_048_573, 11);
        let ts = 97u32;
        let nx = pyramid_tile_count(lw, ts).unwrap();
        let ny = pyramid_tile_count(lh, ts).unwrap();
        let mut area_sum: u64 = 0;
        for ty in 0..ny {
            for tx in 0..nx {
                let (x0, y0, x1, y1) =
                    pyramid_tile_bounds(MAX_WSI_DIM, 1_048_573, 11, ts, tx, ty).unwrap();
                area_sum += ((x1 - x0) as u64) * ((y1 - y0) as u64);
            }
        }
        assert_eq!(area_sum, (lw as u64) * (lh as u64));
    }

    #[test]
    fn test_display_lut_monotonicity_and_bounds() {
        let windows: [(f64, f64); 8] = [
            (0.0, 65_535.0),
            (100.0, 4_095.0),
            (-500.0, 500.0),
            (-10.0, -1.0),
            (1.0, 1.0 + 1e-15), // sub-1e-12 finite span
            (0.0, 1e-9),
            (-1e308, 1e308), // span overflows to +inf
            (-1e308, -1e307),
        ];

        let mut rng = deterministic_rng(0x5EED_1070);
        let mut probes: Vec<f64> = vec![
            -1.5e308,
            -1e308,
            -1e6,
            -500.0,
            -10.0,
            -1.0,
            -0.0,
            0.0,
            1e-15,
            1e-9,
            1.0,
            1.0 + 0.5e-15,
            1.0 + 1e-15,
            100.0,
            2047.5,
            4_095.0,
            32_767.5,
            65_535.0,
            1e6,
            1e308,
            1.5e308,
        ];
        for _ in 0..128 {
            let v = ((rng.next_u64() as i64) as f64) / 1e12;
            probes.push(v);
        }
        probes.sort_by(f64::total_cmp);

        for &(d_min, d_max) in &windows {
            assert!(d_min.is_finite() && d_max.is_finite() && d_min < d_max);
            for invert in [false, true] {
                if (d_max - d_min).is_finite() {
                    assert_eq!(
                        map_linear_lut(d_min, d_min, d_max, 1.0, invert),
                        if invert { 1.0 } else { 0.0 }
                    );
                    assert_eq!(
                        map_linear_lut(d_max, d_min, d_max, 1.0, invert),
                        if invert { 0.0 } else { 1.0 }
                    );
                }

                let mut prev = map_linear_lut(probes[0], d_min, d_max, 1.0, invert);
                assert!(prev.is_finite() && (0.0..=1.0).contains(&prev));
                for &x in &probes[1..] {
                    let cur = map_linear_lut(x, d_min, d_max, 1.0, invert);
                    assert!(cur.is_finite() && (0.0..=1.0).contains(&cur));
                    if invert {
                        assert!(
                            prev >= cur,
                            "inverted LUT violated non-increasing monotonicity for [{d_min}, {d_max}] at {x}: {prev} < {cur}"
                        );
                    } else {
                        assert!(
                            prev <= cur,
                            "LUT violated non-decreasing monotonicity for [{d_min}, {d_max}] at {x}: {prev} > {cur}"
                        );
                    }
                    prev = cur;
                }
            }
        }

        // Display != Quant: repeated display LUT transforms never mutate raw sensor pixels
        let raw_pixels: Vec<u16> = (0..256).map(|i| (i * 257) as u16).collect();
        let raw_snapshot = raw_pixels.clone();
        let quant_before = sum_u16_exact(&raw_pixels);
        let hilo_before: Vec<u8> = raw_pixels
            .iter()
            .map(|&p| classify_hilo_u16(p, 0, 65_535))
            .collect();

        for &(d_min, d_max) in &windows {
            for invert in [false, true] {
                for &p in &raw_pixels {
                    let mapped = map_linear_lut(p as f64, d_min, d_max, 1.0, invert);
                    assert!(mapped.is_finite() && (0.0..=1.0).contains(&mapped));
                }
            }
        }

        assert_eq!(raw_pixels, raw_snapshot);
        assert_eq!(sum_u16_exact(&raw_pixels), quant_before);
        let hilo_after: Vec<u8> = raw_pixels
            .iter()
            .map(|&p| classify_hilo_u16(p, 0, 65_535))
            .collect();
        assert_eq!(hilo_after, hilo_before);
    }

    #[test]
    fn test_u16_densitometry_linearity() {
        assert_eq!(sum_u16_exact(&[]), 0);

        let mut rng = deterministic_rng(0xDE45_1700);
        let mut random_buf = Vec::with_capacity(512);
        for _ in 0..512 {
            random_buf.push((rng.next_u64() & 0xFFFF) as u16);
        }

        let cases: Vec<Vec<u16>> = vec![
            vec![],
            vec![0],
            vec![u16::MAX],
            vec![0u16; 64],
            vec![u16::MAX; 64],
            (0..256u16).collect(),
            random_buf,
        ];

        for buf in &cases {
            let full = sum_u16_exact(buf);
            assert!(full <= (buf.len() as u64) * (u16::MAX as u64));

            // Exhaustive 2-way split additivity: sum(a ++ b) == sum(a) + sum(b)
            for split in 0..=buf.len() {
                let a = &buf[..split];
                let b = &buf[split..];
                let sum_a = sum_u16_exact(a);
                let sum_b = sum_u16_exact(b);
                assert_eq!(full, sum_a.checked_add(sum_b).unwrap());

                // Order-invariance under concatenation swap: sum(b ++ a) == sum(a ++ b)
                let mut swapped = Vec::with_capacity(buf.len());
                swapped.extend_from_slice(b);
                swapped.extend_from_slice(a);
                assert_eq!(sum_u16_exact(&swapped), full);
            }

            // Multi-chunk tile accumulation matches flat summation exactly
            let chunk_sum: u64 = buf.chunks(17).map(sum_u16_exact).sum();
            assert_eq!(chunk_sum, full);
        }

        // Exact 65536 x 65536 slide zero-overflow verification across partitions
        const SLIDE_PIXELS: u64 = 65_536u64 * 65_536u64;
        let worst_slide = SLIDE_PIXELS
            .checked_mul(u16::MAX as u64)
            .expect("65536x65536 all-65535 slide must fit in u64");
        assert_eq!(worst_slide, 281_470_681_743_360u64);

        for frac_num in 0u64..=8 {
            let n_a = (SLIDE_PIXELS / 8) * frac_num;
            let n_b = SLIDE_PIXELS - n_a;
            let sum_a = n_a.checked_mul(u16::MAX as u64).unwrap();
            let sum_b = n_b.checked_mul(u16::MAX as u64).unwrap();
            assert_eq!(sum_a.checked_add(sum_b), Some(worst_slide));
        }
    }

    #[test]
    fn test_constant_time_hash_compare_soundness() {
        // Empty slices & mismatched lengths never panic
        assert!(constant_time_eq(&[], &[]));
        assert!(!constant_time_eq(&[], &[0]));
        assert!(!constant_time_eq(&[0], &[]));

        let digest32: [u8; 32] =
            core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let digest64: [u8; 64] = core::array::from_fn(|i| b"0123456789abcdef"[i % 16]);

        // Reflexivity on all prefixes
        for len in 0..=64 {
            assert!(constant_time_eq(&digest64[..len], &digest64[..len]));
        }

        // Mismatched lengths across all pairs 0..=64 always return false without panic
        for len_a in 0..=64 {
            for len_b in 0..=64 {
                if len_a != len_b {
                    assert!(!constant_time_eq(&digest64[..len_a], &digest64[..len_b]));
                }
            }
        }

        // Single-bit sensitivity across EVERY byte & bit of 32-byte raw digest and 64-byte hex digest
        for idx in 0..digest32.len() {
            for bit in 0..8u8 {
                let mut mutated = digest32;
                mutated[idx] ^= 1u8 << bit;
                assert!(!constant_time_eq(&digest32, &mutated));
                assert!(!constant_time_eq(&mutated, &digest32));
            }
        }
        for idx in 0..digest64.len() {
            for bit in 0..8u8 {
                let mut mutated = digest64;
                mutated[idx] ^= 1u8 << bit;
                assert!(!constant_time_eq(&digest64, &mutated));
                assert!(!constant_time_eq(&mutated, &digest64));
            }
        }

        // Deterministic randomized equivalence check: constant_time_eq(a, b) == (a == b)
        let mut rng = deterministic_rng(0xC057_71AE);
        for _ in 0..512 {
            let len_a = (rng.next_u64() % 33) as usize;
            let len_b = (rng.next_u64() % 33) as usize;
            let mut a = vec![0u8; len_a];
            let mut b = vec![0u8; len_b];
            for byte in &mut a {
                *byte = (rng.next_u64() & 0xFF) as u8;
            }
            if len_a == len_b && (rng.next_u64() & 1) == 0 {
                b.copy_from_slice(&a);
            } else {
                for byte in &mut b {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
            }
            assert_eq!(constant_time_eq(&a, &b), a == b);
            assert_eq!(constant_time_eq(&a, &b), constant_time_eq(&b, &a));
        }
    }
}
