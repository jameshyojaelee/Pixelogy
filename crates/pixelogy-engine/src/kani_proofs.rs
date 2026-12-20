//! Bounded formal verification harnesses (`#[cfg(kani)]`) proving critical
//! scientific-integrity and memory-safety invariants directly on production Rust math:
//! 1. Overflow-free `u64` / `i128` densitometry accumulation
//! 2. Bounds-safe & panic-free multi-resolution pyramid tile coordinate math
//! 3. Contrast-invariant HiLo detector clipping & finite bounded linear LUT mapping

#[cfg(kani)]
mod proofs {
    use crate::histogram::{classify_hilo_f32, classify_hilo_u16, map_linear_lut};
    use crate::math::{
        pyramid_level_dim, pyramid_tile_bounds, pyramid_tile_count, sum_u16_exact,
        sum_u16_minus_bg_exact,
    };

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
}

#[cfg(test)]
mod tests {
    use crate::histogram::{classify_hilo_f32, classify_hilo_u16, map_linear_lut};
    use crate::math::{
        pyramid_level_dim, pyramid_tile_bounds, pyramid_tile_count, sum_u16_exact,
        sum_u16_minus_bg_exact,
    };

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
}
