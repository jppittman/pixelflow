//! Coverage of an outline under any differentiable, locally invertible
//! coordinate map via Stokes' theorem and Gauss–Legendre quadrature.
//!
//! Pulling the outline's quadratic control points through the local inverse
//! Jacobian `J⁻¹` places the sample at `(0, 0)` and the pixel filter in fixed
//! pixel-relative coordinates (`[-½, ½]²` for [`Filter::Box`], `[-1, 1]²` for
//! [`Filter::Smooth`]). Original segments are kept unsplit until pullback
//! because a rotation or warp can turn any edge vertical or introduce new
//! interior extrema.

use super::{FillRule, SignedArea, constant as k, formula, row_at};
use crate::vector::outline::{Outline, Segment};
use pixelflow_core::{DiscreteManifold, Kernel};

/// Separable pixel filter used by [`coverage_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Filter {
    /// Exact unit box filter `W = 1_{[-½, ½]²}`, evaluated by exact 2-point
    /// Gauss–Legendre Stokes quadrature on `[t_left, t_right]` plus the
    /// right-edge term `y(t₁) − y(t_right)`.
    #[default]
    Box,
    /// Separable C¹ cubic smoothstep filter on `[-1, 1]²`:
    /// `φ(u) = ¾(1 − u²)`, `ψ(v) = ¾(1 − v²)`, CDF
    /// `Φ(u) = smoothstep((u + 1) / 2)` clamped to `[0, 1]`, evaluated by
    /// 4-point Gauss–Legendre Stokes quadrature on `[t₀, t₁]` without
    /// horizontal root clipping.
    Smooth,
}

impl Filter {
    fn half_width(self) -> f32 {
        match self {
            Self::Box => 0.5,
            Self::Smooth => 1.0,
        }
    }
}

/// Filter an outline through the pixel footprint derived from the two
/// local coordinates under [`FillRule::NonZero`] and [`Filter::Box`].
///
/// Supply coordinates at pixel centers, before filtering. For nonsingular
/// affine maps this uses the full transformed square. Smooth nonlinear maps
/// use their tangent at each sample. The caller must provide a differentiable,
/// locally invertible map over the drawing.
#[must_use]
pub fn coverage_at(outline: &Outline, uv: [&Kernel; 2]) -> Kernel {
    coverage_with(outline, uv, FillRule::NonZero, Filter::Box)
}

/// Filter an outline through the pixel footprint derived from `[u, v]` under
/// an explicit [`FillRule`] and separable pixel [`Filter`].
#[must_use]
pub fn coverage_with(
    outline: &Outline,
    [u, v]: [&Kernel; 2],
    rule: FillRule,
    filter: Filter,
) -> Kernel {
    let Some(bounds) = outline.bounds() else {
        return k(0.0);
    };
    let mut rows = Vec::new();
    for segment in outline.segments() {
        let p = segment.from();
        let q = segment.to();
        if p == q {
            continue;
        }
        let (step, bend) = match segment {
            Segment::Line { .. } => ([(q[0] - p[0]) * 0.5, (q[1] - p[1]) * 0.5], [0.0, 0.0]),
            Segment::Quad { control, .. } => {
                let step = [control[0] - p[0], control[1] - p[1]];
                (
                    step,
                    [q[0] - control[0] - step[0], q[1] - control[1] - step[1]],
                )
            }
        };
        // Only the starting point translates; extrema depend on the linear part alone.
        rows.extend([p[0], p[1], step[0], step[1], bend[0], bend[1]]);
    }
    if rows.is_empty() {
        return k(0.0);
    }
    let count = rows.len() / 6;
    let table = DiscreteManifold::new(rows, 6, count).kernel();
    let frame = formula::Pullback::from_uv(u, v);

    let area = Kernel::<pixelflow_core::Real>::sum_over(
        u32::try_from(count).expect("too many segments"),
        |i| {
            let segment = core::array::from_fn(row_at(&table, i));
            match filter {
                Filter::Box => frame.stokes_piece_box(segment),
                Filter::Smooth => frame.stokes_piece_smooth(segment),
            }
        },
    );

    let cov = rule.coverage(&SignedArea(area));
    frame.mask_to_bounds(cov, bounds, filter.half_width())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::loop_blinn::glyph;
    use pixelflow_core::{Lattice};

    fn bake(kernel: &Kernel, width: usize, height: usize) -> Vec<f32> {
        let compiled = pixelflow_core::Lattice::new([width as u32, height as u32]).compile(kernel);
        Lattice::frame(width, height)
            .collapse(&compiled)
            .into_buffer()
    }

    fn quad_disk(cx: f32, cy: f32, r: f32) -> Outline {
        let on = [[cx + r, cy], [cx, cy + r], [cx - r, cy], [cx, cy - r]];
        let off = [
            [cx + r, cy + r],
            [cx - r, cy + r],
            [cx - r, cy - r],
            [cx + r, cy - r],
        ];
        let mut b = Outline::builder();
        b.move_to(on[0]);
        for i in 0..4 {
            b.quad_to(off[i], on[(i + 1) % 4]);
        }
        b.close().build()
    }

    fn crescent_outline(cx: f32, cy: f32, r: f32) -> Outline {
        Outline::builder()
            .move_to([cx, cy - r])
            .quad_to([cx + 1.35 * r, cy], [cx, cy + r])
            .quad_to([cx + 0.35 * r, cy], [cx, cy - r])
            .close()
            .build()
    }

    fn sharp_hook(cx: f32, cy: f32) -> Outline {
        Outline::builder()
            .move_to([cx - 8.0, cy - 6.0])
            .quad_to([cx + 18.0, cy + 16.0], [cx + 2.0, cy - 10.0])
            .quad_to([cx - 12.0, cy + 10.0], [cx - 8.0, cy - 6.0])
            .close()
            .build()
    }

    #[test]
    fn stokes_gauss_legendre_matches_loop_blinn_exact_area() {
        let (w, h) = (48, 48);
        let x = Kernel::x();
        let y = Kernel::y();
        for (name, outline) in [
            ("disk", quad_disk(24.3, 23.7, 14.5)),
            ("crescent", crescent_outline(20.2, 24.4, 15.0)),
            ("sharp_hook", sharp_hook(24.0, 24.0)),
        ] {
            let ref_buf = bake(&glyph(&outline).kernel(), w, h);
            let gl_buf = bake(&coverage_at(&outline, [&x, &y]), w, h);
            let max_diff = ref_buf
                .iter()
                .zip(&gl_buf)
                .map(|(&a, &b)| {
                    assert!(b.is_finite(), "{name}: non-finite coverage");
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "{name}: 2-pt GL Stokes diverged from loop_blinn by {max_diff}"
            );
        }
    }

    #[test]
    fn coverage_with_smooth_filter_is_in_unit_range_and_exact_inside_outside() {
        let (w, h) = (48, 48);
        let outline = quad_disk(24.0, 24.0, 12.0);
        let x = Kernel::x();
        let y = Kernel::y();
        let buf = bake(
            &coverage_with(&outline, [&x, &y], FillRule::NonZero, Filter::Smooth),
            w,
            h,
        );
        let mut saw_edge = false;
        for py in 0..h {
            for px in 0..w {
                let c = buf[py * w + px];
                assert!(
                    c.is_finite() && (0.0..=1.0).contains(&c),
                    "smooth coverage out of [0, 1] at ({px}, {py}): {c}"
                );
                if c > 0.05 && c < 0.95 {
                    saw_edge = true;
                }
            }
        }
        assert!(saw_edge, "expected smooth fractional values on edges");
        // Deep inside (center at 24, 24) must be exact 1.0.
        assert_eq!(buf[24 * w + 24], 1.0, "center must read exact 1.0");
        assert_eq!(buf[22 * w + 26], 1.0, "interior pixel must read exact 1.0");
        // Far outside must be exact 0.0.
        assert_eq!(buf[2 * w + 2], 0.0, "exterior pixel must read exact 0.0");
        assert_eq!(buf[45 * w + 45], 0.0, "exterior pixel must read exact 0.0");
    }

    #[test]
    fn coverage_with_even_odd_punches_holes() {
        let (w, h) = (48, 48);
        // Two concentric disks with the SAME winding direction.
        let mut outline = quad_disk(24.0, 24.0, 16.0);
        outline.append(quad_disk(24.0, 24.0, 7.0));
        let x = Kernel::x();
        let y = Kernel::y();

        for filter in [Filter::Box, Filter::Smooth] {
            let nz = bake(
                &coverage_with(&outline, [&x, &y], FillRule::NonZero, filter),
                w,
                h,
            );
            let eo = bake(
                &coverage_with(&outline, [&x, &y], FillRule::EvenOdd, filter),
                w,
                h,
            );
            // Center (winding = 2): filled under NonZero, punched hole under EvenOdd.
            assert_eq!(nz[24 * w + 24], 1.0, "{filter:?}: NonZero center filled");
            assert_eq!(eo[24 * w + 24], 0.0, "{filter:?}: EvenOdd center punched");
            // Ring midpoint (x = 35, y = 24, distance 11 from center, between r=7 and r=16): filled under both.
            assert_eq!(nz[24 * w + 35], 1.0, "{filter:?}: NonZero ring filled");
            assert_eq!(eo[24 * w + 35], 1.0, "{filter:?}: EvenOdd ring filled");
            // Outside: empty under both.
            assert_eq!(nz[2 * w + 2], 0.0, "{filter:?}: NonZero outside empty");
            assert_eq!(eo[2 * w + 2], 0.0, "{filter:?}: EvenOdd outside empty");
        }
    }

    #[test]
    fn coverage_at_under_nonlinear_warp_and_rotation() {
        let (w, h) = (48, 48);
        // Local quadratic disk centered at (0, 0) of radius 10.
        let outline = quad_disk(0.0, 0.0, 10.0);

        // Smooth nonlinear map: rotation + squash + gentle sinusoidal bend.
        let theta = 0.55f32;
        let (sin_t, cos_t) = theta.sin_cos();
        let sx = 0.85f32;
        let sy = 1.25f32;
        let amp = 1.5f32;
        let freq = 0.12f32;

        let x = Kernel::x().sub(&k(24.0));
        let y = Kernel::y().sub(&k(24.0));
        let rx = x.mul(&k(cos_t)).add(&y.mul(&k(sin_t)));
        let ry = y.mul(&k(cos_t)).sub(&x.mul(&k(sin_t)));
        let u = rx.mul(&k(sx)).add(&ry.mul(&k(freq)).sin().mul(&k(amp)));
        let v = ry.mul(&k(sy));

        let actual = bake(&coverage_at(&outline, [&u, &v]), w, h);

        // Independent f64 supersampled area oracle on the exact warped map.
        let map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            let rx = x * f64::from(cos_t) + y * f64::from(sin_t);
            let ry = y * f64::from(cos_t) - x * f64::from(sin_t);
            let uu = rx * f64::from(sx) + (ry * f64::from(freq)).sin() * f64::from(amp);
            let vv = ry * f64::from(sy);
            (uu, vv)
        };
        let inside_quad_disk = |uu: f64, vv: f64| -> bool {
            let r = 10.0f64;
            let ax = uu.abs();
            let ay = vv.abs();
            if ax > r || ay > r {
                return false;
            }
            let t = 1.0 - (1.0 - ay / r).max(0.0).sqrt();
            let x_edge = r * (1.0 - t * t);
            ax < x_edge
        };

        let sub = 16usize;
        let inv_n2 = 1.0 / ((sub * sub) as f64);
        let mut max_err = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut hits = 0usize;
                for sy_i in 0..sub {
                    let y_s = py as f64 - 0.5 + (sy_i as f64 + 0.5) / sub as f64;
                    for sx_i in 0..sub {
                        let x_s = px as f64 - 0.5 + (sx_i as f64 + 0.5) / sub as f64;
                        let (uu, vv) = map_f64(x_s, y_s);
                        if inside_quad_disk(uu, vv) {
                            hits += 1;
                        }
                    }
                }
                let expected = hits as f64 * inv_n2;
                let got = f64::from(actual[py * w + px]);
                assert!(got.is_finite());
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(
            max_err < 0.025,
            "warped & rotated coverage max error vs 16x16 f64 oracle: {max_err}"
        );
    }

    #[test]
    fn outline_coverage_at_map_matches_coverage_at_under_affine_and_nonlinear_warps() {
        use crate::coord::Map;

        let (w, h) = (36, 36);
        let outline = quad_disk(0.0, 0.0, 8.0);
        let base = outline.coverage();

        // 1. Identity map.
        let id = Map::id();
        assert_eq!(
            bake(base.at(&id).kernel(), w, h),
            bake(&coverage_at(&outline, id.pair()), w, h),
            "identity map mismatch"
        );

        // 2. Translate + rotate + anisotropic scale.
        let affine = Map::translate(18.0, 18.0)
            .then(Map::rotate(0.65))
            .then(Map::scale(1.3, 0.8));
        let via_at = bake(base.at(&affine).kernel(), w, h);
        let via_direct = bake(&coverage_at(&outline, affine.pair()), w, h);
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "affine .at mismatch at {i}: {a} vs {b}"
            );
        }

        // 3. Nonlinear swirl warp.
        let swirl = Map::translate(18.0, 18.0)
            .then(Map::rotate(Kernel::x().hypot(&Kernel::y()).mul(&k(0.05))));
        let via_at = bake(base.at(&swirl).kernel(), w, h);
        let via_direct = bake(&coverage_at(&outline, swirl.pair()), w, h);
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "swirl .at mismatch at {i}: {a} vs {b}"
            );
        }

        // 4. Smooth + EvenOdd composed through Map.
        let smooth_cov = outline.coverage_with(FillRule::EvenOdd, Filter::Smooth);
        let via_at = bake(smooth_cov.at(&affine).kernel(), w, h);
        let via_direct = bake(
            &coverage_with(&outline, affine.pair(), FillRule::EvenOdd, Filter::Smooth),
            w,
            h,
        );
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "smooth .at mismatch at {i}: {a} vs {b}"
            );
        }
    }
    #[test]
    fn coverage_with_sheared_frame_matches_oracle() {
        let (w, h) = (48, 48);
        let outline = quad_disk(0.0, 0.0, 10.0);

        // Asymmetric affine shear: J = [[1.0, 0.8], [-0.25, 1.0]], det(J) = 1.2.
        // Distinct off-diagonal entries (du/dy = 0.8, dv/dx = -0.25) ensure
        // swapping the off-diagonal Jacobian terms fails loudly on both filters.
        let b_shear = 0.8f32;
        let c_shear = -0.25f32;

        let x = Kernel::x().sub(&k(24.0));
        let y = Kernel::y().sub(&k(24.0));
        let u = x.add(&y.mul(&k(b_shear)));
        let v = x.mul(&k(c_shear)).add(&y);

        let map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            (x + f64::from(b_shear) * y, f64::from(c_shear) * x + y)
        };
        let inside_quad_disk = |uu: f64, vv: f64| -> bool {
            let r = 10.0f64;
            let ax = uu.abs();
            let ay = vv.abs();
            if ax > r || ay > r {
                return false;
            }
            let t = 1.0 - (1.0 - ay / r).max(0.0).sqrt();
            let x_edge = r * (1.0 - t * t);
            ax < x_edge
        };

        let transposed_map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            (x + f64::from(c_shear) * y, f64::from(b_shear) * x + y)
        };

        // 1. Box filter on [-0.5, 0.5]^2.
        let actual_box = bake(
            &coverage_with(&outline, [&u, &v], FillRule::NonZero, Filter::Box),
            w,
            h,
        );
        let sub_box = 16usize;
        let inv_n2 = 1.0 / ((sub_box * sub_box) as f64);
        let mut max_box_err = 0.0f64;
        let mut max_box_transposed_diff = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut hits = 0usize;
                let mut transposed_hits = 0usize;
                for sy_i in 0..sub_box {
                    let y_s = py as f64 - 0.5 + (sy_i as f64 + 0.5) / sub_box as f64;
                    for sx_i in 0..sub_box {
                        let x_s = px as f64 - 0.5 + (sx_i as f64 + 0.5) / sub_box as f64;
                        let (uu, vv) = map_f64(x_s, y_s);
                        if inside_quad_disk(uu, vv) {
                            hits += 1;
                        }
                        let (tu, tv) = transposed_map_f64(x_s, y_s);
                        if inside_quad_disk(tu, tv) {
                            transposed_hits += 1;
                        }
                    }
                }
                let expected = hits as f64 * inv_n2;
                let transposed = transposed_hits as f64 * inv_n2;
                let got = f64::from(actual_box[py * w + px]);
                assert!(got.is_finite());
                max_box_err = max_box_err.max((got - expected).abs());
                max_box_transposed_diff = max_box_transposed_diff.max((got - transposed).abs());
            }
        }
        assert!(
            max_box_err < 0.02,
            "sheared Box coverage max error vs 16x16 f64 oracle: {max_box_err}"
        );
        assert!(
            max_box_transposed_diff > 0.5,
            "sheared Box test should distinguish transposed Jacobian: {max_box_transposed_diff}"
        );

        // 2. Smooth filter on [-1, 1]^2 with separable weight 3/4 * (1 - d^2).
        let actual_smooth = bake(
            &coverage_with(&outline, [&u, &v], FillRule::NonZero, Filter::Smooth),
            w,
            h,
        );
        let sub_smooth = 24usize;
        let mut max_smooth_err = 0.0f64;
        let mut max_smooth_transposed_diff = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut weight_hit = 0.0f64;
                let mut weight_transposed = 0.0f64;
                let mut weight_total = 0.0f64;
                for sy_i in 0..sub_smooth {
                    let dy = -1.0 + 2.0 * (sy_i as f64 + 0.5) / sub_smooth as f64;
                    let wy = 0.75 * (1.0 - dy * dy);
                    let y_s = py as f64 + dy;
                    for sx_i in 0..sub_smooth {
                        let dx = -1.0 + 2.0 * (sx_i as f64 + 0.5) / sub_smooth as f64;
                        let wx = 0.75 * (1.0 - dx * dx);
                        let w_xy = wx * wy;
                        weight_total += w_xy;
                        let (uu, vv) = map_f64(px as f64 + dx, y_s);
                        if inside_quad_disk(uu, vv) {
                            weight_hit += w_xy;
                        }
                        let (tu, tv) = transposed_map_f64(px as f64 + dx, y_s);
                        if inside_quad_disk(tu, tv) {
                            weight_transposed += w_xy;
                        }
                    }
                }
                let expected = weight_hit / weight_total;
                let transposed = weight_transposed / weight_total;
                let got = f64::from(actual_smooth[py * w + px]);
                assert!(got.is_finite());
                max_smooth_err = max_smooth_err.max((got - expected).abs());
                max_smooth_transposed_diff =
                    max_smooth_transposed_diff.max((got - transposed).abs());
            }
        }
        assert!(
            max_smooth_err < 0.08,
            "sheared Smooth coverage max error vs 24x24 f64 oracle: {max_smooth_err}"
        );
        assert!(
            max_smooth_transposed_diff > 0.5,
            "sheared Smooth test should distinguish transposed Jacobian: {max_smooth_transposed_diff}"
        );
    }
}
