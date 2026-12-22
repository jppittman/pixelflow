//! A shape answers a distance query up to a requested reach. For every
//! threshold t >= 0, bounds(t) contains every point with distance <= t.
//! The host constructs bounds and Kernel expressions together, once per scene.
//!
//! [`Point::surface`] groups hits in one local space. Each [`Hit`]
//! supplies continuous coverage. [`Surface::select`] uses their combined
//! support to skip the complete material outside its antialiasing fringe.
use crate::colors::Rgba;
use pixelflow_core::{DiscreteManifold, Kernel};
/// Paint a signed distance measured in pixels with a one-pixel antialiasing ramp.
#[must_use]
pub fn paint(material: impl Into<Rgba>, distance: &Kernel, back: &Rgba) -> Rgba {
    crate::colors::tint(material, k(0.5).sub(distance), back)
}

/// Coverage in `[0, 1]` for a signed distance already measured in screen pixels.
#[must_use]
pub fn crisp(distance: &Kernel) -> Kernel {
    fields::crisp_coverage(distance.clone())
}

/// Screen-space antialiased coverage in `[0, 1]` using symbolic `DX`/`DY` gradient
/// normalization, valid under arbitrary smooth coordinate scales and warps.
#[must_use]
pub fn aa(distance: &Kernel) -> Kernel {
    fields::aa_coverage(distance.clone())
}

/// Compact quadratic halo in `[0, 1]` around a signed distance field out to `radius`.
///
/// # Panics
/// Panics if `radius` is not finite and positive.
#[must_use]
pub fn bloom(distance: &Kernel, radius: f32) -> Kernel {
    assert!(
        radius.is_finite() && radius > 0.,
        "invalid bloom radius {radius}"
    );
    fields::bloom_coverage(distance.clone(), k(radius))
}

/// Paint a soft quadratic halo around a signed distance field out to `radius`.
///
/// # Panics
/// Panics if `radius` is not finite and positive.
#[must_use]
pub fn paint_bloom(material: impl Into<Rgba>, distance: &Kernel, radius: f32, back: &Rgba) -> Rgba {
    crate::colors::tint(material, bloom(distance, radius), back)
}

/// Orthonormal local coordinates `([along, across], len)` for the segment `a -> b`.
/// `along` runs `0..len` from `a` to `b`; `across` is signed perpendicular distance.
#[must_use]
pub fn segment_frame(
    [x, y]: [&Kernel; 2],
    [ax, ay]: [&Kernel; 2],
    [bx, by]: [&Kernel; 2],
) -> ([Kernel; 2], Kernel) {
    let frame = fields::segment(ax.clone(), ay.clone(), bx.clone(), by.clone()).at(x, y);
    (
        [
            frame.project(fields::Segment::ALONG),
            frame.project(fields::Segment::ACROSS),
        ],
        frame.project(fields::Segment::LEN),
    )
}

pub use fields::unit_segment;

mod fields {
    use pixelflow_compiler::kernel;
    kernel! {
        fn radial(x: f32, y: f32) -> f32 {
            (x * x + y * y).sqrt()
        }
        pub fn oval_distance(r: impl Fn(f32, f32) -> f32, sy: impl Fn(f32, f32) -> f32) -> f32 {
            radial(X, Y * sy(X, Y)) - r(X, Y)
        }
        pub fn diamond_distance(r: impl Fn(f32, f32) -> f32, sy: impl Fn(f32, f32) -> f32) -> f32 {
            X.abs() + Y.abs() * sy(X, Y) - r(X, Y)
        }
        pub fn capsule_distance(half: impl Fn(f32, f32) -> f32, r: impl Fn(f32, f32) -> f32) -> f32 {
            radial((X.abs() - half(X, Y)).max(0.0), Y) - r(X, Y)
        }
        pub fn box_distance(rx: impl Fn(f32, f32) -> f32, ry: impl Fn(f32, f32) -> f32) -> f32 {
            (X.abs() - rx(X, Y)).max(Y.abs() - ry(X, Y))
        }
        pub fn petal_distance(
            radius: impl Fn(f32, f32) -> f32,
            slope: impl Fn(f32, f32) -> f32,
            base: impl Fn(f32, f32) -> f32,
        ) -> f32 {
            let strip = radial(X, Y.min(0.0)) - radius(X, Y);
            let wedge = X.abs() - (Y + 1.0) * slope(X, Y);
            strip.max(wedge).max(Y - base(X, Y))
        }
        pub fn wave_offset(
            frequency: impl Fn(f32, f32) -> f32,
            amplitude: impl Fn(f32, f32) -> f32,
        ) -> f32 {
            (X * frequency(X, Y) + Y).sin() * amplitude(X, Y)
        }
        pub fn falloff(radius: impl Fn(f32, f32) -> f32) -> f32 {
            let t = (1.0 - X.abs() / radius(X, Y)).clamp(0.0, 1.0);
            t * t
        }
        pub fn coverage(scale: impl Fn(f32, f32) -> f32) -> f32 {
            (0.5 - X * scale(X, Y)).clamp(0.0, 1.0)
        }
        /// Unsigned distance to the unit segment `(0, 0) -> (1, 0)`.
        pub fn unit_segment() -> f32 {
            (X - X.clamp(0.0, 1.0)).hypot(Y)
        }
        /// Local orthonormal frame along a segment `a -> b` plus its length.
        pub struct Segment {
            pub along: f32,
            pub across: f32,
            pub len: f32,
        }
        pub fn segment(
            ax: impl Fn(f32, f32) -> f32,
            ay: impl Fn(f32, f32) -> f32,
            bx: impl Fn(f32, f32) -> f32,
            by: impl Fn(f32, f32) -> f32,
        ) -> Segment {
            let ax0 = ax(X, Y);
            let ay0 = ay(X, Y);
            let dx = bx(X, Y) - ax0;
            let dy = by(X, Y) - ay0;
            let len = dx.hypot(dy);
            let safe = len.max(1e-6);
            let ux = dx / safe;
            let uy = dy / safe;
            let rx = X - ax0;
            let ry = Y - ay0;
            Segment {
                along: rx * ux + ry * uy,
                across: ry * ux - rx * uy,
                len,
            }
        }
        pub fn crisp_coverage(d: impl Fn(f32, f32) -> f32) -> f32 {
            (0.5 - d(X, Y)).clamp(0.0, 1.0)
        }
        pub fn aa_coverage(d: impl Fn(f32, f32) -> f32) -> f32 {
            let dist = d(X, Y);
            (0.5 - dist / DX(dist).hypot(DY(dist)).max(1e-6)).clamp(0.0, 1.0)
        }
        pub fn bloom_coverage(
            d: impl Fn(f32, f32) -> f32,
            radius: impl Fn(f32, f32) -> f32,
        ) -> f32 {
            let t = (1.0 - d(X, Y).max(0.0) / radius(0.0, 0.0)).clamp(0.0, 1.0);
            t * t
        }
    }
}
fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Local axis-aligned support of a distance query.
pub struct Bounds {
    lo: [f32; 2],
    hi: [f32; 2],
}

impl Bounds {
    fn centered(x: f32, y: f32) -> Self {
        Self {
            lo: [-x, -y],
            hi: [x, y],
        }
    }
    /// Union of both operands.
    #[must_use]
    pub fn union(self, b: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(b.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(b.hi[i])),
        }
    }
    /// Return a SIMD mask for points inside the box.
    #[must_use]
    pub fn contains(self, x: &Kernel, y: &Kernel) -> Kernel {
        let axis = |v: &Kernel, i: usize| v.ge(&k(self.lo[i])).and(&v.le(&k(self.hi[i])));
        axis(x, 0).and(&axis(y, 1))
    }
}

/// A distance valid up to the requested reach, with conservative support.
pub struct Sample {
    pub distance: Kernel,
    pub bounds: Bounds,
}

impl Sample {
    // Clamping only outside the box preserves every smaller sublevel set.
    fn guard(mut self, x: &Kernel, y: &Kernel, t: f32) -> Self {
        self.distance = self.bounds.contains(x, y).select(&self.distance, k(t));
        self
    }
}

/// A recipe evaluated at shader construction time.
pub struct Shape<F>(F);
/// Builds a distance kernel and support for a requested reach.
pub trait Field: Fn(&Kernel, &Kernel, f32) -> Sample {}
impl<F: Fn(&Kernel, &Kernel, f32) -> Sample> Field for F {}

impl<F: Field> Shape<F> {
    /// Evaluate for consumers insensitive to distances greater than or equal to t.
    pub fn sample(&self, x: &Kernel, y: &Kernel, t: f32) -> Sample {
        assert!(t.is_finite() && t >= 0.);
        (self.0)(x, y, t).guard(x, y, t)
    }
    /// Translate by (dx, dy).
    pub fn at(self, dx: f32, dy: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(&x.sub(&k(dx)), &y.sub(&k(dy)), t);
            for (i, v) in [dx, dy].into_iter().enumerate() {
                s.bounds.lo[i] += v;
                s.bounds.hi[i] += v;
            }
            s
        })
    }
    /// Reflect the right half about x=0.
    pub fn mirrored(self) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(&x.abs(), y, t);
            s.bounds.lo[0] = -s.bounds.hi[0];
            s
        })
    }
    /// Union of both operands.
    pub fn union<G: Field>(&self, other: &Shape<G>) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let a = (self.0)(x, y, t);
            let b = (other.0)(x, y, t);
            let bounds = a.bounds.union(b.bounds);
            // Disjoint at the requested reach: a single choice, with neither
            // distance needed in the gap. Overlap needs the actual minimum.
            let separated =
                (0..2).any(|i| a.bounds.hi[i] < b.bounds.lo[i] || b.bounds.hi[i] < a.bounds.lo[i]);
            let distance = if separated {
                a.bounds
                    .contains(x, y)
                    .select(&a.distance, &b.guard(x, y, t).distance)
            } else {
                a.guard(x, y, t).distance.min(&b.guard(x, y, t).distance)
            };
            Sample { distance, bounds }
        })
    }
    /// Remove another shape plus a margin.
    pub fn excluding<G: Field>(&self, other: &Shape<G>, margin: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t);
            let cut = other.sample(x, y, (margin + t).max(0.));
            s.distance = s.distance.max(&k(margin).sub(&cut.distance));
            s
        })
    }
    /// Offset the contour outward. Negative offsets erode it.
    pub fn expand(&self, r: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, (t + r).max(0.));
            s.distance = s.distance.sub(&k(r));
            s
        })
    }
    /// Multiply field values while pulling the requested reach back by the same factor.
    pub fn metric(self, factor: f32) -> Shape<impl Field> {
        assert!(factor.is_finite() && factor > 0.);
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t / factor);
            s.distance = s.distance.mul(&k(factor));
            s
        })
    }
    /// Draw one copy selected by a kernel. Bound the union of all possible placements.
    pub fn indexed(self, points: &[(f32, f32)], index: &Kernel) -> Shape<impl Field> {
        let n = points.len();
        assert!(n > 0 && points.iter().all(|(x, y)| x.is_finite() && y.is_finite()));
        let offsets = DiscreteManifold::new(
            points
                .iter()
                .map(|p| p.0)
                .chain(points.iter().map(|p| p.1))
                .collect(),
            n,
            2,
        )
        .kernel();
        let range = points
            .iter()
            .map(|&(x, y)| Bounds {
                lo: [x, y],
                hi: [x, y],
            })
            .reduce(Bounds::union)
            .expect("nonempty positions");
        let slot = index.round().clamp(&k(0.), &k((n - 1) as f32));
        shape(move |x, y, t| {
            let mut s = (self.0)(
                &x.sub(&offsets.at(&slot, k(0.))),
                &y.sub(&offsets.at(&slot, k(1.))),
                t,
            );
            for i in 0..2 {
                s.bounds.lo[i] += range.lo[i];
                s.bounds.hi[i] += range.hi[i];
            }
            s
        })
    }
    /// Keep a band of half-width r centered on the contour.
    pub fn stroke(self, r: f32) -> Shape<impl Field> {
        assert!(r.is_finite() && r >= 0.);
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t + r);
            s.distance = s.distance.abs().sub(&k(r));
            s
        })
    }
    /// Intersect with y <= edge.
    pub fn above(self, edge: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t);
            s.bounds.hi[1] = s.bounds.hi[1].min(edge + t);
            s.distance = s.distance.max(&y.sub(&k(edge)));
            s
        })
    }
    /// Intersect with y >= edge.
    pub fn below(self, edge: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t);
            s.bounds.lo[1] = s.bounds.lo[1].max(edge - t);
            s.distance = s.distance.max(&k(edge).sub(y));
            s
        })
    }
    /// Intersect with x <= edge.
    pub fn left_of(self, edge: f32) -> Shape<impl Field> {
        shape(move |x, y, t| {
            let mut s = (self.0)(x, y, t);
            s.bounds.hi[0] = s.bounds.hi[0].min(edge + t);
            s.distance = s.distance.max(&x.sub(&k(edge)));
            s
        })
    }
    /// Sinusoidal displacement in y. Its support covers every phase.
    pub fn flutter(self, phase: &Kernel, frequency: f32, amplitude: f32) -> Shape<impl Field> {
        assert!(frequency.is_finite() && amplitude.is_finite());
        shape(move |x, y, t| {
            let dy = fields::wave_offset(k(frequency), k(amplitude)).at(x, phase);
            let mut s = (self.0)(x, &y.add(&dy), t);
            s.bounds.lo[1] -= amplitude.abs();
            s.bounds.hi[1] += amplitude.abs();
            s
        })
    }
}
fn shape<F: Field>(f: F) -> Shape<F> {
    Shape(f)
}

/// A disk of the given radius.
#[must_use]
pub fn circle(radius: f32) -> Shape<impl Field> {
    ellipse(radius, 1.)
}
/// Scale the y coordinate before measuring radial distance.
#[must_use]
pub fn ellipse(radius: f32, y_scale: f32) -> Shape<impl Field> {
    assert!(y_scale.is_finite() && y_scale > 0. && radius.is_finite() && radius >= 0.);
    shape(move |x, y, t| Sample {
        distance: fields::oval_distance(k(radius), k(y_scale)).at(x, y),
        bounds: Bounds::centered(radius + t, (radius + t) / y_scale),
    })
}
/// L1 distance with a vertical scale.
#[must_use]
pub fn diamond(radius: f32, y_scale: f32) -> Shape<impl Field> {
    assert!(y_scale.is_finite() && y_scale > 0. && radius.is_finite() && radius >= 0.);
    shape(move |x, y, t| Sample {
        distance: fields::diamond_distance(k(radius), k(y_scale)).at(x, y),
        bounds: Bounds::centered(radius + t, (radius + t) / y_scale),
    })
}
/// A horizontal segment thickened by a disk.
#[must_use]
pub fn capsule(half_length: f32, radius: f32) -> Shape<impl Field> {
    assert!(half_length.is_finite() && half_length >= 0. && radius.is_finite() && radius >= 0.);
    shape(move |x, y, t| Sample {
        distance: fields::capsule_distance(k(half_length), k(radius)).at(x, y),
        bounds: Bounds::centered(half_length + radius + t, radius + t),
    })
}
/// A box with the given half-extents, using the max norm.
#[must_use]
pub fn rectangle(rx: f32, ry: f32) -> Shape<impl Field> {
    assert!(rx.is_finite() && rx >= 0. && ry.is_finite() && ry >= 0.);
    shape(move |x, y, t| Sample {
        distance: fields::box_distance(k(rx), k(ry)).at(x, y),
        bounds: Bounds::centered(rx + t, ry + t),
    })
}
/// A downward widening wedge clipped to a round-ended vertical strip.
#[must_use]
pub fn petal(radius: f32, slope: f32, base: f32) -> Shape<impl Field> {
    assert!(radius.is_finite() && radius >= 0. && slope.is_finite() && base.is_finite());
    shape(move |x, y, t| Sample {
        distance: fields::petal_distance(k(radius), k(slope), k(base)).at(x, y),
        bounds: Bounds {
            lo: [-radius - t, -radius - t],
            hi: [radius + t, base + t],
        },
    })
}

/// Local coordinates and pixels per distance unit.
#[derive(Clone, Copy)]
pub struct Point<'a> {
    pub x: &'a Kernel,
    pub y: &'a Kernel,
    scale: f32,
}

impl<'a> Point<'a> {
    /// Sample a local space at a finite positive drawable scale.
    #[must_use]
    pub fn new(x: &'a Kernel, y: &'a Kernel, scale: f32) -> Self {
        assert!(scale.is_finite() && scale > 0., "invalid SDF scale {scale}");
        Self { x, y, scale }
    }

    /// Evaluate a material and collect the support of all its distance queries.
    /// The material must equal the intended background outside that support.
    #[must_use]
    pub fn surface(self, material: impl FnOnce(&mut Samples<'a>) -> Rgba) -> Surface {
        let mut samples = Samples {
            point: self,
            bounds: None,
        };
        let color = material(&mut samples);
        let mask = samples
            .bounds
            .expect("a surface needs at least one hit")
            .contains(self.x, self.y);
        Surface { color, mask }
    }
}

/// Queries made by a material in one coordinate system. Only geometry
/// contributes to the bounding box, independent of material color.
pub struct Samples<'a> {
    point: Point<'a>,
    bounds: Option<Bounds>,
}

impl Samples<'_> {
    fn distance(&mut self, shape: &Shape<impl Field>, reach: f32) -> Kernel {
        let sample = shape.sample(self.point.x, self.point.y, reach);
        self.bounds = Some(
            self.bounds
                .map_or(sample.bounds, |b| b.union(sample.bounds)),
        );
        sample.distance
    }

    /// Antialias a signed distance across one pixel centered on its contour.
    pub fn hit(&mut self, shape: &Shape<impl Field>) -> Hit {
        let distance = self.distance(shape, 0.5 / self.point.scale);
        let coverage = fields::coverage(k(self.point.scale)).at(&distance, self.point.y);
        Hit { distance, coverage }
    }

    /// Quadratic falloff out to radius on either side of the contour.
    pub fn glow(&mut self, shape: &Shape<impl Field>, radius: f32) -> Hit {
        assert!(
            radius.is_finite() && radius > 0.,
            "invalid glow radius {radius}"
        );
        let distance = self.distance(shape, radius);
        let coverage = fields::falloff(k(radius)).at(&distance, self.point.y);
        Hit { distance, coverage }
    }
}

/// Continuous sample of a contour in the caller's coordinate system.
pub struct Hit {
    pub distance: Kernel,
    pub coverage: Kernel,
}

impl Hit {
    /// Modulate the coverage by a weight in `[0, 1]`.
    #[must_use]
    pub fn weighted(mut self, weight: impl Into<Kernel>) -> Self {
        self.coverage = self.coverage.mul(&weight.into());
        self
    }

    /// Apply a material with this sample's fractional coverage.
    #[must_use]
    pub fn over(&self, material: impl Into<Rgba>, background: &Rgba) -> Rgba {
        material.into().mix(&self.coverage, background)
    }
}

/// An antialiased material and its conservative support.
pub struct Surface {
    pub color: Rgba,
    pub mask: Kernel,
}

impl Surface {
    /// Outside the support, skip the entire material. Inside, the color
    /// already includes fractional coverage against its backdrop.
    #[must_use]
    pub fn select(&self, background: &Rgba) -> Rgba {
        self.color.select(&self.mask, background)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_includes_glow_and_fractional_coverage() {
        use pixelflow_core::Lattice;
        let sky = Rgba::rgb(0);
        let surface = Point::new(&Kernel::x(), &Kernel::y(), 1.).surface(|p| {
            let dot = circle(1.).at(3., 0.);
            let halo = p.glow(&dot, 2.).over(0xff0000, &sky);
            p.hit(&dot).over(0x00ff00, &halo)
        });
        let field = crate::render::packed::packed_kernel(&surface.select(&sky), [0, 8, 16, 24]);
        let image = Lattice::frame(9, 1).bake(&field);
        let words = image
            .buffer()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            words,
            [
                0xff000000, 0xff00003f, 0xff007f7f, 0xff00ff00, 0xff007f7f, 0xff00003f, 0xff000000,
                0xff000000, 0xff000000
            ]
        );
    }

    #[test]
    fn outline_reaches_past_both_mirrored_ears() {
        let head = ellipse(8., 2.);
        let ears = circle(2.).at(9., -6.).mirrored();
        let face = head.union(&ears);
        let outlined = face.expand(0.75);
        let sample = outlined.sample(&Kernel::x(), &Kernel::y(), 0.25);
        assert_eq!(sample.bounds.lo, [-12., -9.]);
        assert_eq!(sample.bounds.hi, [12., 4.5]);
    }

    #[test]
    fn clipped_stroke_includes_coverage_on_the_cut() {
        let arc = circle(6.).stroke(2.).left_of(3.).below(-2.);
        let sample = arc.sample(&Kernel::x(), &Kernel::y(), 0.5);
        assert_eq!(sample.bounds.lo, [-8.5, -2.5]);
        assert_eq!(sample.bounds.hi, [3.5, 8.5]);
    }

    #[test]
    fn flutter_covers_every_phase_and_both_amplitude_signs() {
        let phase = k(1.);
        for amplitude in [-2., 2.] {
            let ribbon = rectangle(10., 1.)
                .at(-12., -12.)
                .flutter(&phase, 0.32, amplitude);
            let sample = ribbon.sample(&Kernel::x(), &Kernel::y(), 0.25);
            assert_eq!(sample.bounds.lo, [-22.25, -15.25]);
            assert_eq!(sample.bounds.hi, [-1.75, -8.75]);
        }
    }

    #[test]
    fn unit_segment_matches_point_to_segment_distance() {
        use pixelflow_core::Lattice;
        let seg = unit_segment();
        for (x, y, want) in [
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.4, 3.0, 3.0),
            (-3.0, 4.0, 5.0),
            (4.0, -4.0, 5.0),
        ] {
            let got = Lattice::eval_at(&seg, x, y);
            assert!(
                (got - want).abs() < 1e-4,
                "unit_segment({x}, {y}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn segment_frame_builds_orthonormal_coordinates_and_handles_zero_length() {
        use pixelflow_core::Lattice;
        // 3-4-5 segment from (1, 2) to (4, 6): u = (0.6, 0.8), perp = (-0.8, 0.6), len = 5.
        let ([along, across], len) = segment_frame(
            [&Kernel::x(), &Kernel::y()],
            [&k(1.0), &k(2.0)],
            [&k(4.0), &k(6.0)],
        );
        for (x, y, want_along, want_across) in [
            (1.0, 2.0, 0.0, 0.0),
            (4.0, 6.0, 5.0, 0.0),
            (1.0 - 0.8 * 2.0, 2.0 + 0.6 * 2.0, 0.0, 2.0),
            (2.5 + 0.8, 4.0 - 0.6, 2.5, -1.0),
        ] {
            let a = Lattice::eval_at(&along, x, y);
            let c = Lattice::eval_at(&across, x, y);
            let l = Lattice::eval_at(&len, x, y);
            assert!((a - want_along).abs() < 2e-3, "along={a} want={want_along}");
            assert!(
                (c - want_across).abs() < 2e-3,
                "across={c} want={want_across}"
            );
            assert!((l - 5.0).abs() < 2e-3, "len={l}");
        }

        // Degenerate zero-length segment stays finite.
        let ([da, dc], dl) = segment_frame(
            [&Kernel::x(), &Kernel::y()],
            [&k(2.0), &k(3.0)],
            [&k(2.0), &k(3.0)],
        );
        for f in [&da, &dc, &dl] {
            let v = Lattice::eval_at(f, 5.0, 7.0);
            assert!(v.is_finite(), "degenerate segment produced non-finite {v}");
        }
    }

    #[test]
    fn aa_normalizes_scaled_sdf_gradient_via_symbolic_derivatives() {
        use pixelflow_core::Lattice;
        // Half-plane x >= 5 with slope 4 in screen X: d = 4 * (X - 5).
        // `crisp` treats d as already in pixels (slope 4 -> 0 at X = 5.25).
        // `aa` divides by |grad d| = 4, restoring exact 1-pixel AA ramp (0.25 at X = 5.25).
        let scaled = Kernel::x().sub(&k(5.0)).mul(&k(4.0));
        let cov_crisp = crisp(&scaled);
        let cov_aa = aa(&scaled);
        assert!((Lattice::eval_at(&cov_crisp, 5.25, 0.0) - 0.0).abs() < 2e-3);
        assert!((Lattice::eval_at(&cov_aa, 5.25, 0.0) - 0.25).abs() < 2e-3);
        assert!((Lattice::eval_at(&cov_aa, 5.0, 0.0) - 0.5).abs() < 2e-3);
        assert!((Lattice::eval_at(&cov_aa, 4.75, 0.0) - 0.75).abs() < 2e-3);
        assert!((Lattice::eval_at(&cov_aa, 3.0, 0.0) - 1.0).abs() < 2e-3);
        assert!((Lattice::eval_at(&cov_aa, 7.0, 0.0) - 0.0).abs() < 2e-3);
    }

    #[test]
    fn bloom_and_paint_bloom_follow_quadratic_falloff() {
        use pixelflow_core::Lattice;
        let d = Kernel::x().sub(&k(2.0));
        let b = bloom(&d, 4.0);
        for (x, want) in [
            (0.0, 1.0),
            (2.0, 1.0),
            (3.0, 0.5625),
            (4.0, 0.25),
            (6.0, 0.0),
            (9.0, 0.0),
        ] {
            let got = Lattice::eval_at(&b, x, 0.0);
            assert!((got - want).abs() < 1e-4, "bloom({x}) = {got}, want {want}");
        }

        let back = Rgba::rgb(0x000000);
        let lit = paint_bloom(0xff0000, &d, 4.0, &back);
        let packed = crate::render::packed::packed_kernel(&lit, [0, 8, 16, 24]);
        let row = Lattice::frame(7, 1).bake(&packed);
        let reds: Vec<u8> = row
            .buffer()
            .iter()
            .map(|p| p.to_bits().to_le_bytes()[0])
            .collect();
        assert_eq!(reds[0], 255);
        assert_eq!(reds[2], 255);
        assert!(
            (i16::from(reds[4]) - 63).abs() <= 1,
            "reds[4] = {}",
            reds[4]
        );
        assert_eq!(reds[6], 0);
    }
}
