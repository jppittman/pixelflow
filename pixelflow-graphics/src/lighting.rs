//! Diffuse environment light and local visibility for procedural surfaces.
//! Directions use one shared frame. RGB light intensities are linear.
use crate::scene3d::{Rgba, dot};
use pixelflow_compiler::kernel;
use pixelflow_core::{
    Kernel,
    harmonics::{SH_NORM, Sh2, ShFeatureMap},
};
use std::f32::consts::PI;

use crate::sdf::{Field, Shape};

/// Light reaching a receiver from the environment and a directional source.
/// Both fractions are one for a clear path.
pub struct Visibility {
    pub ambient: Kernel,
    pub direct: Kernel,
}

impl Visibility {
    /// Fraction of light removed from a material. Both strengths range
    /// from zero (ignore this term) to one (full contrast).
    #[must_use]
    pub fn occlusion(&self, ambient: Kernel, direct: Kernel) -> Kernel {
        let transmit = kernel!(|| 1.0 - Y * (1.0 - X));
        let light = transmit
            .at([Kernel::from(&self.ambient), Kernel::from(ambient)])
            .mul(&transmit.at([Kernel::from(&self.direct), Kernel::from(direct)]));
        Kernel::constant(1.).sub(&light)
    }
}

/// Lighting of a thin SDF in its local XY plane. Positive Z faces the viewer.
/// Spread is the tangent of the light's angular radius. Reach limits both
/// contact darkening and the penumbra in local distance units.
pub struct CutoutLight<'a> {
    pub ray: &'a crate::scene3d::Ray,
    pub spread: f32,
    pub reach: f32,
    pub footprint: f32,
}

impl CutoutLight<'_> {
    /// Trace from a receiver expressed in the occluder's local coordinates.
    /// A single intersection suffices for the whole composed contour.
    #[must_use]
    pub fn through(&self, shape: &Shape<impl Field>, [x, y, z]: [Kernel; 3]) -> Visibility {
        assert!(self.spread.is_finite() && self.spread >= 0.);
        assert!(self.footprint.is_finite() && self.footprint > 0.);
        assert!(self.reach.is_finite() && self.reach > 0.);
        let [dx, dy, dz] = self.ray.direction();
        // A parallel ray never crosses the sheet. Keep division defined
        // even where the SIMD batch also contains nonparallel rays.
        let zero = Kernel::constant(0.);
        let parallel = dz.abs().le(&zero);
        let t = z.neg().div(&parallel.select(Kernel::constant(1.), dz));
        let u = dx.mul_add(&t, &x);
        let v = dy.mul_add(&t, &y);
        // Construct the local field once. The two samples differ only
        // in their pullback from the receiver to the sheet.
        let contour = shape
            .sample(&Kernel::x(), &Kernel::y(), self.reach)
            .distance;
        let distance = contour.at([&u, &v]);
        let width = t
            .mul_add(
                &Kernel::constant(self.spread),
                &Kernel::constant(self.footprint),
            )
            .max(&Kernel::constant(self.footprint))
            .min(&Kernel::constant(self.reach));
        let direct = fields::transmission().at([distance, width]);
        let direct = parallel
            .or(&t.le(&zero))
            .select(Kernel::constant(1.), direct);
        Visibility {
            ambient: contact(contour.at([&x, &y]), &z, self.reach),
            direct,
        }
    }
}

/// Short-range ambient visibility estimate from distance to a sheet.
/// The falloff reaches one at the query radius, so truncated SDFs suffice.
#[must_use]
pub fn contact_visibility(
    shape: &Shape<impl Field>,
    [x, y, z]: [&Kernel; 3],
    reach: f32,
) -> Kernel {
    assert!(reach.is_finite() && reach > 0.);
    contact(shape.sample(x, y, reach).distance, z, reach)
}

fn contact(distance: Kernel, z: &Kernel, reach: f32) -> Kernel {
    let distance = distance.max(&Kernel::constant(0.)).hypot(z);
    fields::contact().at([distance, Kernel::constant(reach)])
}

mod fields {
    use super::kernel;
    kernel! {
        pub fn transmission() -> f32 {
            let t = (0.5 + 0.5 * X / Y).clamp(0.0,1.0);
            t*t*(3.0-2.0*t)
        }
        pub fn contact() -> f32 {
            let t = (X/Y).clamp(0.0,1.0);
            t*t*(3.0 - 2.0*t)
        }
        /// Project an orthographic disk onto the front of a unit sphere.
        /// Clamp to the equator for antialiasing samples beyond the rim.
        pub fn normal_x() -> f32 {
            X / (X * X + Y * Y).max(1.0).sqrt()
        }
        pub fn normal_z() -> f32 {
            (1.0 - X * X - Y * Y).max(0.0).sqrt()
        }

        /// X is squared distance in radii and Y is normal separation in radii.
        /// The projected solid angle of a spherical blocker divided by pi is
        /// cos(theta)/distance². Approximate partial horizon overlap by clipping
        /// the center cosine. Clamp at contact for intersecting proxy geometry.
        pub fn sphere_visibility() -> f32 {
            let squared = X.max(1.0);
            1.0 - (Y / squared.sqrt()).clamp(0.0, 1.0) / squared
        }
    }
}
use fields::{normal_x, normal_z, sphere_visibility};

/// Direction field normalized over a rounded sprite or a 3-D hit.
pub struct Normal([Kernel; 3]);

impl Normal {
    /// Screen offsets measured in projected radii, positive z toward the viewer.
    #[must_use]
    pub fn dome(x: &Kernel, y: &Kernel) -> Self {
        Self([
            normal_x().at([x, y]),
            normal_x().at([y, x]),
            normal_z().at([x, y]),
        ])
    }

    /// Normalize a nonzero direction, for example a surface gradient.
    #[must_use]
    pub fn from_direction(v: [Kernel; 3]) -> Self {
        let inv = dot(&v, &v).rsqrt();
        Self(v.map(|x| x.mul(&inv)))
    }

    /// Lambertian response to a unit light along the ray from the receiver.
    #[must_use]
    pub fn lambert(&self, to_light: &crate::scene3d::Ray) -> Kernel {
        dot(&self.0, to_light.direction()).max(&Kernel::constant(0.))
    }

    /// Fraction of diffuse ambient light remaining after one sphere.
    /// The vector goes from the receiver to the center of the blocker.
    #[must_use]
    pub fn visibility(&self, to_center: [Kernel; 3], radius: f32) -> Kernel {
        assert!(radius.is_finite() && radius > 0.);
        let v = to_center.map(|x| x.mul(&Kernel::constant(1. / radius)));
        sphere_visibility().at([dot(&v, &v), dot(&self.0, &v)])
    }
}

/// Nine real SH coefficients per channel, preconvolved with the Lambertian
/// cosine kernel and divided by pi. Evaluating a probe gives diffuse gain.
pub struct DiffuseSh([Sh2; 3]);

impl DiffuseSh {
    /// Uniform sky radiance; a white surface returns the same RGB in every direction.
    #[must_use]
    pub fn ambient(rgb: [f32; 3]) -> Self {
        Self(rgb.map(|v| {
            assert!(v.is_finite() && v >= 0.);
            let mut channel = Sh2::zero();
            channel.coeffs[0] = v / SH_NORM[0][0];
            channel
        }))
    }

    /// Add a directional source. RGB is the head-on diffuse response before
    /// projection. The cosine kernel attenuates bands 0, 1, 2 by 1, 2/3, 1/4.
    #[must_use]
    pub fn directional(mut self, direction: [f32; 3], rgb: [f32; 3]) -> Self {
        let norm = direction.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(norm.is_finite() && norm > 0.);
        let [x, y, z] = direction.map(|c| c / norm);
        let [a, b, c, ..] = SH_NORM[2];
        let l = SH_NORM[1][0] * (2. / 3.);
        let basis = [
            SH_NORM[0][0],
            l * y,
            l * z,
            l * x,
            b * x * y / 4.,
            b * y * z / 4.,
            a * (3. * z * z - 1.) / 4.,
            b * x * z / 4.,
            c * (x * x - y * y) / 4.,
        ];
        for (channel, intensity) in self.0.iter_mut().zip(rgb) {
            assert!(intensity.is_finite() && intensity >= 0.);
            for (coef, weight) in channel.coeffs.iter_mut().zip(basis) {
                *coef += PI * intensity * weight;
            }
        }
        self
    }

    /// Evaluate the fixed-size expansion independently of source count.
    #[must_use]
    pub fn evaluate(&self, normal: &Normal) -> [Kernel; 3] {
        let basis = ShFeatureMap::<9>::unit(normal.0.clone());
        self.0.each_ref().map(|ch| {
            ch.coeffs
                .iter()
                .zip(&basis)
                .fold(Kernel::constant(0.), |s, (&c, b)| {
                    s.add(&b.mul(&Kernel::constant(c)))
                })
                .max(&Kernel::constant(0.))
        })
    }
}

/// Light a display-space albedo by linear RGB gains using a gamma-two
/// approximation. Preserve the material's alpha and whole-color choices.
#[must_use]
pub fn diffuse(albedo: impl Into<Rgba>, gain: [Kernel; 3]) -> Rgba {
    let light = kernel!(|| (Y * X.max(0.0).sqrt()).min(1.0));
    albedo.into().map_channels(&|channels| {
        let [r, g, b] = core::array::from_fn(|i| light.at([&gain[i], &channels[i]]));
        [r, g, b, channels[3].clone()]
    })
}

kernel! {
    const FRAC_1_SQRT_2: f32 = 0.70710678;

    /// Display-space gamma-two irradiance gain `sqrt(1 + L) - 1`, exact `0` at `L = 0`.
    pub fn lift(light: impl Fn(f32, f32) -> f32) -> f32 {
        let l = light(X, Y).max(-1.0);
        l / (1.0 + (1.0 + l).sqrt())
    }

    /// Unit compact radial falloff `(1 - (X^2 + Y^2))^2` in `[0, 1]` at `(0, 0)`.
    /// Scale to radius `r` by contramap: `radial_falloff().at(X / r, Y / r)`.
    pub fn radial_falloff() -> f32 {
        let t = (1.0 - (X * X + Y * Y)).clamp(0.0, 1.0);
        t * t
    }

    /// Compact ground-plane falloff `(1 - (X^2 + Y^2 + h^2))^2` in `[0, 1]` at `(0, 0)`
    /// for normalized elevation `h = height / radius`. Scale by `.at(X / r, Y / r)`.
    pub fn floor_falloff(elevation: f32) -> f32 {
        let t = (1.0 - (X * X + Y * Y + elevation * elevation)).clamp(0.0, 1.0);
        t * t
    }

    /// Unit tapering ray in `[0, 1]` along `+X` on `[0, 1]`, half-width `1` at the root.
    /// Scale to length `len` and half-width `w` by contramap: `unit_ray().at(X / len, Y / w)`.
    pub fn unit_ray() -> f32 {
        let along = (1.0 - X).clamp(0.0, 1.0);
        let across = (1.0 - Y.abs() / along.max(1e-6)).clamp(0.0, 1.0);
        if X >= 0.0 {
            along * along * across * across
        } else {
            0.0
        }
    }

    /// Unit four-point cardinal cross built by mirroring and swapping [`unit_ray`].
    pub fn cross4(len: f32, width: f32) -> f32 {
        let il = 1.0 / len.max(1e-6);
        let iw = 1.0 / width.max(1e-6);
        unit_ray().at(X.abs() * il, Y * iw).max(unit_ray().at(Y.abs() * il, X * iw))
    }

    /// Eight-point glint star in `[0, 1]` centered at `(0, 0)`: a soft core of radius
    /// `size` combined with cardinal and 45-degree contramapped [`cross4`] spikes.
    pub fn star8(size: f32, spike_len: f32, spike_width: f32) -> f32 {
        let inv_size = 1.0 / size.max(1e-6);
        let core = radial_falloff().at(X * inv_size, Y * inv_size);
        let card = cross4(spike_len, spike_width);
        let diag = cross4(spike_len * 0.72, spike_width * 0.75)
            .at((X + Y) * FRAC_1_SQRT_2, (Y - X) * FRAC_1_SQRT_2);
        let rays = if (spike_len > 0.0) & (spike_width > 0.0) {
            card.max(diag * 0.8)
        } else {
            0.0
        };
        core.max(rays)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_core::Lattice;

    fn check(value: &Kernel, want: f32) {
        let got = Lattice::eval_at(value, 0., 0.);
        assert!((got - want).abs() < 0.001, "got {got}, want {want}");
    }

    #[test]
    fn cutout_traces_the_union_and_preserves_holes() {
        use crate::{scene3d::Ray, sdf::circle};
        let k = Kernel::constant;
        let ring = circle(3.).stroke(1.);
        let dot = circle(1.).at(8., 0.);
        let shape = ring.union(&dot);
        let sample = |dir| {
            let ray = Ray::towards(dir);
            CutoutLight {
                ray: &ray,
                spread: 0.,
                reach: 2.,
                footprint: 0.1,
            }
            .through(&shape, [Kernel::x(), k(0.), Kernel::y()])
        };
        let straight = sample([k(0.), k(0.), k(-1.)]);
        for (x, z, want) in [(0., 1., 1.), (3., 1., 0.), (8., 1., 0.), (8., -1., 1.)] {
            assert!((Lattice::eval_at(&straight.direct, x, z) - want).abs() < 0.001);
        }
        let parallel = sample([k(1.), k(0.), k(0.)]);
        assert_eq!(Lattice::eval_at(&parallel.direct, 8., 1.), 1.);
        let angled = sample([k(1.), k(0.), k(-1.)]);
        assert_eq!(Lattice::eval_at(&angled.direct, 6., 2.), 0.);
        assert_eq!(Lattice::eval_at(&angled.ambient, 6., 2.), 1.);
        assert_eq!(Lattice::eval_at(&straight.ambient, 3., 0.), 0.);
    }

    #[test]
    fn ambient_is_direction_independent() {
        let sky = DiffuseSh::ambient([0.3, 0.4, 0.7]);
        for axis in [[0., 0., 1.], [-1., 0., 0.], [1., -2., 3.]] {
            let n = Normal::from_direction(axis.map(Kernel::constant));
            for (v, want) in sky.evaluate(&n).iter().zip([0.3, 0.4, 0.7]) {
                check(v, want);
            }
        }
    }

    #[test]
    fn diagonal_light_matches_the_zonal_polynomial() {
        // The addition theorem makes the answer independent of orientation.
        // On the diagonal the xy term is nonzero, unlike a pole-only test.
        let sky = DiffuseSh::ambient([0.; 3]).directional([1., 1., 0.], [1.; 3]);
        for (axis, cosine) in [
            ([1., 1., 0.], 1.),
            ([1., -1., 0.], 0.),
            ([-1., -1., 0.], -1.),
        ] {
            let n = Normal::from_direction(axis.map(Kernel::constant));
            let expected = 0.25 + 0.5 * cosine + 5. / 32. * (3. * cosine * cosine - 1.);
            check(&sky.evaluate(&n)[0], expected);
        }
    }

    #[test]
    fn visibility_has_contact_distance_and_backface_limits() {
        let n = Normal::dome(&Kernel::constant(0.), &Kernel::constant(0.));
        for (z, want) in [(1., 0.), (2., 0.75), (-1., 1.)] {
            check(&n.visibility([0., 0., z].map(Kernel::constant), 1.), want);
        }
    }

    #[test]
    fn lift_matches_gamma_two_irradiance_oracle() {
        for l in [-2.0_f32, -1.0, -0.5, 0.0, 0.25, 1.0, 3.0, 8.0] {
            let f = lift(Kernel::constant(l));
            let got = Lattice::eval_at(&f, 0.0, 0.0);
            let clamped = l.max(-1.0);
            let want = (1.0 + clamped).sqrt() - 1.0;
            if l == 0.0 {
                assert_eq!(got, 0.0, "lift(0) must be exact zero");
            } else {
                assert!((got - want).abs() < 1e-4, "lift({l}) = {got}, want {want}");
            }
        }
    }

    #[test]
    fn radial_and_floor_falloffs_have_compact_support_and_exact_values() {
        let rf = radial_falloff().at([
            Kernel::x().mul(&Kernel::constant(0.1)),
            Kernel::y().mul(&Kernel::constant(0.1)),
        ]);
        for (x, y, want) in [
            (0.0, 0.0, 1.0),
            (6.0, 0.0, (1.0 - 0.36_f32).powi(2)),
            (6.0, 8.0, 0.0),
            (12.0, 5.0, 0.0),
        ] {
            let got = Lattice::eval_at(&rf, x, y);
            assert!(
                (got - want).abs() < 1e-4,
                "radial_falloff({x}, {y}) = {got}, want {want}"
            );
        }

        let ff = floor_falloff(0.6).at([
            Kernel::x().mul(&Kernel::constant(0.1)),
            Kernel::y().mul(&Kernel::constant(0.1)),
        ]);
        for (x, y, want) in [
            (0.0, 0.0, (1.0 - 0.36_f32).powi(2)),
            (8.0, 0.0, 0.0),
            (0.0, 8.0, 0.0),
            (4.0, 4.0, (1.0 - (16.0 + 16.0 + 36.0) / 100.0_f32).powi(2)),
        ] {
            let got = Lattice::eval_at(&ff, x, y);
            assert!(
                (got - want).abs() < 1e-4,
                "floor_falloff({x}, {y}) = {got}, want {want}"
            );
        }

        // Zero elevation matches radial_falloff identically.
        let ff0 = floor_falloff(0.0);
        let rf0 = radial_falloff();
        for (x, y) in [(0.0, 0.0), (0.3, 0.4), (0.9, 0.2), (1.5, 0.0)] {
            assert!((Lattice::eval_at(&ff0, x, y) - Lattice::eval_at(&rf0, x, y)).abs() < 1e-6);
        }
    }

    #[test]
    fn unit_ray_and_star8_preserve_symmetry_and_unit_range() {
        let ray = unit_ray();
        assert_eq!(Lattice::eval_at(&ray, 0.0, 0.0), 1.0);
        assert_eq!(Lattice::eval_at(&ray, -0.1, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(&ray, 1.0, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(&ray, 0.0, 1.0), 0.0);
        assert!((Lattice::eval_at(&ray, 0.5, 0.0) - 0.25).abs() < 1e-4);

        let star = star8(4.0, 12.0, 2.0);
        assert_eq!(Lattice::eval_at(&star, 0.0, 0.0), 1.0);
        assert!(Lattice::eval_at(&star, 6.0, 0.0) > 0.2);
        assert!(Lattice::eval_at(&star, 4.0, 4.0) > 0.05);
        assert_eq!(Lattice::eval_at(&star, 13.0, 0.0), 0.0);

        // Full D4 dihedral symmetry: reflections across X, Y, and the diagonal X = Y.
        for (x, y) in [(2.5, 1.0), (5.0, 0.5), (3.5, 3.5), (7.0, 2.0), (1.0, 9.0)] {
            let v0 = Lattice::eval_at(&star, x, y);
            for (sx, sy) in [(-x, y), (x, -y), (-x, -y), (y, x), (-y, x), (y, -x)] {
                let v = Lattice::eval_at(&star, sx, sy);
                assert!(
                    (v - v0).abs() < 1e-4,
                    "star8 symmetry mismatch at ({sx}, {sy})={v} vs ({x}, {y})={v0}"
                );
            }
        }

        // Range and finiteness over a non-power-of-two extent.
        let shifted = star.at([
            Kernel::x().sub(&Kernel::constant(9.0)),
            Kernel::y().sub(&Kernel::constant(6.0)),
        ]);
        let table = Lattice::frame(19, 13).bake(&shifted);
        for &v in table.buffer() {
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "star8 out of [0, 1]: {v}"
            );
        }
    }
}
