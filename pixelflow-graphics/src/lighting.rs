//! Diffuse environment light and local visibility for procedural surfaces.
//! Directions use one shared frame. RGB light intensities are linear.
use crate::scene3d::{Rgba, dot};
use pixelflow_compiler::kernel;
use pixelflow_core::{
    Kernel,
    harmonics::{SH_NORM, Sh2, ShFeatureMap},
};
use std::f32::consts::PI;

mod fields {
    use super::kernel;
    kernel! {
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
            normal_x().at(x, y),
            normal_x().at(y, x),
            normal_z().at(x, y),
        ])
    }

    /// Normalize a nonzero direction, for example a surface gradient.
    #[must_use]
    pub fn from_direction(v: [Kernel; 3]) -> Self {
        let inv = dot(&v, &v).rsqrt();
        Self(v.map(|x| x.mul(&inv)))
    }

    /// Fraction of diffuse ambient light remaining after one sphere.
    /// The vector goes from the receiver to the center of the blocker.
    #[must_use]
    pub fn visibility(&self, to_center: [Kernel; 3], radius: f32) -> Kernel {
        assert!(radius.is_finite() && radius > 0.);
        let v = to_center.map(|x| x.mul(&Kernel::constant(1. / radius)));
        sphere_visibility().at(&dot(&v, &v), &dot(&self.0, &v))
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
        let [r, g, b] = core::array::from_fn(|i| light.at(&gain[i], &channels[i]));
        [r, g, b, channels[3].clone()]
    })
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
}
