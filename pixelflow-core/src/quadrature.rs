//! Explicit finite measures on intervals. The chosen rule is part of the
//! program. This module does not introduce a continuous binder or a fallback.
//! A feature narrower than the spacing can be missed entirely.
//!
//! ```
//! use pixelflow_core::{Kernel, Lattice, quadrature::Midpoint};
//! let rule = Midpoint::new(8);
//! let edge = Kernel::x().lt(&Kernel::constant(0.25));
//! let ink = edge.select(&Kernel::constant(1.), &Kernel::constant(0.));
//! let coverage = rule.pixel_average(&ink);
//! assert_eq!(Lattice::eval_at(&coverage, 0., 0.), 0.75);
//! ```
use crate::Kernel;
use core::ops::Range;

/// Equal-width midpoint quadrature. The body is constructed once, with a
/// bound coordinate, and lowered through the ordinary finite sum.
#[derive(Clone, Copy, Debug)]
pub struct Midpoint(u32);

impl Midpoint {
    /// Require a nonempty rule whose half-integer sample indices fit in f32.
    #[must_use]
    pub const fn new(samples: u32) -> Self {
        assert!(
            samples > 0 && samples <= 1 << (f32::MANTISSA_DIGITS - 1),
            "midpoint count must be in 1..=8388608"
        );
        Self(samples)
    }

    /// Average a field over the unit square centered on the pixel. Apply to
    /// an indicator for coverage. Compose the indicator before integrating:
    /// averaging two overlapping shapes independently loses their correlation.
    /// A surrounding select can guard the entire nested reduction.
    #[must_use]
    pub fn pixel_average(self, field: &Kernel) -> Kernel {
        self.integrate(-0.5..0.5, |u| {
            self.integrate(-0.5..0.5, |v| {
                field.at(&Kernel::x().add(u), &Kernel::y().add(v))
            })
        })
    }

    /// Approximate a definite integral. Endpoints are chosen before rendering.
    /// Reversing the endpoints reverses the sign. An empty interval has zero mass.
    #[must_use]
    pub fn integrate(self, interval: Range<f32>, f: impl FnOnce(&Kernel) -> Kernel) -> Kernel {
        let k = Kernel::constant;
        let Range { start, end } = interval;
        assert!(
            start.is_finite() && end.is_finite(),
            "nonfinite quadrature interval"
        );
        if start == end {
            return k(0.);
        }
        let width = (end - start) / self.0 as f32;
        assert!(
            width.is_finite() && width != 0.,
            "quadrature step outside f32 range"
        );
        Kernel::sum_over(self.0, |i| {
            let u = k(start).add(&i.add(&k(0.5)).mul(&k(width)));
            f(&u)
        })
        .mul(&k(width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lattice;

    #[test]
    fn signed_mass_and_an_affine_integrand() {
        let rule = Midpoint::new(8);
        let f = |t: &Kernel| t.add(&Kernel::x());
        for (a, b, want) in [(1., 3., 10.), (3., 1., -10.), (3., 3., 0.)] {
            assert_eq!(Lattice::eval_at(&rule.integrate(a..b, f), 3., 0.), want);
        }
    }

    #[test]
    fn degree_two_keeps_the_requested_approximation() {
        for n in [1, 2, 4, 8, 16] {
            let q = Midpoint::new(n).integrate(0.0..1.0, |x| x.mul(x));
            let want = 1. / 3. - 1. / (12. * (n * n) as f32);
            assert!((Lattice::eval_at(&q, 0., 0.) - want).abs() < 1e-6);
        }
    }

    #[test]
    #[should_panic(expected = "midpoint count")]
    fn empty_rule_is_an_error() {
        let _rule = Midpoint::new(0);
    }
}
