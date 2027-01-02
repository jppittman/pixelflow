//! Closed unit scalar fields (`ℝ² → [0, 1]`) and `Real → Unit` transfers.
//!
//! [`Unit`] denotes a coverage, opacity, mask, or reflectance field whose value
//! is guaranteed to lie in `[0, 1]` everywhere. Clamping or smooth saturation
//! happens **once** at an explicit `Real → Unit` constructor ([`Unit::clamp`],
//! [`Unit::ramp`], [`Unit::smooth`], [`Unit::optical`], [`Unit::from_signed`]).
//! Every operation inside `Unit` ([`Unit::mul`], [`Unit::invert`],
//! [`Unit::screen`], [`Unit::mix`], [`Unit::min`], [`Unit::max`],
//! [`Unit::sqrt`], [`Unit::pow`], [`Unit::select`], [`Unit::at`]) is
//! algebraically closed on `[0, 1]` and performs zero clamps.
//!
//! **Calculus discipline:** differentiate smooth, unclamped `Real` fields
//! (`Kernel::dx` / `Kernel::dy`) *before* crossing into `Unit` — clamping
//! first kills derivatives on saturated plateaus.

use core::ops::Mul;
use pixelflow_core::Kernel;

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

mod fields {
    use pixelflow_compiler::kernel;

    kernel! {
        /// Linear ramp on `(X = x - lo, Y = hi - lo)`, clamped to `[0, 1]`.
        /// Handles `lo < hi`, `lo > hi`, and degenerate `lo == hi` (step at `x >= lo`).
        pub fn ramp_unit() -> f32 {
            let safe_span = if Y == 0.0 { 1.0 } else { Y };
            if Y == 0.0 {
                if X >= 0.0 { 1.0 } else { 0.0 }
            } else {
                (X / safe_span).clamp(0.0, 1.0)
            }
        }

        /// Cubic smoothstep `t²(3 - 2t)` on `X ∈ [0, 1]`, algebraically closed in `[0, 1]`.
        pub fn smoothstep_unit() -> f32 {
            X * X * (3.0 - 2.0 * X)
        }

        /// Smoothstep for an eight-bit coverage consumer.
        pub fn smooth_coverage() -> Real where abs_error <= 1 / 510 {
            let t = X.clamp(0, 1);
            t * t * (3 - 2 * t)
        }

        /// Beer–Lambert optical transfer `1 - exp(-max(tau, 0))` mapping `[0, ∞) → [0, 1)`.
        pub fn beer_lambert() -> f32 {
            1.0 - (-X.max(0.0)).exp()
        }

        /// Affine transfer from signed `[-1, 1]` to `[0, 1]`, clamped to `[0, 1]`.
        pub fn from_signed_unit() -> f32 {
            (0.5 + 0.5 * X).clamp(0.0, 1.0)
        }

        /// Probabilistic union `a + b - a·b` on `(X, Y) ∈ [0, 1]²`, closed in `[0, 1]`.
        pub fn screen_unit() -> f32 {
            X + Y - X * Y
        }
    }
}

/// A scalar field valued in `[0, 1]` (coverage, opacity, mask, reflectance).
#[derive(Clone)]
pub struct Unit(Kernel);

impl Unit {
    /// A constant value in `[0, 1]`.
    ///
    /// # Panics
    /// Panics if `v` is not finite or outside `[0, 1]`.
    #[must_use]
    pub fn constant(v: f32) -> Self {
        assert!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "Unit::constant expects a finite value in [0, 1], got {v}"
        );
        Self(k(v))
    }

    /// Constant `0.0`.
    #[must_use]
    pub fn zero() -> Self {
        Self(k(0.0))
    }

    /// Constant `1.0`.
    #[must_use]
    pub fn one() -> Self {
        Self(k(1.0))
    }

    /// Clamp an arbitrary real field into `[0, 1]`.
    #[must_use]
    pub fn clamp(x: impl Into<Kernel>) -> Self {
        Self(x.into().clamp(&k(0.0), &k(1.0)))
    }

    /// Linear ramp `((x - lo) / (hi - lo)).clamp(0, 1)`.
    ///
    /// Works for both ascending (`lo < hi`) and descending (`lo > hi`) bounds.
    /// When `hi == lo`, falls back cleanly to a unit step (`1` for `x >= lo`,
    /// `0` otherwise) without dividing by zero.
    #[must_use]
    pub fn ramp(lo: impl Into<Kernel>, hi: impl Into<Kernel>, x: impl Into<Kernel>) -> Self {
        let lo = lo.into();
        let hi = hi.into();
        let x = x.into();
        Self(fields::ramp_unit().at([x.sub(&lo), hi.sub(&lo)]))
    }

    /// $C^1$ cubic smoothstep `t²(3 - 2t)` over `ramp(lo, hi, x)`.
    ///
    /// Works for both ascending (`lo < hi`) and descending (`lo > hi`) bounds.
    #[must_use]
    pub fn smooth(lo: impl Into<Kernel>, hi: impl Into<Kernel>, x: impl Into<Kernel>) -> Self {
        let t = Self::ramp(lo, hi, x);
        Self(fields::smoothstep_unit().at([Kernel::from(&t.0), Kernel::from(0.0)]))
    }

    /// Smooth a normalized coverage field for an eight-bit display.
    ///
    /// Clamps the input to [0, 1] and approximates the cubic smoothstep
    /// within half a channel step before packing. Use after differentiation.
    /// A later operation may amplify the error.
    #[must_use]
    pub fn smooth_coverage(t: impl Into<Kernel>) -> Self {
        Self(fields::smooth_coverage().at([t.into(), Kernel::from(0.0)]))
    }

    /// Beer–Lambert optical transfer `1 - exp(-max(tau, 0))`, mapping unbounded
    /// optical depth `tau >= 0` smoothly into `[0, 1)`.
    #[must_use]
    pub fn optical(tau: impl Into<Kernel>) -> Self {
        Self(fields::beer_lambert().at([tau.into(), Kernel::from(0.0)]))
    }

    /// Map a signed field in `[-1, 1]` into `[0, 1]` via `(0.5 + 0.5 * s).clamp(0, 1)`.
    #[must_use]
    pub fn from_signed(s: impl Into<Kernel>) -> Self {
        Self(fields::from_signed_unit().at([s.into(), Kernel::from(0.0)]))
    }

    // ─────────────────── closed Unit algebra (zero clamps) ───────────────────

    /// Modulate / attenuate: `self * other`.
    #[must_use]
    pub fn mul(&self, other: &Unit) -> Unit {
        Self(self.0.mul(&other.0))
    }

    /// Complement: `1 - self`.
    #[must_use]
    pub fn invert(&self) -> Unit {
        Self(k(1.0).sub(&self.0))
    }

    /// Probabilistic union (screen blend): `self + other - self * other`.
    #[must_use]
    pub fn screen(&self, other: &Unit) -> Unit {
        Self(fields::screen_unit().at([&self.0, &other.0]))
    }

    /// Linearly interpolate between arbitrary real endpoints: `lo + (hi - lo) * self`.
    #[must_use]
    pub fn lerp(&self, lo: impl Into<Kernel>, hi: impl Into<Kernel>) -> Kernel {
        let lo = lo.into();
        let hi = hi.into();
        lo.add(&hi.sub(&lo).mul(&self.0))
    }

    /// Convex blend between two `Unit` fields: `other + (self - other) * t`.
    ///
    /// Matches [`crate::colors::Rgba::mix`]: `t = 1` selects `self`, `t = 0` selects `other`.
    #[must_use]
    pub fn mix(&self, t: &Unit, other: &Unit) -> Unit {
        Self(other.0.add(&self.0.sub(&other.0).mul(&t.0)))
    }

    /// Lattice meet: `min(self, other)`.
    #[must_use]
    pub fn min(&self, other: &Unit) -> Unit {
        Self(self.0.min(&other.0))
    }

    /// Lattice join: `max(self, other)`.
    #[must_use]
    pub fn max(&self, other: &Unit) -> Unit {
        Self(self.0.max(&other.0))
    }

    /// Square root `√self`, closed on `[0, 1]`.
    #[must_use]
    pub fn sqrt(&self) -> Unit {
        Self(self.0.sqrt())
    }

    /// Power curve `self^exp` for finite `exp >= 0`, closed on `[0, 1]`.
    ///
    /// Handles `exp == 0` (`1`), `exp == 1` (`self`), `exp == 2` (`self * self`),
    /// `exp == 0.5` (`sqrt`), and guards `self == 0` so `0^exp = 0` for all `exp > 0`.
    ///
    /// # Panics
    /// Panics if `exp` is not finite or negative.
    #[must_use]
    pub fn pow(&self, exp: f32) -> Unit {
        assert!(
            exp.is_finite() && exp >= 0.0,
            "Unit::pow expects a finite non-negative exponent, got {exp}"
        );
        if exp == 0.0 {
            return Self::one();
        }
        if exp == 1.0 {
            return self.clone();
        }
        if exp == 2.0 {
            return self.mul(self);
        }
        if exp == 0.5 {
            return self.sqrt();
        }
        // `Kernel::pow` lowers via `exp2(exp * log2(x))` whose domain is `x > 0`;
        // guard `x == 0` so `0^exp = 0` holds exactly for all `exp > 0`.
        Self(self.0.gt(&k(0.0)).select(self.0.pow(&k(exp)), k(0.0)))
    }

    /// Choose between two `Unit` fields by a boolean mask: `mask ? self : other`.
    #[must_use]
    pub fn select(&self, mask: &Kernel, other: &Unit) -> Unit {
        Self(mask.select(&self.0, &other.0))
    }

    /// Pull this unit field back through a coordinate [`crate::coord::Map`].
    #[must_use]
    pub fn at(&self, map: &crate::coord::Map) -> Unit {
        Self(map.apply(&self.0))
    }

    /// Pull this unit field back through explicit coordinates `(u, v)`.
    #[must_use]
    pub fn at_xy(&self, u: impl Into<Kernel>, v: impl Into<Kernel>) -> Unit {
        Self(self.0.at([u.into(), v.into()]))
    }

    /// Borrow the underlying [`Kernel`].
    #[must_use]
    pub fn kernel(&self) -> &Kernel {
        &self.0
    }

    /// Consume this `Unit` and return the underlying [`Kernel`].
    #[must_use]
    pub fn into_kernel(self) -> Kernel {
        self.0
    }

    /// Construct a `Unit` from a kernel already proven to lie in `[0, 1]`
    /// (e.g. Stokes vector coverage after `FillRule::coverage`).
    #[must_use]
    pub(crate) fn from_unit_kernel(k: Kernel) -> Self {
        Self(k)
    }
}

impl Mul<Unit> for Unit {
    type Output = Unit;

    fn mul(self, rhs: Unit) -> Unit {
        Unit::mul(&self, &rhs)
    }
}

impl Mul<&Unit> for &Unit {
    type Output = Unit;

    fn mul(self, rhs: &Unit) -> Unit {
        Unit::mul(self, rhs)
    }
}

impl Mul<&Unit> for Unit {
    type Output = Unit;

    fn mul(self, rhs: &Unit) -> Unit {
        Unit::mul(&self, rhs)
    }
}

impl Mul<Unit> for &Unit {
    type Output = Unit;

    fn mul(self, rhs: Unit) -> Unit {
        Unit::mul(self, &rhs)
    }
}

impl Mul<f32> for Unit {
    type Output = Unit;

    fn mul(self, rhs: f32) -> Unit {
        Unit::mul(&self, &Unit::constant(rhs))
    }
}

impl Mul<f32> for &Unit {
    type Output = Unit;

    fn mul(self, rhs: f32) -> Unit {
        Unit::mul(self, &Unit::constant(rhs))
    }
}

impl From<Unit> for Kernel {
    fn from(u: Unit) -> Kernel {
        u.0
    }
}

impl From<&Unit> for Kernel {
    fn from(u: &Unit) -> Kernel {
        u.0.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colors::{Rgba, tint};
    use crate::coord::Map;
    use pixelflow_core::Lattice;

    fn bake(u: &Unit, w: usize, h: usize) -> Vec<f32> {
        Lattice::frame(w, h).bake(u.kernel()).buffer().to_vec()
    }

    #[test]
    fn unit_closure_laws_over_non_power_of_two_extent() {
        let (w, h) = (19, 11);
        let a = Unit::ramp(0.0, (w - 1) as f32, Kernel::x());
        let b = Unit::ramp(0.0, (h - 1) as f32, Kernel::y());
        let t = Unit::from_signed(Kernel::x().mul(&k(0.3)).sin());

        let prod = &a * &b;
        let scaled = a.clone() * 0.75;
        let inv = a.invert();
        let scr = a.screen(&b);
        let mixed = a.mix(&t, &b);
        let sq = a.sqrt();
        let p0 = a.pow(0.0);
        let p1 = a.pow(1.0);
        let p2 = a.pow(2.0);
        let p3 = a.pow(2.5);
        let lo = a.min(&b);
        let hi = a.max(&b);

        let va = bake(&a, w, h);
        let vb = bake(&b, w, h);
        let vt = bake(&t, w, h);

        let check_range = |name: &str, vals: &[f32]| {
            for (i, &v) in vals.iter().enumerate() {
                assert!(
                    v.is_finite() && (0.0..=1.0).contains(&v),
                    "{name}[{i}] = {v} outside [0, 1]"
                );
            }
        };

        let v_prod = bake(&prod, w, h);
        let v_scaled = bake(&scaled, w, h);
        let v_inv = bake(&inv, w, h);
        let v_scr = bake(&scr, w, h);
        let v_mix = bake(&mixed, w, h);
        let v_sq = bake(&sq, w, h);
        let v_p0 = bake(&p0, w, h);
        let v_p1 = bake(&p1, w, h);
        let v_p2 = bake(&p2, w, h);
        let v_p3 = bake(&p3, w, h);
        let v_lo = bake(&lo, w, h);
        let v_hi = bake(&hi, w, h);

        for (name, vals) in [
            ("a", &va),
            ("b", &vb),
            ("t", &vt),
            ("prod", &v_prod),
            ("scaled", &v_scaled),
            ("inv", &v_inv),
            ("screen", &v_scr),
            ("mix", &v_mix),
            ("sqrt", &v_sq),
            ("pow0", &v_p0),
            ("pow1", &v_p1),
            ("pow2", &v_p2),
            ("pow2.5", &v_p3),
            ("min", &v_lo),
            ("max", &v_hi),
        ] {
            check_range(name, vals);
        }

        for i in 0..va.len() {
            let (ai, bi, ti) = (va[i], vb[i], vt[i]);
            assert!((v_prod[i] - ai * bi).abs() < 1e-5);
            assert!((v_scaled[i] - ai * 0.75).abs() < 1e-5);
            assert!((v_inv[i] - (1.0 - ai)).abs() < 1e-5);
            assert!((v_scr[i] - (ai + bi - ai * bi)).abs() < 1e-5);
            assert!((v_mix[i] - (bi + (ai - bi) * ti)).abs() < 1e-5);
            assert!((v_sq[i] - ai.sqrt()).abs() < 1e-3);
            assert_eq!(v_p0[i], 1.0);
            assert!((v_p1[i] - ai).abs() < 1e-6);
            assert!((v_p2[i] - ai * ai).abs() < 1e-5);
            assert!((v_p3[i] - ai.powf(2.5)).abs() < 1e-3);
            assert!((v_lo[i] - ai.min(bi)).abs() < 1e-6);
            assert!(
                (v_hi[i] - ai.max(bi)).abs() < 1e-6,
                "max({ai},{bi}) at {i} was {}",
                v_hi[i]
            );
        }

        // Exact zero base under small fractional exponent stays 0.0.
        assert_eq!(
            Lattice::eval_at(Unit::zero().pow(0.01).kernel(), 0.0, 0.0),
            0.0
        );
    }

    #[test]
    fn ramp_handles_ascending_descending_and_degenerate_bounds() {
        let asc = Unit::ramp(2.0, 6.0, Kernel::x());
        for (x, want) in [
            (0.0, 0.0),
            (2.0, 0.0),
            (3.0, 0.25),
            (4.0, 0.5),
            (6.0, 1.0),
            (9.0, 1.0),
        ] {
            let got = Lattice::eval_at(asc.kernel(), x, 0.0);
            assert!((got - want).abs() < 1e-5, "asc({x}) = {got}, want {want}");
        }

        let desc = Unit::ramp(6.0, 2.0, Kernel::x());
        for (x, want) in [
            (0.0, 1.0),
            (2.0, 1.0),
            (3.0, 0.75),
            (4.0, 0.5),
            (6.0, 0.0),
            (9.0, 0.0),
        ] {
            let got = Lattice::eval_at(desc.kernel(), x, 0.0);
            assert!((got - want).abs() < 1e-5, "desc({x}) = {got}, want {want}");
        }

        // Degenerate lo == hi must stay finite and in [0, 1].
        let step = Unit::ramp(4.0, 4.0, Kernel::x());
        assert_eq!(Lattice::eval_at(step.kernel(), 3.0, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(step.kernel(), 4.0, 0.0), 1.0);
        assert_eq!(Lattice::eval_at(step.kernel(), 5.0, 0.0), 1.0);
    }

    #[test]
    fn smooth_optical_and_from_signed_match_oracles() {
        let s = Unit::smooth(2.0, 6.0, Kernel::x());
        for (x, want) in [
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, 0.15625), // t=0.25 -> 0.0625 * 2.5 = 0.15625
            (4.0, 0.5),
            (5.0, 0.84375),
            (6.0, 1.0),
            (8.0, 1.0),
        ] {
            let got = Lattice::eval_at(s.kernel(), x, 0.0);
            assert!(
                (got - want).abs() < 1e-5,
                "smooth({x}) = {got}, want {want}"
            );
        }

        // Beer-Lambert oracle: 1 - exp(-max(tau, 0)).
        let opt = Unit::optical(Kernel::x().sub(&k(2.0)));
        for tau in [-5.0_f64, 0.0, 0.25, 1.0, 3.0, 10.0, 200.0] {
            let x = (tau + 2.0) as f32;
            let got = Lattice::eval_at(opt.kernel(), x, 0.0);
            let want = (1.0 - (-tau.max(0.0)).exp()) as f32;
            assert!(
                got.is_finite() && (0.0..=1.0).contains(&got),
                "optical({tau}) = {got} out of [0, 1]"
            );
            assert!(
                (got - want).abs() < 1e-4,
                "optical({tau}) = {got}, want {want}"
            );
        }

        // from_signed oracle: (0.5 + 0.5 * s).clamp(0, 1).
        let signed = Unit::from_signed(Kernel::x().sub(&k(2.0)));
        for (s_val, want) in [
            (-2.0, 0.0),
            (-1.0, 0.0),
            (-0.5, 0.25),
            (0.0, 0.5),
            (0.5, 0.75),
            (1.0, 1.0),
            (3.0, 1.0),
        ] {
            let got = Lattice::eval_at(signed.kernel(), s_val + 2.0, 0.0);
            assert!((got - want).abs() < 1e-5);
        }
    }

    #[test]
    fn unit_integrates_with_lerp_select_map_and_colors_tint() {
        let u = Unit::ramp(0.0, 10.0, Kernel::x());
        let lerped = u.lerp(-5.0, 15.0);
        assert!((Lattice::eval_at(&lerped, 5.0, 0.0) - 5.0).abs() < 1e-5);

        let shifted = u.at(&Map::translate(3.0, 0.0));
        assert!((Lattice::eval_at(shifted.kernel(), 8.0, 0.0) - 0.5).abs() < 1e-5);

        let masked = Unit::one().select(&Kernel::x().ge(&k(5.0)), &Unit::zero());
        assert_eq!(Lattice::eval_at(masked.kernel(), 4.0, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(masked.kernel(), 5.0, 0.0), 1.0);

        // Seamless Into<Kernel> for colors::tint (both owned and borrowed Unit).
        let back = Rgba::rgb(0x000000);
        let _owned = tint(0xffffff, u.clone(), &back);
        let _borrowed = tint(0xffffff, &u, &back);
    }

    #[test]
    #[should_panic(expected = "Unit::constant")]
    fn constant_rejects_out_of_range() {
        drop(Unit::constant(1.5));
    }

    #[test]
    #[should_panic(expected = "Unit::pow")]
    fn pow_rejects_negative_exponent() {
        drop(Unit::one().pow(-1.0));
    }
}
