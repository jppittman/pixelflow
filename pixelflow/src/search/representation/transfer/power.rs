//! A guarded, fractional power admits a family of coordinate changes.
//! Keep the guard and low segment exact. Only resample the upper segment.
mod change;
use super::{Bounds, ExprArena, ExprData, ExprId, Lit, O, Term, derivative, unit_clamp};
use crate::ir::{dyadic::Dyadic, requirement::Requirement};
use crate::search::representation::{Encoding, Selection, bounded_axis};
use change::Change;

// A power exponent has at most 26 fractional bits on [1/8,1).
// Its quadratic derivative coefficient is therefore exact at this scale.
const S: i128 = 1 << 52;
fn fixed(v: f32) -> Option<i128> {
    let (m, f) = Dyadic::from_f32(v)?.to_fixed_i32()?;
    (f <= 52).then(|| i128::from(m) * (S >> f))
}
fn literal(n: Term<'_>) -> Option<i128> {
    match *n {
        ExprData::Const(Lit::Real(x)) => fixed(x),
        _ => None,
    }
}
// A quotient of two literals can spell the exponent as a ratio. Prove
// rounding to our dyadic exponent costs at most 2^-24. On the upper
// segment |d x^p / dp| <= |ln x| < 9, so after gain <= 2 reserve three
// units of 2^-21. The same allowance covers a literal with no division.
fn power_exponent(n: Term<'_>) -> Option<i128> {
    if n.op() != Some(O::Div) {
        return literal(n);
    }
    let x = literal(n.kids()[0])?;
    let y = literal(n.kids()[1])?;
    if !(1..=65536 * S).contains(&y) || x < up(y, 8) || x >= y {
        return None;
    }
    // Q24 is exactly representable by the derivative IR on [0,1].
    Some((((x << 24) + y / 2) / y) * (S >> 24))
}
fn scaled<'a>(l: Term<'a>, r: Term<'a>) -> Option<(i128, Term<'a>)> {
    if let Some(v) = literal(l) {
        Some((v, r))
    } else {
        Some((literal(r)?, l))
    }
}
fn product(n: Term<'_>) -> Option<(i128, Term<'_>)> {
    if n.op() == Some(O::Mul) {
        scaled(n.kids()[0], n.kids()[1])
    } else {
        Some((S, n))
    }
}
fn affine(n: Term<'_>) -> Option<(i128, Term<'_>, i128)> {
    let k = n.kids();
    let (body, bias) = match n.op()? {
        O::MulAdd => {
            let (gain, t) = scaled(k[0], k[1])?;
            return Some((gain, t, literal(k[2])?));
        }
        O::NegMulAdd => {
            let (gain, t) = scaled(k[0], k[1])?;
            return Some((-gain, t, literal(k[2])?));
        }
        O::Sub => (k[0], -literal(k[1])?),
        O::Add => {
            let (v, t) = scaled(k[0], k[1])?;
            (t, v)
        }
        _ => (n, 0),
    };
    let (gain, t) = product(body)?;
    Some((gain, t, bias))
}
pub(super) struct Segment {
    arg: ExprId,
    power: ExprId,
    mask: ExprId,
    low: ExprId,
    low_first: bool,
    cutoff: i128,
    exponent: i128,
    gain: i128,
    bias: i128,
}
impl Segment {
    pub(super) fn parse(a: &ExprArena, root: ExprId) -> Option<Self> {
        let n = a.at(root);
        if n.op() != Some(O::If) {
            return None;
        }
        let [mask, yes, no] = *n.kids() else {
            unreachable!("if arity")
        };
        let less = match mask.op()? {
            O::Lt | O::Le => true,
            O::Gt | O::Ge => false,
            _ => return None,
        };
        let (left, right) = (mask.kids()[0], mask.kids()[1]);
        let (t, cutoff, low_first) = if let Some(c) = literal(right) {
            (left, c, less)
        } else {
            (right, literal(left)?, !less)
        };
        if !unit_clamp(t) || !(S / 4096..=S / 4).contains(&cutoff) {
            return None;
        }
        let (low, high) = if low_first { (yes, no) } else { (no, yes) };
        let (slope, input) = product(low)?;
        let (gain, pow, bias) = affine(high)?;
        if pow.op() != Some(O::Pow)
            || a.id_of(input) != a.id_of(t)
            || a.id_of(pow.kids()[0]) != a.id_of(t)
        {
            return None;
        }
        let exponent = power_exponent(pow.kids()[1])?;
        if !(S / 8..S).contains(&exponent)
            || !(1..=2 * S).contains(&gain)
            || bias.abs() > S
            || slope.abs() > 64 * S
        {
            return None;
        }
        Some(Self {
            arg: a.id_of(t),
            power: a.id_of(pow),
            mask: a.id_of(mask),
            low: a.id_of(low),
            low_first,
            cutoff,
            exponent,
            gain,
            bias,
        })
    }

    // u=t^(1/2^k) converts t^p to u^(2^k p). Include the first
    // exponent >=2, where curvature moves to the right endpoint.
    pub(super) fn coordinates(&self) -> impl Iterator<Item = Curve> {
        let mut q = self.exponent;
        let mut start = self.cutoff;
        let mut roots = 0usize;
        std::iter::from_fn(move || {
            if q >= 4 * S {
                return None;
            }
            // Downward to an exactly representable float. Keep >=1/2
            // of the unit interval so normalization amplifies by <=2.
            let grid = S >> 24;
            let lo = (start / grid * grid).min(S / 2);
            let curve = Curve {
                change: Change::Identity,
                roots,
                q,
                gain: self.gain,
                bias: self.bias,
                lo,
            };
            q *= 2;
            start = floor_root(start);
            roots += 1;
            Some(curve)
        })
    }
}

// Ordinary Pow lowers to exp2(p*log2(t)). On [2^-12,1] the reduced
// log argument satisfies |m-1| < .42. See the coefficient regression
// below. Allow 2^-14 for the exponent including reduction and rounding,
// 2*.7^6/720 for exp2's Taylor remainder and 2^-15 for other rounding.
// Gain <=2 keeps the sum below 2^-10. The linear branch is at most 16.
pub(in crate::search::representation) fn direct(
    a: &ExprArena,
    root: ExprId,
    req: &Requirement,
) -> Option<Selection> {
    let segment = Segment::parse(a, root)?;
    bounded_axis(a.at(segment.arg))?;
    let (p, q) = req.abs_error;
    if !a.uniforms().is_empty() || u128::from(p) * 1024 < u128::from(q.get()) {
        return None;
    }
    Some(Selection {
        arena: a.clone(),
        root,
        encoding: Encoding::Binary32,
        error: (1, 1024),
        max_magnitude: u64::MAX,
        signedness: crate::ir::requirement::Signedness::Signed,
    })
}

enum Direction {
    Down,
    Up,
}

// Exact Q52 floor root on [0,1]. The input has at most 53 bits.
// A hardware square root gives a trial integer. Rounding up across
// an integer boundary is possible. Correct it using the exact square
// and verify both inequalities before admitting the result.
fn floor_root(x: i128) -> i128 {
    assert!((0..=S).contains(&x));
    let guess = ((x as u64 as f64).sqrt() * f64::from(1u32 << 26)) as u64;
    let guess = i128::from(guess);
    let n = x * S;
    let r = guess - i128::from(guess * guess > n);
    assert!(
        r * r <= n && (r + 1) * (r + 1) > n,
        "uncertified Q52 square root"
    );
    r
}

// Positive directed products and roots. Repeated square roots evaluate
// a dyadic power at compile time, without invoking the target's pow.
fn up(n: i128, d: i128) -> i128 {
    assert!(n >= 0 && d > 0);
    (n + d - 1) / d
}
fn power(mut x: i128, q: i128, direction: Direction) -> i128 {
    let upper = matches!(direction, Direction::Up);
    assert!((S / 4096..=S).contains(&x) && (S / 8..4 * S).contains(&q));
    let mul = |a, b| if upper { up(a * b, S) } else { a * b / S };
    let mut z = S;
    for _ in 0..q / S {
        z = mul(z, x)
    }
    let mut f = q % S;
    let mut bit = S / 2;
    while f != 0 {
        let r = floor_root(x);
        x = r + i128::from(upper && r * r < x * S);
        if f & bit != 0 {
            z = mul(z, x);
            f -= bit;
        }
        bit >>= 1;
    }
    z
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Curve {
    change: Change,
    pub(super) roots: usize,
    q: i128,
    gain: i128,
    bias: i128,
    lo: i128,
}

// Evaluate the compiler's derivative DAG at the unit endpoint. The
// degree-q homogeneous function has derivatives of degree q-j.
// Only their unit coefficients and the interval endpoints are needed.
fn coefficient(a: &ExprArena, id: ExprId) -> i128 {
    let n = a.at(id);
    let child = |i: usize| coefficient(a, a.id_of(n.kids()[i]));
    match *n {
        ExprData::Var(0) => S,
        ExprData::Const(Lit::Real(x)) => fixed(x).expect("non-dyadic derivative"),
        ExprData::Op(O::Neg) => -child(0),
        ExprData::Op(O::Pow) => {
            assert_eq!(child(0), S);
            S
        }
        ExprData::Op(O::Add) => child(0) + child(1),
        ExprData::Op(O::Sub) => child(0) - child(1),
        ExprData::Op(O::Mul) => {
            let v = child(0) * child(1);
            assert_eq!(v % S, 0, "inexact derivative product");
            v / S
        }
        ExprData::Op(O::Div) => {
            assert_eq!(child(1), S);
            child(0)
        }
        _ => panic!("unexpected power derivative node {n:?}"),
    }
}
impl Curve {
    // A monotone change of address leaves the sample range unchanged.
    fn packable(self) -> bool {
        self.bias.abs().max((self.bias + self.gain).abs()) < 2 * S - (S >> super::FRAC)
    }
    pub(super) fn candidates(self, src: &ExprArena, segment: &Segment) -> Vec<(Self, Bounds)> {
        // Rebase the source DAG at the coordinate cut. Keep the original
        // expression outside this fragment, including the predicate.

        let mut a = ExprArena::new();
        let u = a.push_var(0);
        let q = a.push_const(self.q as f32 / S as f32);
        let exponent = src.id_of(src.at(segment.power).kids()[1]);
        let h = a.splice_replacing(src, segment.power, &[(segment.arg, u), (exponent, q)]);
        let d = derivative(&mut a, h);
        let dd = derivative(&mut a, d);
        let bound = |id, order: i128| {
            let mut v = up(coefficient(&a, id).abs() * self.gain, S);
            if self.q < order * S {
                v = up(v * power(self.lo, self.q, Direction::Up), S);
                for _ in 0..order {
                    v = up(v * S, self.lo)
                }
            }
            for _ in 0..order {
                v = up(v * (S - self.lo), S)
            }
            v
        };
        let twice_slope = u64::try_from(up(2 * bound(d, 1), S)).unwrap();
        let curvature = u64::try_from(up(bound(dd, 2), S)).unwrap();
        // At most four rounded sqrt operations, subtraction, reciprocal
        // and product. With width >=1/2 the normalized coordinate error
        // is <2^-18. Reserve one unit of 2^-21 for sample generation
        // and three for the exponent (see power_exponent).
        let bound = Bounds {
            twice_slope,
            curvature,
            generator: 1 + 3 + 4 * twice_slope,
            packable: self.packable(),
        };
        let mut fits = vec![(self, bound)];
        let right = coefficient(&a, d);
        let left = up(right * power(self.lo, self.q, Direction::Up), self.lo);
        for change in change::discover(a.at(u), [a.at(d), a.at(dd)], [left, right]) {
            let candidate = Self { change, ..self };
            fits.push((candidate, change::bounds(candidate)));
        }
        fits
    }
    pub(super) fn map(self) -> impl std::fmt::Debug {
        self.change
    }
    pub(super) fn sample(self, p: i128, q: i128) -> f32 {
        let (low, high) = self.change.inverse(p, q);
        let lo = self.lo + (S - self.lo) * low / S;
        assert!((low..=low + 1).contains(&high) && high <= S && lo >= S / 4096);
        // One directed evaluation suffices. In units of 1/S, the input
        // loses <3 absolute or <3*4096 relative. Each of <=26 square roots
        // contracts relative error and adds <=64 units (root >=1/64).
        // At most 29 factors in [0,1] add their relative errors, and each
        // product loses <=1 absolute. Apply gain <=2 and its last rounding.
        const { assert!(2 * (29 * (3 * 4096 + 26 * 64) + 29) + 1 < S >> 21) };
        let left = self.gain * power(lo, self.q, Direction::Down) / S;
        #[cfg(test)]
        {
            let hi = self.lo + up((S - self.lo) * high, S);
            let right = up(self.gain * power(hi, self.q, Direction::Up), S);
            assert!(
                right >= left && right - left <= S >> 21,
                "generator proof mismatch"
            );
        }
        let step = S >> super::FRAC;
        (self.bias + left + step / 2).div_euclid(step) as f32
    }
    pub(super) fn read(
        self,
        a: &mut ExprArena,
        root: ExprId,
        reader: impl FnOnce(&mut ExprArena, ExprId) -> ExprId,
    ) -> ExprId {
        let s = Segment::parse(a, root).expect("guarded transfer lost its source");
        let mut x = s.arg;
        for _ in 0..self.roots {
            x = a.push_unary(O::Sqrt, x)
        }
        let offset = a.push_const(self.lo as f32 / S as f32);
        let scale = a.push_const(S as f32 / (S - self.lo) as f32);
        let x = a.push_binary(O::Sub, x, offset);
        let x = a.push_binary(O::Mul, x, scale);
        let zero = a.push_const(0.);
        let one = a.push_const(1.);
        let x = a.push_binary(O::Max, x, zero);
        let x = a.push_binary(O::Min, x, one);
        let address = self.change.address(a, x);
        let high = reader(a, address);
        let (yes, no) = if s.low_first {
            (s.low, high)
        } else {
            (high, s.low)
        };
        a.push_ternary(O::If, s.mask, yes, no)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::passes::{EXP2_CLAMP, EXP2_POLY, LOG2_E_MINUS_1, LOG2_POLY};
    #[test]
    fn direct_certificate_tracks_the_target_polynomials() {
        let radius = 0.42f64;
        let delta = LOG2_POLY
            .iter()
            .enumerate()
            .map(|(j, &c)| {
                let k = j as i32 + 3;
                (f64::from(c) - (-1f64).powi(k + 1) / f64::from(k)).abs() * radius.powi(k)
            })
            .sum::<f64>();
        let tail = radius.powi(12) / (12. * (1. - radius));
        assert!(delta + tail < 1.4e-5);
        assert!((f64::from(LOG2_E_MINUS_1) + 1. - std::f64::consts::LOG2_E).abs() < 1e-7);
        // All reduced Horner intermediates have magnitude below 2.
        // Include the final addition to e and scaling by the exponent.
        let round = 2f64.powi(-23);
        assert!(1.45 * (delta + tail) + 128. * round < 2f64.powi(-14));
        const { assert!(EXP2_CLAMP >= 13.) };
        let mut coeff = 1.;
        for (i, &c) in EXP2_POLY.iter().enumerate() {
            if i > 0 {
                coeff *= std::f64::consts::LN_2 / i as f64
            }
            assert!((coeff - f64::from(c)).abs() < round);
        }
        assert!(2. * (2f64.powi(-14) + 2. * 0.7f64.powi(6) / 720. + 2f64.powi(-15)) < 1. / 1024.);
    }
    enum Base {
        Clamped,
        Other,
    }
    fn guarded(cut: f32, exponent: f32, base: Base) -> (ExprArena, ExprId) {
        let mut a = ExprArena::new();
        let x = a.push_var(1);
        let zero = a.push_const(0.);
        let one = a.push_const(1.);
        let x = a.push_binary(O::Max, x, zero);
        let t = a.push_binary(O::Min, x, one);
        let c = a.push_const(cut);
        let high = a.push_binary(O::Lt, c, t);
        let slope = a.push_const(2.);
        let linear = a.push_binary(O::Mul, t, slope);
        let e = a.push_const(exponent);
        let p = a.push_binary(
            O::Pow,
            match base {
                Base::Other => x,
                Base::Clamped => t,
            },
            e,
        );
        let offset = a.push_const(-0.25);
        let power = a.push_ternary(O::MulAdd, p, slope, offset);
        let root = a.push_ternary(O::If, high, power, linear);
        (a, root)
    }
    #[test]
    fn unrelated_names_are_not_power_segments() {
        let (mut a, root) = guarded(0.125, 0.4, Base::Clamped);
        let x = crate::ir::Kernel::x();
        let named = x.sin().by_ref();
        let id = a.splice_term(named.term());
        assert!(matches!(*a.at(id), ExprData::Ref(_)));
        assert!(Segment::parse(&a, id).is_none());
        let [mask, _, low] = *a.at(root).kids() else {
            panic!("expected a guarded field")
        };
        let mask = a.id_of(mask);
        let low = a.id_of(low);
        let other = a.push_ternary(O::If, mask, id, low);
        assert!(Segment::parse(&a, other).is_none());
    }

    #[test]
    fn root_estimates_are_certified_at_rounding_boundaries() {
        for k in (0..=4096)
            .map(|i| i * (S / 4096))
            .chain([1, 3, 7, S - 1, S - 2, S / 4096 + 1])
        {
            let nearest = k * k / S;
            for x in [nearest - 1, nearest, nearest + 1]
                .into_iter()
                .filter(|v| (0..=S).contains(v))
            {
                assert_eq!(floor_root(x), (x * S).isqrt());
            }
        }
    }
    #[test]
    fn coordinate_evidence_must_be_live_and_use_the_right_axis() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let one = a.push_const(1.);
        let square = a.push_binary(O::Mul, x, x);
        let reciprocal = a.push_binary(O::Div, one, x);
        assert!(change::discover(a.at(x), [a.at(x), a.at(one)], [S, 2 * S]).is_empty());
        assert!(change::discover(a.at(y), [a.at(square), a.at(reciprocal)], [S, 2 * S]).is_empty());
        assert!(matches!(
            change::discover(a.at(x), [a.at(x), a.at(square)], [S, 2 * S])[..],
            [Change::Square(_)]
        ));
        assert!(matches!(
            change::discover(a.at(x), [a.at(x), a.at(reciprocal)], [S, 2 * S])[..],
            [Change::Pole(_)]
        ));
    }

    #[test]
    fn fitted_certificates_bound_both_derivatives_and_the_inverse() {
        for exponent in [0.125, 0.21, 0.41666666, 0.5, 0.72, 0.99999994] {
            for cutoff in [1. / 4096., 0.0031308, 0.125, 0.25] {
                let (a, id) = guarded(cutoff, exponent, Base::Clamped);
                let s = Segment::parse(&a, id).unwrap();
                for base in s.coordinates() {
                    for (c, proof) in base.candidates(&a, &s).into_iter().skip(1) {
                        let q = c.q as f64 / S as f64;
                        let lo = c.lo as f64 / S as f64;
                        for i in 0..=256 {
                            let v = i as f64 / 256.;
                            let x = lo + (1. - lo) * v;
                            let (g, d, dd) = match c.change {
                                Change::Square(b) => {
                                    let b = b as f64 / 16.;
                                    (v * (1. + b - b * v), 1. + b - 2. * b * v, -2. * b)
                                }
                                Change::Pole(b) => {
                                    let b = b as f64 / 16.;
                                    let z = 1. + b * v;
                                    (
                                        v * (1. + b) / z,
                                        (1. + b) / z.powi(2),
                                        -2. * b * (1. + b) / z.powi(3),
                                    )
                                }
                                Change::Identity => panic!("duplicate identity"),
                            };
                            let first = 2. * q * (1. - lo) * x.powf(q - 1.);
                            let second = first * (q - 1.) * (1. - lo) / x;
                            assert!(d > 0. && (0. ..=1.).contains(&g));
                            assert!(first * 2. / d <= proof.twice_slope as f64 + 1e-7);
                            assert!(
                                ((second * d - first * dd) / d.powi(3)).abs()
                                    <= proof.curvature as f64 + 1e-7
                            );
                            let (lower, upper) = c.change.inverse(i, 256);
                            assert!(lower >= 0 && upper <= S && upper - lower <= 1);
                            let z = lower as f64 / S as f64;
                            let t = lo + (1. - lo) * z;
                            let sample = c.sample(i, 256) as f64 / 16384.;
                            assert!(
                                (sample - (2. * t.powf(q) - 0.25)).abs()
                                    <= 0.5 / 16384. + 2f64.powi(-21)
                            );
                            let roundtrip = match c.change {
                                Change::Square(k) => z * (1. + k as f64 / 16. * (1. - z)),
                                Change::Pole(k) => {
                                    z * (1. + k as f64 / 16.) / (1. + k as f64 / 16. * z)
                                }
                                Change::Identity => unreachable!(),
                            };
                            assert!((roundtrip - v).abs() < 4e-15);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn proof_requires_a_common_clamp_and_positive_guard() {
        let mut req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (1, 1024.try_into().unwrap()),
        };
        for (cut, p, base) in [
            (0., 0.4, Base::Clamped),
            (0.125, 0.4, Base::Other),
            (0.1, 0., Base::Clamped),
            (0.1, 2., Base::Clamped),
        ] {
            let (a, id) = guarded(cut, p, base);
            assert!(Segment::parse(&a, id).is_none());
            assert!(direct(&a, id, &req).is_none());
        }
        let (a, id) = guarded(0.125, 0.4, Base::Clamped);
        let s = Segment::parse(&a, id).unwrap();
        assert!(!s.low_first);
        assert!(direct(&a, id, &req).is_some());
        req.abs_error = (1, 1025.try_into().unwrap());
        assert!(direct(&a, id, &req).is_none());
    }
    #[test]
    fn endpoint_enclosures_cover_transformed_slopes_curvatures_and_values() {
        for p in [0.125, 0.199_371, 0.25, 0.5, 0.8125, 0.999_999_94] {
            for c in [1. / 4096., 0.02, 0.25] {
                let (a, root) = guarded(c, p, Base::Clamped);
                let s = Segment::parse(&a, root).unwrap();
                let curves = s.coordinates().collect::<Vec<_>>();
                assert!((2 * S..4 * S).contains(&curves.last().unwrap().q));
                for curve in curves {
                    let bounds = curve.candidates(&a, &s)[0].1;
                    let lo = curve.lo as f64 / S as f64;
                    let q = f64::from(p) * 2f64.powi(curve.roots as i32);
                    assert!(lo <= f64::from(c).powf(1. / 2f64.powi(curve.roots as i32)) + 1e-15);
                    for i in 0..=32 {
                        let u = lo + (1. - lo) * i as f64 / 32.;
                        let first = 2. * q * u.powf(q - 1.) * (1. - lo);
                        let second = first * (q - 1.) * (1. - lo) / u;
                        assert!(first * 2. <= bounds.twice_slope as f64 + 1e-9);
                        assert!(second.abs() <= bounds.curvature as f64 + 1e-9);
                        let sample = f64::from(curve.sample(i, 32)) / 16384.;
                        assert!(
                            (sample - (2. * u.powf(q) - 0.25)).abs()
                                <= 0.5 / 16384. + 2f64.powi(-21)
                        );
                    }
                }
            }
        }
    }
}
