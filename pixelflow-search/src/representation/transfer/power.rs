//! A guarded, fractional power admits a family of coordinate changes.
//! Keep the guard and low segment exact. Only resample the upper segment.
use super::{Bounds, ExprArena, ExprData, ExprId, Lit, O, Term, derivative, unit_clamp};
use crate::representation::{Encoding, Selection, bounded_axis};
use pixelflow_ir::{dyadic::Dyadic, requirement::Requirement};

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
                roots,
                q,
                gain: self.gain,
                bias: self.bias,
                lo,
            };
            q *= 2;
            start = (start * S).isqrt();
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
pub(in crate::representation) fn direct(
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
    })
}

enum Direction {
    Down,
    Up,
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
        let r = (x * S).isqrt();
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
    pub(super) fn bounds(self) -> Bounds {
        let mut a = ExprArena::new();
        let u = a.push_var(0);
        let q = a.push_const(self.q as f32 / S as f32);
        let h = a.push_binary(O::Pow, u, q);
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
        Bounds {
            twice_slope,
            curvature,
            generator: 1 + 3 + 4 * twice_slope,
            packable: self.bias.abs().max((self.bias + self.gain).abs())
                < 2 * S - (S >> super::FRAC),
        }
    }
    pub(super) fn sample(self, p: i128, q: i128) -> f32 {
        let offset = (S - self.lo) * p;
        let lo = self.lo + offset / q;
        let hi = self.lo + up(offset, q);
        let left = self.gain * power(lo, self.q, Direction::Down) / S;
        let right = up(self.gain * power(hi, self.q, Direction::Up), S);
        assert!(
            right - left <= S >> 21,
            "sample escaped its generator certificate"
        );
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
        let high = reader(a, x);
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
    use pixelflow_ir::passes::{EXP2_CLAMP, EXP2_POLY, LOG2_E_MINUS_1, LOG2_POLY};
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
        let x = pixelflow_ir::Kernel::x();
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
    fn proof_requires_a_common_clamp_and_positive_guard() {
        let mut req = Requirement {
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
                    let bounds = curve.bounds();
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
