//! Certified sampled representations for a function of a clamped scalar.
//! Work in the transfer's argument, independently of the expression that
//! produced it. The coefficient array has fixed degree, never pixel extent.
use super::{ExprArena, ExprData, ExprId, O, Term};
use pixelflow_ir::{
    Lit,
    requirement::{Certificate, Encoding, Precision},
};

// An address has twenty fractional bits before multiplying by the number
// of intervals. Table entries and the rounded result are in Q14.
pub(crate) const ADDRESS: u32 = 20;
pub(crate) const FRAC: u32 = 14;
const ONE: u64 = 1 << FRAC;
const MAX_INTERVALS: u32 = (i32::MAX as u32) >> ADDRESS;

#[derive(Clone, Copy)]
struct Poly {
    arg: Option<ExprId>,
    c: [i32; 4],
}

impl Poly {
    fn combine(self, op: O, other: Self) -> Option<Self> {
        let arg = match (self.arg, other.arg) {
            (Some(x), Some(y)) if x != y => return None,
            (x, y) => x.or(y),
        };
        let mut c = [0i32; 4];
        for (i, x) in self.c.into_iter().enumerate() {
            match op {
                O::Add => c[i] = x.checked_add(other.c[i])?,
                O::Sub => c[i] = x.checked_sub(other.c[i])?,
                O::Mul => {
                    for (j, y) in other.c.into_iter().enumerate() {
                        let p = x.checked_mul(y)?;
                        if p != 0 {
                            let slot = c.get_mut(i + j)?;
                            *slot = slot.checked_add(p)?;
                        }
                    }
                }
                _ => unreachable!("unsupported polynomial operator"),
            }
        }
        Some(Self { arg, c })
    }
}

// Visit just the transfer. Stop on the clamp, so a large or time-varying
// radial/warped argument never needs a polynomial representation.
fn polynomial(a: &ExprArena, root: ExprId) -> Option<Poly> {
    let mut stack = vec![(root, false)];
    let mut values = std::collections::BTreeMap::<ExprId, Poly>::new();
    let literal = |n: Term<'_>, x| matches!(*n,ExprData::Const(Lit::Real(v)) if v == x);
    while let Some((id, finish)) = stack.pop() {
        if values.contains_key(&id) {
            continue;
        }
        let n = a.at(id);
        let k = n.kids();
        let value = match *n {
            ExprData::Const(Lit::Real(x))
                if x.is_finite() && x.fract() == 0. && x.abs() <= (1 << 24) as f32 =>
            {
                Poly {
                    arg: None,
                    c: [x as i32, 0, 0, 0],
                }
            }
            ExprData::Op(O::Min)
                if literal(k[1], 1.)
                    && matches!(*k[0], ExprData::Op(O::Max))
                    && literal(k[0].kids()[1], 0.) =>
            {
                Poly {
                    arg: Some(id),
                    c: [0, 1, 0, 0],
                }
            }
            ExprData::Op(op @ (O::Add | O::Sub | O::Mul | O::MulAdd)) => {
                if !finish {
                    stack.push((id, true));
                    stack.extend(n.children().map(|c| (a.id_of(c), false)));
                    continue;
                }
                let v = |i: usize| values[&a.id_of(k[i])];
                if op == O::MulAdd {
                    v(0).combine(O::Mul, v(1))?.combine(O::Add, v(2))?
                } else {
                    v(0).combine(op, v(1))?
                }
            }
            _ => return None,
        };
        values.insert(id, value);
    }
    Some(values[&root])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Strategy {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Table {
    c: [i32; 4],
    pub(crate) intervals: u32,
    pub(crate) strategy: Strategy,
}

#[derive(Clone, Copy)]
struct Bounds {
    twice_slope: u64,
    curvature: u64,
}

impl Bounds {
    fn derive(c: [i32; 4]) -> Option<Self> {
        let [a, b, c, d] = c.map(i128::from);
        // Three times the Bernstein ordinates. Their convex hull proves
        // the samples and every interpolated value stay in [0,1].
        if [3 * a, 3 * a + b, 3 * a + 2 * b + c, 3 * (a + b + c + d)]
            .into_iter()
            .any(|v| !(0..=3).contains(&v))
        {
            return None;
        }
        // h' is quadratic. Check endpoints and the stationary point
        // -c/(3d) when internal. h'' is affine. Round bounds outward.
        let left = 2 * c;
        let right = 2 * c + 6 * d;
        let mut slope = 2 * b.abs().max((b + 2 * c + 3 * d).abs());
        if left.signum() * right.signum() < 0 {
            let p = (2 * (3 * d * b - c * c)).unsigned_abs();
            let q = (3 * d).unsigned_abs();
            slope = slope.max(i128::try_from(p.div_ceil(q)).ok()?);
        }
        Some(Self {
            twice_slope: u64::try_from(slope).ok()?,
            curvature: u64::try_from(left.abs().max(right.abs())).ok()?,
        })
    }

    fn certificate(self, strategy: Strategy, n: u32) -> Certificate {
        // The truncated argument contributes L/2^ADDRESS. A nearest
        // midpoint adds L/(2n), interpolation adds M/(8n²). Rounding
        // the table contributes half a unit and interpolation one more half.
        let n = u64::from(n);
        let (num, den, rounds) = match strategy {
            Strategy::Nearest => (self.twice_slope, 4 * n, 1),
            Strategy::Linear => (self.curvature, 8 * n * n, 2),
        };
        let scale = 2 << ADDRESS;
        let rounding = rounds * (scale / (2 * ONE));
        Certificate {
            encoding: Encoding::Fixed {
                fractional_bits: FRAC,
            },
            error: (
                (self.twice_slope + rounding) * den + num * scale,
                scale * den,
            ),
        }
    }

    fn choose(self, strategy: Strategy, contract: &Precision) -> Option<(u32, Certificate)> {
        let (p, q) = contract.abs_error;
        let legal = |n| {
            let (x, y) = self.certificate(strategy, n).error;
            if u128::from(x) * u128::from(q.get()) > u128::from(y) * u128::from(p) {
                return false;
            }
            // The largest adjacent Q14 difference times the Q20
            // remainder, plus half a rounding unit, must fit a signed word.
            strategy == Strategy::Nearest
                || (self.twice_slope * ONE).div_ceil(2 * u64::from(n)) < u64::from(MAX_INTERVALS)
        };
        let (mut lo, mut hi) = (1, MAX_INTERVALS);
        if !legal(hi) {
            return None;
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            if legal(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some((lo, self.certificate(strategy, lo)))
    }
}

pub(crate) fn offers(
    a: &ExprArena,
    source: ExprId,
    contract: &Precision,
) -> Option<(ExprId, Vec<(Table, Certificate)>)> {
    let f = polynomial(a, source)?;
    let arg = f.arg?;
    let bounds = Bounds::derive(f.c)?;
    let options = [Strategy::Nearest, Strategy::Linear]
        .into_iter()
        .filter_map(|strategy| {
            let (intervals, cert) = bounds.choose(strategy, contract)?;
            Some((
                Table {
                    c: f.c,
                    intervals,
                    strategy,
                },
                cert,
            ))
        })
        .collect();
    Some((arg, options))
}

impl Table {
    pub(crate) fn len(self) -> u32 {
        self.intervals + u32::from(self.strategy == Strategy::Linear)
    }

    // Evaluate h(p/q) as a rational and round only once. The ABI holds
    // the integer Q14 code as an exactly representable f32, one word each.
    pub(crate) fn samples(self) -> Vec<f32> {
        let n = i128::from(self.intervals);
        let [a, b, c, d] = self.c.map(i128::from);
        (0..self.len())
            .map(|i| {
                let j = i128::from(i);
                let (p, q) = match self.strategy {
                    Strategy::Nearest => (2 * j + 1, 2 * n),
                    Strategy::Linear => (j, n),
                };
                let numerator = ((d * p + c * q) * p + b * q * q) * p + a * q * q * q;
                let denominator = q * q * q;
                let code = (numerator * i128::from(ONE) + denominator / 2) / denominator;
                assert!(
                    (0..=i128::from(ONE)).contains(&code),
                    "transfer left its proved range"
                );
                code as f32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn proof(d: u64) -> Precision {
        Precision {
            inputs: vec![],
            scheduled: 0,
            abs_error: (1, d.try_into().unwrap()),
            alternatives: vec![],
        }
    }
    #[test]
    fn derivative_bounds_set_both_resolutions_and_track_the_contract() {
        let f = Bounds::derive([0, 0, 3, -2]).unwrap();
        assert_eq!((f.twice_slope, f.curvature), (3, 6));
        for (strategy, expected) in [(Strategy::Nearest, 389), (Strategy::Linear, 20)] {
            let (n, c) = f.choose(strategy, &proof(510)).unwrap();
            assert_eq!(n, expected);
            let (x, y) = c.error;
            assert!(x * 510 <= y);
            let (x, y) = f.certificate(strategy, n - 1).error;
            assert!(x * 510 > y);
            assert!(f.choose(strategy, &proof(255)).unwrap().0 < n);
            assert!(f.choose(strategy, &proof(1020)).unwrap().0 > n);
            let mut exact = proof(1);
            exact.abs_error.0 = 0;
            assert!(f.choose(strategy, &exact).is_none());
        }
        let square = Bounds::derive([0, 0, 1, 0]).unwrap();
        // The error alone allows twelve intervals, but h'(1)=2.
        // At sixteen, the conservative Q14 delta is 2049, too large
        // for a signed product with the Q20 weight. Seventeen fits.
        let (x, y) = square.certificate(Strategy::Linear, 12).error;
        assert!(510 * x <= y);
        let delta = |n: u64| (2 * ONE).div_ceil(n) + 1;
        assert!(delta(16) * (1 << ADDRESS) + (1 << (ADDRESS - 1)) > i32::MAX as u64);
        assert!(delta(17) * (1 << ADDRESS) + (1 << (ADDRESS - 1)) <= i32::MAX as u64);
        assert_eq!(square.choose(Strategy::Linear, &proof(510)).unwrap().0, 17);
        assert!(Bounds::derive([0, 0, 3, 0]).is_none());
        assert!(Bounds::derive([0, 0, 3, -4]).is_none());
    }

    #[test]
    fn signed_interpolation_stays_inside_the_certificate() {
        for c in [[0, 0, 3, -2], [1, 0, -3, 2]] {
            let f = Bounds::derive(c).unwrap();
            let (intervals, cert) = f.choose(Strategy::Linear, &proof(510)).unwrap();
            let t = Table {
                c,
                intervals,
                strategy: Strategy::Linear,
            };
            let table = t.samples();
            let m = 1_i64 << ADDRESS;
            for k in (0..m).step_by(127).chain([m]) {
                let u = k * i64::from(intervals);
                let j = (u / m).min(i64::from(intervals) - 1);
                let weight = u - j * m;
                let j = j as usize;
                let a = table[j] as i64;
                let delta = table[j + 1] as i64 - a;
                let product = i32::try_from(delta * weight + m / 2).unwrap();
                let q = a + i64::from(product >> ADDRESS);
                let (k, m) = (i128::from(k), i128::from(m));
                let cubic = k * k * (3 * m - 2 * k);
                let denominator = m * m * m;
                let exact = if c[0] == 0 {
                    cubic
                } else {
                    denominator - cubic
                };
                let err = (i128::from(q) * (denominator >> FRAC) - exact).abs();
                let (x, y) = cert.error;
                assert!(err * i128::from(y) <= denominator * i128::from(x));
            }
        }
    }
}
