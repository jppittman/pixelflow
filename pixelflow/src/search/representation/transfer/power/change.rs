//! Discover normalized coordinates from live terms of the derivative DAG.
//! Only a square of the argument and a simple pole have inverse proofs here.
//! No target prices participate in the proof, and no inverse runs per pixel.
use super::{Bounds, Curve, Direction, ExprArena, ExprId, O, S, Term, literal, power, up};

const GRID: i128 = 16;
const K: i128 = 1 << 32;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(in crate::search::representation::transfer) enum Change {
    #[default]
    Identity,
    Square(i128),
    Pole(i128),
}

// Normalize a live t*t or c/t to fix 0 and 1. For slopes L,R of
// the transfer at the two ends solve L/g'(0) = R/g'(1).
// The dyadic fit is a proposal. Verify the rounded map independently.
pub(super) fn discover(x: Term<'_>, roots: [Term<'_>; 2], [left, right]: [i128; 2]) -> Vec<Change> {
    let mut square = false;
    let mut pole = false;
    for root in roots {
        for node in root.descendants() {
            if !matches!(node.op(), Some(O::Mul | O::Div)) {
                continue;
            }
            let k = node.kids();
            if k[1] != x {
                continue;
            }
            match node.kind() {
                O::Mul if k[0] == x => square = true,
                O::Div if literal(k[0]).is_some_and(|c| c != 0) => pole = true,
                _ => {}
            }
        }
    }
    let mut maps = vec![];
    if square {
        let b = ((left - right) * GRID + (left + right) / 2).div_euclid(left + right);
        if b != 0 && b.abs() <= GRID * 7 / 8 {
            maps.push(Change::Square(b))
        }
    }
    if pole {
        let ratio = left * S / right;
        let b = ((ratio * S).isqrt() * GRID + S / 2) / S - GRID;
        if b != 0 && (-GRID * 7 / 8..=GRID * 8).contains(&b) {
            maps.push(Change::Pole(b))
        }
    }
    maps
}

impl Change {
    // g(v)=v(1+b-bv) or v(1+b)/(1+bv). The fit limits above imply
    // g' >= 1/9 everywhere, including the endpoints.
    pub(super) fn address(self, a: &mut ExprArena, v: ExprId) -> ExprId {
        let b = match self {
            Self::Identity => return v,
            Self::Square(b) | Self::Pole(b) => b,
        };
        let one = a.push_const(1.);
        let slope = a.push_const(b as f32 / GRID as f32);
        let gain = a.push_const((GRID + b) as f32 / GRID as f32);
        let bv = a.push_binary(O::Mul, slope, v);
        let value = match self {
            Self::Square(_) => {
                let factor = a.push_binary(O::Sub, gain, bv);
                a.push_binary(O::Mul, v, factor)
            }
            Self::Pole(_) => {
                let num = a.push_binary(O::Mul, gain, v);
                let den = a.push_binary(O::Add, one, bv);
                a.push_binary(O::Div, num, den)
            }
            Self::Identity => unreachable!(),
        };
        let zero = a.push_const(0.);
        let value = a.push_binary(O::Max, value, zero);
        a.push_binary(O::Min, value, one)
    }
    // Enclose the argument of the selected sample, at most one Q52 unit wide.
    pub(super) fn inverse(self, p: i128, q: i128) -> (i128, i128) {
        match self {
            Self::Identity => (S * p / q, up(S * p, q)),
            Self::Pole(b) => {
                let n = GRID * p * S;
                let d = (GRID + b) * q - b * p;
                (n / d, up(n, d))
            }
            Self::Square(b) => {
                // Exact integer comparison, even when the inverse is irrational.
                let (mut lo, mut hi) = (0, S);
                while hi - lo > 1 {
                    let v = (lo + hi) / 2;
                    if v * ((GRID + b) * S - b * v) * q <= p * GRID * S * S {
                        lo = v
                    } else {
                        hi = v
                    }
                }
                (lo, hi)
            }
        }
    }
}

// For x=l+(1-l)v and F=a*x^q+c, write g'=P*B^r with B affine.
// H=F∘g⁻¹. The sign of H'' is the sign of the affine residual
// D=(q-1)(1-l) B - r B' x. This avoids interval cancellation in
// F''g'-F'g'' and locates the only possible interior maximum of H'.
#[derive(Clone, Copy)]
struct Point {
    v: i128,        // position in the normalized interval
    slope: i128,    // F' in Q32, rounded up
    ratio: i128,    // F'/x
    inv: i128,      // 1/g'
    factor: i128,   // 1/(B g'^2)
    residual: i128, // exact, signed Q104
}
fn mul(a: i128, b: i128) -> i128 {
    up(a * b, K)
}
impl Point {
    fn at(curve: Curve, v: i128) -> Self {
        let width = S - curve.lo;
        let x = curve.lo + width * v / S;
        let (b, pole) = match curve.change {
            Change::Identity => unreachable!("identity has its own endpoint proof"),
            Change::Square(b) => (b * S / GRID, false),
            Change::Pole(b) => (b * S / GRID, true),
        };
        let line = if pole {
            S + b * v / S
        } else {
            S + b - 2 * b * v / S
        };
        let inv = if pole {
            up(up(line * K / S * line, S) * S, S + b)
        } else {
            up(K * S, line)
        };
        let factor = up(mul(inv, inv) * S, line);
        let amplitude = up(up(curve.gain * curve.q, S) * width, S);
        let slope = up(up(amplitude * power(x, curve.q, Direction::Up), S) * K, x);
        // lo and q have at most 24 and 26 fractional bits. The
        // panel endpoints and the fitted coefficient are also dyadic.
        assert_eq!(width * line % S, 0);
        let residual = (curve.q - S) * (width * line / S) + 2 * b * x;
        Self {
            v,
            slope,
            ratio: up(slope * S, x),
            inv,
            factor,
            residual,
        }
    }
}

#[derive(Default)]
struct Enclosure {
    slope: i128,
    curvature: i128,
}
impl Enclosure {
    fn cover(&mut self, curve: Curve, [a, b]: [Point; 2], depth: usize) {
        let interior = a.residual > 0 && b.residual < 0;
        let mut slope = mul(a.slope, a.inv).max(mul(b.slope, b.inv));
        if interior {
            slope = slope.max(mul(a.slope.max(b.slope), a.inv.max(b.inv)))
        }
        // Each of F'/x, 1/(B g'^2), and |D| attains its maximum
        // at an endpoint. They need not attain it at the same one.
        let peak = a.residual.abs().max(b.residual.abs());
        let curvature = mul(
            mul(a.ratio.max(b.ratio), a.factor.max(b.factor)),
            up(peak, S * S / K),
        );
        let at = |p: Point| mul(mul(p.ratio, p.factor), up(p.residual.abs(), S * S / K));
        let best_m = self.curvature.max(at(a)).max(at(b));
        let best_l = self.slope.max(mul(a.slope, a.inv)).max(mul(b.slope, b.inv));
        // Stop as soon as splitting cannot improve either integer price
        // input. The depth limit only loosens bounds, never the contract.
        if depth > 0 && (up(curvature, K) > up(best_m, K) || up(2 * slope, K) > up(2 * best_l, K)) {
            let mid = (a.v + b.v) / 2;
            let p = Point::at(curve, mid);
            self.cover(curve, [a, p], depth - 1);
            self.cover(curve, [p, b], depth - 1);
        } else {
            self.slope = self.slope.max(slope);
            self.curvature = self.curvature.max(curvature);
        }
    }
}
pub(super) fn bounds(curve: Curve) -> Bounds {
    let mut proof = Enclosure::default();
    proof.cover(curve, [Point::at(curve, 0), Point::at(curve, S)], 8);
    let twice_slope = u64::try_from(up(2 * proof.slope, K)).unwrap();
    let curvature = u64::try_from(up(proof.curvature, K)).unwrap();
    // The earlier coordinate error (2^-18) is amplified by at most
    // 9, plus at most 2^-18 from address arithmetic including division.
    // Round up to 2^-14. Account separately for the exponent and sample.
    Bounds {
        twice_slope,
        curvature,
        generator: 4 + 64 * twice_slope,
        packable: curve.packable(),
    }
}
