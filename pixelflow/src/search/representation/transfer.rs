//! Certified sampled representations for a function of a clamped scalar.
//! Work in the transfer's argument, independently of the expression that
//! produced it. Keep the tighter exact Bernstein proof for low degrees.
mod power;
pub(super) mod symbolic;
use super::{ExprArena, ExprData, ExprId, O, Term};
use crate::ir::{
    Lit,
    requirement::{Certificate, Encoding, Precision},
};
pub(super) use power::direct as guarded_power;

fn derivative(a: &mut ExprArena, h: ExprId) -> ExprId {
    let request = crate::ir::library::derivative(a, h, crate::ir::arena::Axis::X);
    crate::ir::passes::lower_dwrt(a, request).expect("validated smooth transfer must differentiate")
}

// An address has twenty fractional bits before multiplying by the number
// of intervals. Table entries and the rounded result are in Q14.
pub(crate) const ADDRESS: u32 = 20;
pub(crate) const FRAC: u32 = 14;
// The packed selector 2*(N-1)+3 must remain one byte.
pub(crate) const PACKED_MAX: u32 = (u8::MAX as u32 - 1) / 2;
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
fn unit_clamp(n: Term<'_>) -> bool {
    let k = n.kids();
    let literal = |n: Term<'_>, x| matches!(*n,ExprData::Const(Lit::Real(v)) if v == x);
    matches!(*n, ExprData::Op(O::Min))
        && literal(k[1], 1.)
        && matches!(*k[0], ExprData::Op(O::Max))
        && literal(k[0].kids()[1], 0.)
}
fn polynomial(a: &ExprArena, root: ExprId) -> Option<Poly> {
    let mut stack = vec![(root, false)];
    let mut values = std::collections::BTreeMap::<ExprId, Poly>::new();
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
            ExprData::Op(O::Min) if unit_clamp(n) => Poly {
                arg: Some(id),
                c: [0, 1, 0, 0],
            },
            ExprData::Op(op)
                if matches!(op, O::Add | O::Sub | O::Mul)
                    || op
                        .meaning()
                        .is_some_and(|m| m.all_ops(|p| matches!(p, O::Add | O::Sub | O::Mul))) =>
            {
                if !finish {
                    stack.push((id, true));
                    stack.extend(n.children().map(|c| (a.id_of(c), false)));
                    continue;
                }
                let v = |i: usize| values[&a.id_of(k[i])];
                match op.meaning() {
                    Some(meaning) => meaning.eval(
                        |i| Some(v(i)),
                        |_, _| None,
                        |prim, l, r| l.combine(prim, r),
                    )?,
                    None => v(0).combine(op, v(1))?,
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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Cubic([i32; 4]),
    Smooth(symbolic::Recipe),
    Power(power::Curve),
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Table {
    source: Source,
    pub(crate) packed: bool,
    pub(crate) intervals: u32,
    pub(crate) strategy: Strategy,
}

#[derive(Clone, Copy)]
struct Bounds {
    twice_slope: u64,
    curvature: u64,
    // In units of 2^-(ADDRESS+1). Includes coordinate formation.
    // Sample generation itself must fit one such unit for every recipe.
    generator: u64,
    // The proved output range fits two signed Q14 samples per word.
    packable: bool,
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
            generator: 0,
            packable: true,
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
                (self.twice_slope + rounding + self.generator) * den + num * scale,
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
            // The original range proof encloses the source plus each
            // certified error. A replacement can reuse that proof only
            // within an already certified margin (zero for counts).
            if contract.output.is_some()
                && !contract.alternatives.iter().any(|arm| {
                    let (n, d) = arm.error;
                    u128::from(x) * u128::from(d) <= u128::from(n) * u128::from(y)
                })
            {
                return false;
            }
            // The largest adjacent Q14 difference times the Q20
            // remainder, plus half a rounding unit, must fit a signed word.
            strategy == Strategy::Nearest
                || (self.twice_slope * ONE).div_ceil(2 * u64::from(n))
                    + u64::from(self.generator != 0)
                    < u64::from(MAX_INTERVALS)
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

/// One normalized transfer may occur at multiple warps and tolerances.
#[derive(Default)]
pub(crate) struct Derivatives {
    smooth: std::collections::BTreeMap<symbolic::Recipe, symbolic::Proof>,
    powers: std::collections::BTreeMap<power::Curve, Vec<(power::Curve, Bounds)>>,
}

/// A transfer h(t) before discretization. Bounds belong to the chosen
/// coordinate. Only the recipe for h is shared across different arguments.
struct Transfer {
    arg: ExprId,
    source: Source,
    bounds: Bounds,
}

impl Derivatives {
    pub(crate) fn addressed(
        &mut self,
        a: &mut ExprArena,
        source: ExprId,
        contract: &Precision,
    ) -> Option<Vec<(ExprId, Table, Certificate)>> {
        let mut options = vec![];
        if let Some(segment) = power::Segment::parse(a, source) {
            for curve in segment.coordinates() {
                let fits = self
                    .powers
                    .entry(curve)
                    .or_insert_with(|| curve.candidates(a, &segment));
                for &(candidate, bound) in fits.iter() {
                    Transfer {
                        arg: source,
                        source: Source::Power(candidate),
                        bounds: bound,
                    }
                    .append(contract, &mut options);
                }
            }
        } else if let Some((f, b)) =
            polynomial(a, source).and_then(|f| Some((f, Bounds::derive(f.c)?)))
        {
            Transfer {
                arg: f.arg?,
                source: Source::Cubic(f.c),
                bounds: b,
            }
            .append(contract, &mut options);
        } else {
            let (arg, recipe, bounds) = symbolic::derive(a, source, self)?;
            // Prove the alternate address independently. Its smoother
            // residual can fit even when no table in the original axis does.
            let original = Transfer {
                arg,
                source: Source::Smooth(recipe),
                bounds,
            };
            let extra = self.coordinate(a, &original, contract);
            original.append(contract, &mut options);
            if let Some(transformed) = extra {
                let previous = options.len();
                let cut = transformed.arg;
                transformed.append(contract, &mut options);
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!(
                        "TRANSFER_DAG_CUT source={source:?} address={cut:?} offers={}",
                        options.len() - previous
                    );
                }
            }
        }
        Some(options)
    }
}
impl Transfer {
    fn append(self, contract: &Precision, options: &mut Vec<(ExprId, Table, Certificate)>) {
        let Self {
            arg,
            source,
            bounds,
        } = self;
        for strategy in [Strategy::Nearest, Strategy::Linear] {
            if let Some((intervals, cert)) = bounds.choose(strategy, contract) {
                let table = Table {
                    source: source.clone(),
                    intervals,
                    strategy,
                    packed: false,
                };
                if bounds.packable && strategy == Strategy::Linear && intervals <= PACKED_MAX {
                    options.push((
                        arg,
                        Table {
                            packed: true,
                            ..table.clone()
                        },
                        cert,
                    ));
                }
                options.push((arg, table, cert));
            }
        }
    }
}

impl Table {
    pub(crate) fn coordinate(&self) -> String {
        match &self.source {
            Source::Power(c) => format!("{:?}", c.map()),
            _ => "Identity".into(),
        }
    }
    pub(crate) fn roots(&self) -> usize {
        match &self.source {
            Source::Power(c) => c.roots,
            _ => 0,
        }
    }
    pub(crate) fn read_at(
        &self,
        a: &mut ExprArena,
        arg: ExprId,
        reader: impl FnOnce(&mut ExprArena, ExprId) -> ExprId,
    ) -> ExprId {
        if let Source::Power(curve) = &self.source {
            curve.read(a, arg, reader)
        } else {
            reader(a, arg)
        }
    }
    pub(crate) fn len(&self) -> u32 {
        self.intervals + u32::from(self.strategy == Strategy::Linear)
    }

    pub(crate) fn samples(&self, derivatives: &Derivatives) -> Vec<f32> {
        let n = i128::from(self.intervals);
        let positions = (0..self.len()).map(|i| {
            let j = i128::from(i);
            match self.strategy {
                Strategy::Nearest => (2 * j + 1, 2 * n),
                Strategy::Linear => (j, n),
            }
        });
        let c = match &self.source {
            Source::Cubic(c) => *c,
            Source::Power(curve) => return positions.map(|(p, q)| curve.sample(p, q)).collect(),
            Source::Smooth(recipe) => return derivatives.smooth[recipe].samples(positions),
        };
        positions
            .map(|(p, q)| {
                let [a, b, c, d] = c.map(i128::from);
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
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (1, d.try_into().unwrap()),
            alternatives: vec![],
        }
    }
    #[test]
    fn lookup_cannot_spend_error_outside_the_result_interval() {
        let f = Bounds::derive([0, 0, 3, -2]).unwrap();
        let mut p = proof(510);
        p.output = Some(crate::ir::requirement::Interval::Real([0, 1f32.to_bits()]));
        p.alternatives.push(Certificate {
            encoding: Encoding::Binary32,
            error: (0, 1),
        });
        assert!(f.choose(Strategy::Linear, &p).is_none());
        p.alternatives[0].error = (1, 1020);
        assert_eq!(
            f.choose(Strategy::Linear, &p),
            f.choose(Strategy::Linear, &proof(1020))
        );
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
    fn derivatives_follow_the_transfer_across_warps_and_requirements() {
        let mut a = ExprArena::new();
        let mut cache = Derivatives::default();
        let zero = a.push_const(0.);
        let one = a.push_const(1.);
        let mut curve = |i| {
            let x = a.push_var(i);
            let x = a.push_binary(O::Max, x, zero);
            let t = a.push_binary(O::Min, x, one);
            let wave = a.push_unary(O::Sin, t);
            (t, a.push_unary(O::Neg, wave))
        };
        let (t, x) = curve(0);
        let (_, y) = curve(1);
        let first = cache.addressed(&mut a, x, &proof(510)).unwrap();
        assert!(!first.is_empty());
        assert!(first.iter().all(|(arg, _, _)| *arg == t));
        let second = cache.addressed(&mut a, y, &proof(1020)).unwrap();
        assert_eq!(cache.smooth.len(), 1);
        for (_, table, cert) in first {
            assert!(
                second
                    .iter()
                    .any(|(_, other, _)| other.strategy == table.strategy
                        && other.packed == table.packed
                        && other.intervals > table.intervals)
            );
            for (i, code) in table.samples(&cache).into_iter().enumerate() {
                let offset = if table.strategy == Strategy::Nearest {
                    0.5
                } else {
                    0.
                };
                let point = (i as f64 + offset) / f64::from(table.intervals);
                let error = (f64::from(code) / ONE as f64 + point.sin()).abs();
                assert!(error <= cert.error.0 as f64 / cert.error.1 as f64);
            }
        }
        let mixed = a.push_binary(O::Add, x, y);
        assert!(cache.addressed(&mut a, mixed, &proof(510)).is_none());
        let wide = a.push_binary(O::Add, t, t);
        let cos = a.push_unary(O::Cos, wide);
        assert!(cache.addressed(&mut a, cos, &proof(510)).is_none());
        let t2 = a.push_binary(O::Mul, t, t);
        let t4 = a.push_binary(O::Mul, t2, t2);
        let (_, _, b) = symbolic::derive(&a, t4, &mut cache).unwrap();
        assert_eq!((b.twice_slope, b.curvature), (8, 12));
        let cos = a.push_unary(O::Cos, t);
        let tables = cache.addressed(&mut a, cos, &proof(510)).unwrap();
        assert_eq!(tables.len(), 3);
    }

    #[test]
    fn a_tight_requirement_can_admit_only_the_residual_table() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let one = a.push_const(1.);
        let lo = a.push_binary(O::Max, x, zero);
        let t = a.push_binary(O::Min, lo, one);
        let u = a.push_binary(O::Mul, t, t);
        let fourth = a.push_binary(O::Mul, u, u);
        let mut cache = Derivatives::default();
        let request = proof(15_500);
        let (_, _, full) = symbolic::derive(&a, fourth, &mut cache).unwrap();
        for strategy in [Strategy::Nearest, Strategy::Linear] {
            assert!(full.choose(strategy, &request).is_none());
        }
        let offers = cache.addressed(&mut a, fourth, &request).unwrap();
        let [(address, table, cert)] = &offers[..] else {
            panic!("expected one interpolated square in the squared coordinate");
        };
        assert_ne!(*address, t);
        assert_eq!(table.strategy, Strategy::Linear);
        assert_eq!(table.len(), 637);
        assert!(cert.error.0 * 15_500 <= cert.error.1);
    }

    #[test]
    fn signed_interpolation_stays_inside_the_certificate() {
        for c in [[0, 0, 3, -2], [1, 0, -3, 2]] {
            let f = Bounds::derive(c).unwrap();
            let (intervals, cert) = f.choose(Strategy::Linear, &proof(510)).unwrap();
            let t = Table {
                source: Source::Cubic(c),
                packed: false,
                intervals,
                strategy: Strategy::Linear,
            };
            let table = t.samples(&Derivatives::default());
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
