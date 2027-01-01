//! Bounded univariate transfers. Differentiate once in the coordinate
//! supplied by the clamp, before any conversion to integer coordinates.
//! Only the selected sample generator runs, never at pixel frequency.
use super::derivative;
use super::{Bounds, ExprArena, ExprData, ExprId, Lit, O};
use crate::ir::dyadic::Dyadic;
use crate::search::representation::{Encoded, Result};
use std::sync::Arc;

// Tabulate D^k f(0) once per primitive through the same symbolic path
// as DX and DXX. Both the direct and sampled implementations consume it.
type Column = [i128; TAIL as usize + 1];
fn coefficients(op: O) -> Column {
    let mut a = ExprArena::new();
    let t = a.push_var(0);
    let mut h = a.push_unary(op, t);
    std::array::from_fn(|k| {
        if k != 0 {
            h = derivative(&mut a, h);
        }
        let mut n = a.at(h);
        let mut scale = 1;
        while matches!(*n, ExprData::Op(O::Neg)) {
            scale = -scale;
            n = n.kids()[0];
        }
        assert_eq!(n.child_count(), 1, "primitive derivative lost its argument");
        assert_eq!(a.id_of(n.kids()[0]), t, "unexpected change of variable");
        match *n {
            ExprData::Op(O::Sin) => 0,
            ExprData::Op(O::Cos | O::Exp) => scale,
            _ => panic!("unproved derivative at zero: {n:?}"),
        }
    })
}
fn sign(op: O, k: u32) -> i128 {
    use std::sync::LazyLock;
    static SIN: LazyLock<Column> = LazyLock::new(|| coefficients(O::Sin));
    static COS: LazyLock<Column> = LazyLock::new(|| coefficients(O::Cos));
    static EXP: LazyLock<Column> = LazyLock::new(|| coefficients(O::Exp));
    let c = match op {
        O::Sin => &SIN,
        O::Cos => &COS,
        O::Exp => &EXP,
        _ => unreachable!("unknown series"),
    };
    c[k as usize]
}
fn factorial(k: u32) -> i128 {
    (1..=i128::from(k)).product()
}

// A signed Horner contraction in the existing word algebra. Each
// projection is a rounding boundary in the regular fixed-point proof.
pub(in crate::search::representation) fn direct(
    a: &mut ExprArena,
    x: Encoded,
    op: O,
) -> Result<Encoded> {
    let f = x.frac;
    if f > 15 || x.mag > 1u64 << f {
        return Err("series needs a signed unit argument and a word-safe square");
    }
    let unit = 1i128 << f;
    let coefficient = |a: &mut ExprArena, k| {
        let den = factorial(k);
        let num = sign(op, k) * unit;
        let code = (num + den / 2).div_euclid(den);
        Encoded {
            id: a.push_lit(Lit::Int(code as i32)),
            mag: num.unsigned_abs().div_ceil(den as u128) as u64,
            err: u64::from(num % den != 0),
            frac: f,
        }
    };
    let times = |a: &mut ExprArena, l: Encoded, r| l.combine(r, O::Mul, a)?.project(f, a);
    // Degree seven. Even/odd symmetry deletes half the columns.
    let (stride, mut k, z) = match op {
        O::Exp => (1, 7, x),
        O::Cos => (2, 6, times(a, x, x)?),
        O::Sin => (2, 7, times(a, x, x)?),
        _ => unreachable!("unknown series"),
    };
    let mut y = coefficient(a, k);
    while k >= stride {
        k -= stride;
        y = times(a, z, y)?.combine(coefficient(a, k), O::Add, a)?;
    }
    if op == O::Sin {
        y = times(a, x, y)?;
    }
    // Remainder <= sup |D^8| / 8!. Include the true value in mag.
    let m = if op == O::Exp { 3 } else { 1 };
    let tail = (2 * unit * m + factorial(8) - 1) / factorial(8);
    y.err = y
        .err
        .checked_add(tail as u64)
        .ok_or("series proof overflow")?;
    y.mag = super::super::fits(y.mag + (tail as u64).div_ceil(2))?;
    if op != O::Exp {
        // Nonexpansive. Preserve the unit domain for subsequent calls.
        let lower = a.push_lit(Lit::Int(-1 << f));
        let upper = a.push_lit(Lit::Int(1 << f));
        let id = a.push_binary(O::IMax, y.id, lower);
        y.id = a.push_binary(O::IMin, id, upper);
        y.mag = 1 << f;
    }
    Ok(y)
}

// Q40 is compiler-only. At a product each operand is below 2^55.
// One extra 2^-21 unit in the table certificate covers all generator
// error. Reject the whole offer if the accumulated bound exceeds it.
const S: i128 = 1 << 40;
const LIMIT: i128 = 1 << 14;
const TAIL: u32 = 14;
// Keep the normalized kernel itself. The full canonical bytes include
// operand order and exact literals, and do not depend on arena numbering.
pub(super) type Recipe = Arc<[u8]>;
pub(super) struct Proof {
    pub(super) function: crate::ir::Kernel,
    bounds: Bounds,
}

fn literal(v: f32) -> Option<i128> {
    let (m, f) = Dyadic::from_f32(v)?.to_fixed_i32()?;
    (f <= 40).then(|| i128::from(m) * (S >> f))
}

impl Proof {
    pub(super) fn samples(&self, positions: impl Iterator<Item = (i128, i128)>) -> Vec<f32> {
        let mut work = self.function.dag().side_table(0i128);
        positions
            .map(|(p, q)| {
                for n in self.function.dag().iter() {
                    let k = n.kids();
                    let x = |i: usize| work[k[i]];
                    work[n] = match *n {
                        ExprData::Var(0) => p * S / q,
                        ExprData::Const(Lit::Real(v)) => {
                            literal(v).expect("uncertified sample literal")
                        }
                        ExprData::Op(O::Mul) => x(0) * x(1) / S,
                        ExprData::Op(O::Add) => x(0) + x(1),
                        ExprData::Op(O::Sub) => x(0) - x(1),
                        ExprData::Op(O::Neg) => -x(0),
                        ExprData::Op(op @ (O::Sin | O::Cos | O::Exp)) => {
                            let arg = x(0).clamp(-S, S);
                            let mut term = S;
                            let mut sum = sign(op, 0) * S;
                            for k in 1..=TAIL {
                                term = term * arg / (S * i128::from(k));
                                sum += sign(op, k) * term;
                            }
                            sum
                        }
                        _ => panic!("uncertified sample node {n:?}"),
                    }
                }
                let grid = S >> super::FRAC;
                let code = (work[self.function.root()] + grid / 2).div_euclid(grid);
                assert!(
                    code.abs() <= 9 * i128::from(super::ONE),
                    "sample generator exceeded certified magnitude"
                );
                code as f32
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Range {
    lo: i128,
    hi: i128,
    err: i128,
}
impl Range {
    fn mag(self) -> i128 {
        self.lo.abs().max(self.hi.abs())
    }
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            ..self
        }
    }
    fn binary(self, op: O, b: Self) -> Self {
        if op == O::Mul {
            let p = [
                self.lo * b.lo,
                self.lo * b.hi,
                self.hi * b.lo,
                self.hi * b.hi,
            ];
            return Self {
                lo: *p.iter().min().unwrap(),
                hi: *p.iter().max().unwrap(),
                err: self.mag() * b.err + b.mag() * self.err + (self.err * b.err + S - 1) / S + 1,
            };
        }
        let y = if op == O::Sub { b.neg() } else { b };
        Self {
            lo: self.lo + y.lo,
            hi: self.hi + y.hi,
            err: self.err + b.err,
        }
    }
    fn unary(self, op: O) -> Option<Self> {
        if op == O::Neg {
            return Some(self.neg());
        }
        if self.mag() > 1 {
            return None;
        }
        let (lo, hi, m) = match op {
            O::Sin => (self.lo.min(0), self.hi.max(0), 1),
            O::Cos => (0, 1, 1),
            O::Exp => (0, if self.hi <= 0 { 1 } else { 3 }, 3),
            _ => return None,
        };
        // Recurrence error in each term <= 2 units by induction,
        // plus the Taylor remainder on [-1,1]. Clipping the input
        // to its proved interval cannot increase its absolute error.
        let den = factorial(TAIL + 1);
        let err = m * self.err + 2 * i128::from(TAIL) + (3 * S + den - 1) / den;
        Some(Self { lo, hi, err })
    }
}

// One topological sweep for all three roots. A common subexpression
// receives one range, even if it appears in multiple derivatives.
fn analyze(a: &ExprArena, roots: [ExprId; 3]) -> Option<[Range; 3]> {
    let mut live = a.dag().side_table(false);
    for root in roots {
        for n in a.at(root).descendants() {
            live[n] = true;
        }
    }
    let mut ranges = a.dag().side_table(None::<Range>);
    for n in a.dag().iter().filter(|n| live[*n]) {
        let kid = |i: usize| ranges[n.kids()[i]].expect("unproved child in transfer DAG");
        let v = match *n {
            ExprData::Var(0) => Range {
                lo: 0,
                hi: 1,
                err: 1,
            },
            ExprData::Const(Lit::Real(v)) => {
                let t = literal(v)?;
                Range {
                    lo: t.div_euclid(S),
                    hi: -(-t).div_euclid(S),
                    err: 0,
                }
            }
            ExprData::Op(op @ (O::Neg | O::Sin | O::Cos | O::Exp)) => kid(0).unary(op)?,
            ExprData::Op(op @ (O::Add | O::Sub | O::Mul)) => kid(0).binary(op, kid(1)),
            _ => return None,
        };
        if v.mag() > LIMIT || v.err > S >> (super::ADDRESS + 1) {
            return None;
        }
        ranges[n] = Some(v);
    }
    Some(roots.map(|id| ranges[a.at(id)].expect("missing transfer root")))
}

pub(super) fn derive(
    src: &ExprArena,
    root: ExprId,
    cache: &mut super::Derivatives,
) -> Option<(ExprId, Recipe, Bounds)> {
    let mut pending = vec![root];
    let mut seen = std::collections::BTreeSet::new();
    let mut arg = None;
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let n = src.at(id);
        match *n {
            ExprData::Op(O::Min) if super::unit_clamp(n) => {
                if arg.replace(id).is_some_and(|old| old != id) {
                    return None;
                }
            }
            ExprData::Const(Lit::Real(_)) => {}
            ExprData::Op(O::Neg | O::Sin | O::Cos | O::Exp | O::Add | O::Mul | O::Sub) => {
                pending.extend(n.children().map(|c| src.id_of(c)));
            }
            _ => return None,
        }
    }
    let arg = arg?;
    let mut a = ExprArena::new();
    let t = a.push_var(0);
    let h = a.splice_replacing(src, root, &[(arg, t)]);
    let recipe: Recipe = a.term(h).canonical().key.into();
    if let Some(proof) = cache.smooth.get(&recipe) {
        return Some((arg, recipe, proof.bounds));
    }
    let first = derivative(&mut a, h);
    let second = derivative(&mut a, first);
    let [value, slope, curvature] = analyze(&a, [h, first, second])?;
    if value.mag() > 8 {
        return None;
    }
    let bounds = Bounds {
        twice_slope: 2 * slope.mag() as u64,
        curvature: curvature.mag() as u64,
        generator: 1,
        packable: value.mag() <= 1,
    };
    let function = crate::ir::Kernel::from_parts(a, h);
    cache
        .smooth
        .insert(recipe.clone(), Proof { function, bounds });
    Some((arg, recipe, bounds))
}

// A proper arithmetic sub-DAG can itself supply a coordinate. Walk
// through the unique varying child (including repeated uses) until the
// first arithmetic producer. Stop at a fork: replacing just one input
// there would leave an unaccounted independent path to the axis.
impl super::Derivatives {
    pub(super) fn coordinate(
        &mut self,
        dst: &mut ExprArena,
        original: &super::Transfer,
        contract: &crate::ir::requirement::Precision,
    ) -> Option<super::Transfer> {
        let super::Source::Smooth(recipe) = &original.source else {
            return None;
        };
        let arg = original.arg;
        let mut a = ExprArena::new();
        let root = a.splice_term(self.smooth[recipe].function.term());
        let mut varies = a.dag().side_table(false);
        for n in a.dag().iter() {
            let v = matches!(*n, ExprData::Var(0)) || n.children().any(|c| varies[c]);
            varies[n] = v;
        }
        let mut n = a.at(root);
        loop {
            let mut live = n.children().filter(|c| varies[*c]);
            let child = live.next()?;
            if live.any(|other| a.id_of(other) != a.id_of(child)) {
                return None;
            }
            n = child;
            if matches!(n.kind(), O::Mul | O::Add | O::Sub) {
                break;
            }
        }
        let cut = a.id_of(n);
        let range = analyze(&a, [cut; 3])?[0];
        if range.lo < 0 || range.hi > 1 {
            return None;
        }
        let mut local = ExprArena::new();
        let x = local.push_var(0);
        let zero = local.push_const(0.);
        let one = local.push_const(1.);
        let floor = local.push_binary(O::Max, x, zero);
        let unit = local.push_binary(O::Min, floor, one);
        let axis = a.push_var(0);
        let producer = local.splice_replacing(&a, cut, &[(axis, unit)]);
        let request = crate::ir::requirement::Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: contract.abs_error,
        };
        // Reuse the existing direct arithmetic proof and its rounding barriers.
        let address = crate::search::representation::native(&local, producer, &request)?;
        let outer = local.splice_replacing(&a, root, &[(cut, unit)]);
        let (_, key, mut bounds) = derive(&local, outer, self)?;
        let (num, den) = address.error;
        let propagated = (u128::from(bounds.twice_slope) * u128::from(num) * (1 << super::ADDRESS))
            .div_ceil(u128::from(den));
        bounds.generator = bounds
            .generator
            .checked_add(u64::try_from(propagated).ok()?)?;
        // The address error is propagated in Q21. A loose input contract
        // must still fit the largest denominator used by either certificate.
        let max_den = 8 * u64::from(super::MAX_INTERVALS).pow(2);
        let fixed = (2 << super::ADDRESS) / super::ONE;
        bounds
            .generator
            .checked_add(bounds.twice_slope + fixed)?
            .checked_mul(max_den)?
            .checked_add(bounds.curvature.max(bounds.twice_slope) * (2 << super::ADDRESS))?;
        let mapped = dst.splice_replacing(&address.arena, address.root, &[(unit, arg)]);
        let zero = dst.push_const(0.);
        let one = dst.push_const(1.);
        let mapped = dst.push_binary(O::Max, mapped, zero);
        let mapped = dst.push_binary(O::Min, mapped, one);
        Some(super::Transfer {
            arg: mapped,
            source: super::Source::Smooth(key),
            bounds,
        })
    }
}
