//! Representation selection for bounded scalar entries. All proofs are over
//! the declared domains, never a particular invocation's defaults.
//! Magnitudes count units of 2^-frac. Errors count half-units to price rounding.
use pixelflow_ir::{
    Bound, ExprArena, ExprData, ExprId, Lit, Node, OpKind as O,
    requirement::{Domain, Requirement},
};
use std::collections::BTreeMap;

type Term<'a> = Node<'a, ExprData>;
type Result<T> = std::result::Result<T, &'static str>;

/// Representation at the numeric result, before conversion to the field ABI.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Encoding {
    /// A directly representable leaf or one checked scalar instruction.
    Binary32,
    /// A signed word with a binary point.
    Fixed {
        /// Bits below the binary point (zero for integers).
        fractional_bits: u32,
    },
}

/// The selected implementation uses the original declaration order.
pub struct Selection {
    /// Lowered program in machine operations.
    pub arena: ExprArena,
    /// Output converted back to the field ABI.
    pub root: ExprId,
    /// Implementation selected by the search.
    pub encoding: Encoding,
    /// Certified absolute error, numerator and denominator.
    pub error: (u64, u64),
}

#[derive(Clone, Copy)]
struct Encoded {
    id: ExprId,
    mag: u64,
    err: u64,
    frac: u32,
}

fn fits(x: u64) -> Result<u64> {
    if x <= i32::MAX as u64 {
        Ok(x)
    } else {
        Err("signed word range exceeded")
    }
}
impl Encoded {
    fn align(self, a: &mut ExprArena, frac: u32) -> Result<Self> {
        if frac == self.frac {
            return Ok(self);
        }
        let scale = 1u64 << (frac - self.frac);
        let mag = fits(self.mag * scale)?;
        let k = a.push_lit(Lit::Int(scale as i32));
        Ok(Self {
            id: a.push_binary(O::IMul, self.id, k),
            mag,
            err: self.err.checked_mul(scale).ok_or("error bound overflow")?,
            frac,
        })
    }
    fn combine(self, rhs: Self, op: O, a: &mut ExprArena) -> Result<Self> {
        if op == O::Mul {
            let frac = self.frac + rhs.frac;
            if frac > 30 {
                return Err("fixed-point product needs more than 30 fractional bits");
            }
            // ab-AB = a(b-B) + B(a-A). Magnitudes bound both exact and encoded values.
            let mag = fits(self.mag * rhs.mag)?;
            let err = self
                .mag
                .checked_mul(rhs.err)
                .and_then(|x| x.checked_add(rhs.mag.checked_mul(self.err)?))
                .ok_or("error bound overflow")?;
            return Ok(Self {
                id: a.push_binary(O::IMul, self.id, rhs.id),
                mag,
                err,
                frac,
            });
        }
        let frac = self.frac.max(rhs.frac);
        let x = self.align(a, frac)?;
        let y = rhs.align(a, frac)?;
        let (int, mag, err) = match op {
            O::Add | O::Sub => (
                if op == O::Add { O::IAdd } else { O::ISub },
                fits(x.mag + y.mag)?,
                x.err.checked_add(y.err).ok_or("error bound overflow")?,
            ),
            O::Max | O::Min => (
                if op == O::Max { O::IMax } else { O::IMin },
                x.mag.max(y.mag),
                x.err.max(y.err),
            ),
            _ => return Err("no certified representation for this operation"),
        };
        Ok(Self {
            id: a.push_binary(int, x.id, y.id),
            mag,
            err,
            frac,
        })
    }
}

fn endpoint(bound: Bound<Term<'_>>, req: &Requirement) -> Result<[u32; 2]> {
    match bound {
        Bound::Lit(n) => Ok([n as u32; 2]),
        Bound::Value(n) => {
            let ExprData::Uniform(slot) = *n else {
                return Err("range requires a literal or a direct schedule count");
            };
            let i = slot.0 as usize;
            if i >= req.scheduled {
                return Err(
                    "frame argument arrives too late for a range bound; move it to the outer group",
                );
            }
            match req.inputs[i] {
                Domain::Count(range) => Ok(range),
                _ => Err("expected a schedule count"),
            }
        }
    }
}

fn range(n: Term<'_>, req: &Requirement) -> Result<(u32, u32)> {
    let ExprData::Reduce(h) = *n else {
        unreachable!()
    };
    let (lo, hi) = h.attach(n.children().skip(1));
    let low = endpoint(lo, req)?[0];
    let high = endpoint(hi, req)?[1];
    Ok((high.saturating_sub(low), high.saturating_sub(1)))
}

// Only a direct clamp of a lattice coordinate establishes a finite interval.
fn bounded_axis(n: Term<'_>) -> Option<f32> {
    if n.kind() != O::Min {
        return None;
    }
    let lo = n.kids()[0];
    if lo.kind() != O::Max || !matches!(*lo.kids()[0], ExprData::Var(0 | 1)) {
        return None;
    }
    let (ExprData::Const(Lit::Real(l)), ExprData::Const(Lit::Real(h))) =
        (lo.kids()[1].get(), n.kids()[1].get())
    else {
        return None;
    };
    (l.is_finite() && h.is_finite() && l <= h).then(|| l.abs().max(h.abs()))
}

#[derive(Clone, Copy)]
enum Quantize {
    Integral,
    Truncate(u32),
    Nearest(u32),
}
/// A real value whose magnitude is at most `limit`.
struct Bounded {
    id: ExprId,
    limit: f32,
}

fn encode(a: &mut ExprArena, value: Bounded, mode: Quantize) -> Result<Encoded> {
    let (frac, err) = match mode {
        Quantize::Integral => (0, 0),
        Quantize::Truncate(p) => (p, 2),
        Quantize::Nearest(p) => (p, 1),
    };
    let scale = (1u32 << frac) as f32;
    let mag = fits((f64::from(value.limit) * f64::from(scale)).ceil() as u64)?;
    let scaled = if frac == 0 {
        value.id
    } else {
        let k = a.push_const(scale);
        a.push_binary(O::Mul, value.id, k)
    };
    let units = match mode {
        Quantize::Nearest(_) => a.push_unary(O::Round, scaled),
        _ => scaled,
    };
    Ok(Encoded {
        id: a.push_unary(O::TruncToInt, units),
        mag,
        err,
        frac,
    })
}

/// A term in the arena that holds it.
#[derive(Clone, Copy)]
struct Source<'a> {
    arena: &'a ExprArena,
    root: ExprId,
}

/// One way to represent a program's numbers.
struct Trial {
    /// Of the inputs that are not integers.
    precision: Quantize,
    /// The largest index any of its folds reaches.
    index_max: u32,
}

fn candidate(source: Source<'_>, req: &Requirement, trial: Trial) -> Result<Selection> {
    let Source { arena: src, root } = source;
    let Trial {
        precision,
        index_max,
    } = trial;
    let mut a = ExprArena::new();
    for &u in src.uniforms() {
        a.declare_uniform(u);
    }
    let mut terms = BTreeMap::new();
    let mut live = src.dag().side_table(false);
    let mut stack = vec![src.at(root)];
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut live[n], true) || bounded_axis(n).is_some() {
            continue;
        }
        stack.extend(n.children());
    }
    for n in src.dag().iter().filter(|n| live[*n]) {
        let term = |i: usize| -> Encoded { terms[&src.id_of(n.kids()[i])] };
        let x = match *n {
            ExprData::Uniform(u) => {
                let raw = a.push_uniform(u);
                match req.inputs[u.0 as usize] {
                    Domain::Count([_, hi]) => encode(
                        &mut a,
                        Bounded {
                            id: raw,
                            limit: hi as f32,
                        },
                        Quantize::Integral,
                    )?,
                    Domain::Real([l, h]) => encode(
                        &mut a,
                        Bounded {
                            id: raw,
                            limit: l.abs().max(h.abs()),
                        },
                        precision,
                    )?,
                }
            }
            ExprData::Var(0 | 1) => {
                return Err("unbounded coordinate; clamp X or Y to a finite interval");
            }
            ExprData::Var(axis) => {
                let raw = a.push_var(axis);
                encode(
                    &mut a,
                    Bounded {
                        id: raw,
                        limit: index_max as f32,
                    },
                    Quantize::Integral,
                )?
            }
            ExprData::Const(Lit::Real(v)) => {
                let frac = (0..=30)
                    .find(|p| (v * (1u32 << p) as f32).fract() == 0.)
                    .ok_or("literal needs more than 30 fractional bits")?;
                let scaled = f64::from(v) * f64::from(1u32 << frac);
                let mag = fits(scaled.abs() as u64)?;
                Encoded {
                    id: a.push_lit(Lit::Int(scaled as i32)),
                    mag,
                    err: 0,
                    frac,
                }
            }
            ExprData::Op(O::Neg) => {
                let x = term(0);
                let zero = a.push_lit(Lit::Int(0));
                Encoded {
                    id: a.push_binary(O::ISub, zero, x.id),
                    ..x
                }
            }
            ExprData::Op(op @ (O::Add | O::Sub | O::Mul | O::Min | O::Max)) => {
                if let Some(limit) = bounded_axis(n) {
                    let raw = a.splice(src, src.id_of(n));
                    encode(&mut a, Bounded { id: raw, limit }, precision)?
                } else {
                    term(0).combine(term(1), op, &mut a)?
                }
            }
            ExprData::Reduce(h) => {
                let fold = h
                    .fold()
                    .integer_sum()
                    .ok_or("only sums have a certified reduction")?;
                let trips = u64::from(range(n, req)?.0);
                let body = term(0);
                let mag = fits(body.mag * trips)?;
                let (lo, hi) = h.attach(
                    n.children()
                        .skip(1)
                        .map(|node| a.splice(src, src.id_of(node))),
                );
                let id = if h.known_range().is_some() {
                    a.push_reduce(fold, lo, hi, body.id)
                } else {
                    // A dynamic fold's real accumulator holds integer units exactly
                    // only when every partial sum is in the consecutive range.
                    if mag > 1 << 24 || body.mag > 1 << 24 {
                        return Err("dynamic sum exceeds the exact accumulator range");
                    }
                    let units = a.push_unary(O::IntToFloat, body.id);
                    let total = a.push_reduce(h.fold(), lo, hi, units);
                    a.push_unary(O::TruncToInt, total)
                };
                Encoded {
                    id,
                    mag,
                    err: body.err.checked_mul(trips).ok_or("error bound overflow")?,
                    frac: body.frac,
                }
            }
            _ => return Err("unsupported operation in precision-constrained expression"),
        };
        terms.insert(src.id_of(n), x);
    }
    let x = terms[&root];
    // Integer -> binary32 is exact through 2^24. Above it, charge a full ulp.
    let conversion = if x.mag <= 1 << 24 {
        0
    } else {
        1u64 << (x.mag.ilog2() - 23)
    };
    let err = x
        .err
        .checked_add(2 * conversion)
        .ok_or("error bound overflow")?;
    let (num, den) = req.abs_error;
    if u128::from(err) * u128::from(den.get()) > u128::from(num) << (x.frac + 1) {
        return Err("absolute error bound exceeded");
    }
    let mut root = a.push_unary(O::IntToFloat, x.id);
    if x.frac != 0 {
        let k = a.push_const(1.0 / (1u32 << x.frac) as f32);
        root = a.push_binary(O::Mul, root, k);
    }
    Ok(Selection {
        arena: a,
        root,
        encoding: Encoding::Fixed {
            fractional_bits: x.frac,
        },
        error: (err, 1u64 << (x.frac + 1)),
    })
}

// Direct arithmetic is safe here because there is no chain to reassociate.
// Bound one rounding by a full ulp, using at least unit magnitude for tiny values.
fn native(src: &ExprArena, root: ExprId, req: &Requirement) -> Option<Selection> {
    let leaf = |n: Term<'_>| match *n {
        ExprData::Uniform(u) => Some(match req.inputs[u.0 as usize] {
            Domain::Real([l, h]) => (l.abs().max(h.abs()), false),
            Domain::Count([_, h]) => (h as f32, true),
        }),
        ExprData::Const(Lit::Real(x)) if x.is_finite() => Some((x.abs(), x.fract() == 0.)),
        _ => None,
    };
    let n = src.at(root);
    let mag = if leaf(n).is_some() || bounded_axis(n).is_some() {
        0
    } else if n.child_count() == 2 {
        let (l, li) = leaf(n.kids()[0])?;
        let (r, ri) = leaf(n.kids()[1])?;
        if l.max(r) > 16_777_216. {
            return None;
        }
        let (x, y) = (l.ceil() as u64, r.ceil() as u64);
        let bound = match n.kind() {
            O::Add | O::Sub => x + y,
            O::Mul => x * y,
            O::Min | O::Max => 0,
            _ => return None,
        };
        if li && ri && bound <= 1 << 24 {
            0
        } else {
            bound
        }
    } else {
        return None;
    };
    let (num, den) = req.abs_error;
    if u128::from(mag) * u128::from(den.get()) > u128::from(num) << 23 {
        return None;
    }
    Some(Selection {
        arena: src.clone(),
        root,
        encoding: Encoding::Binary32,
        error: (mag, 1 << 23),
    })
}

/// Find a legal scalar representation before emitting any executable code.
/// Default prices count distinct reachable operations. Ties retain the first legal candidate.
///
/// # Errors
/// Refuse unsupported domains and arithmetic when no candidate certifies the result.
pub fn select(src: &ExprArena, root: ExprId, req: &Requirement) -> Result<Selection> {
    select_with(src, root, req, O::default_cost)
}

/// Apply target operation prices only after proving the numerical contract.
/// Equal prices retain the first candidate. The target cannot relax the bound.
///
/// # Errors
/// As for [`select`]. A malformed interval or an incompatible slot layout
/// is refused before considering any candidate.
pub fn select_with(
    src: &ExprArena,
    root: ExprId,
    req: &Requirement,
    price_of: impl Fn(O) -> usize,
) -> Result<Selection> {
    let price = |c: &Selection| {
        c.arena
            .at(c.root)
            .descendants()
            .map(|n| price_of(n.kind()) as u128)
            .sum::<u128>()
    };
    for d in &req.inputs {
        let valid = match *d {
            Domain::Count([l, h]) => l <= h && u64::from(h) <= pixelflow_ir::Fold::EXACT_BOUND,
            Domain::Real([l, h]) => l.is_finite() && h.is_finite() && l <= h,
        };
        if !valid {
            return Err("invalid input domain");
        }
    }
    if req.inputs.len() != src.uniforms().len() || req.scheduled > req.inputs.len() {
        return Err("contract and argument layout disagree");
    }
    let mut index_max = 0;
    for n in src.at(root).descendants().filter(|n| n.kind() == O::Reduce) {
        index_max = index_max.max(range(n, req)?.1);
    }
    let mut best = native(src, root, req).map(|c| (price(&c), c));
    let mut failure = "no legal representation";
    let has_fractional_inputs = req.inputs.iter().any(|d| matches!(d, Domain::Real(_)))
        || src
            .at(root)
            .descendants()
            .any(|n| bounded_axis(n).is_some());
    let trials = if has_fractional_inputs { 50 } else { 1 };
    for mode in (0..=24)
        .flat_map(|p| [Quantize::Truncate(p), Quantize::Nearest(p)])
        .take(trials)
    {
        let trial = Trial {
            precision: mode,
            index_max,
        };
        match candidate(Source { arena: src, root }, req, trial) {
            Ok(c) => {
                let cost = price(&c);
                if best.as_ref().is_none_or(|(old, _)| cost < *old) {
                    best = Some((cost, c));
                }
            }
            Err(e) if matches!(mode, Quantize::Truncate(0)) => failure = e,
            Err(_) => {}
        }
    }
    best.map(|(_, c)| c).ok_or(failure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::arena::{UniformDecl, UniformIdentity};
    #[test]
    fn price_cannot_buy_an_illegal_implementation() {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let x = a.push_uniform(slot);
        let root = a.push_binary(O::Mul, x, x);
        let mut req = Requirement {
            inputs: vec![Domain::Real([0., 3.])],
            scheduled: 0,
            abs_error: (1, 255.try_into().unwrap()),
        };
        let add = a.push_binary(O::Add, x, x);
        let before = select(&a, add, &req).unwrap();
        assert_eq!(before.encoding, Encoding::Binary32);
        // Expensive floating multiplies penalize scaling too. Prefer word
        // arithmetic by making the direct addition expensive instead.
        let word = |op: O| {
            if op == O::Add {
                1000
            } else {
                op.default_cost()
            }
        };
        let after = select_with(&a, add, &req, word).unwrap();
        assert!(matches!(after.encoding, Encoding::Fixed { .. }));
        assert!(after.error.0 * 255 <= after.error.1);
        req.abs_error.0 = 0;
        assert!(select_with(&a, root, &req, word).is_err());
        req.inputs[0] = Domain::Count([0, 255]);
        let exact = select_with(&a, add, &req, word).unwrap();
        assert_eq!(exact.encoding, Encoding::Fixed { fractional_bits: 0 });
        assert_eq!(exact.error.0, 0);
    }
}
