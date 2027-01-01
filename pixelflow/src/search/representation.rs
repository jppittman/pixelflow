//! Representation selection for bounded scalar entries. All proofs are over
//! the declared domains, never a particular invocation's defaults.
//! Magnitudes count units of 2^-frac. Errors count half-units to price rounding.
use crate::ir::{
    Binder, Bound, ExprArena, ExprData, ExprId, KnownRange, Lit, Node, OpKind as O,
    dyadic::Dyadic,
    requirement::{Domain, PackedWidth, Requirement, Signedness},
};
use std::collections::BTreeMap;

mod indices;
mod joint;
mod projection;
pub(crate) mod transfer;
pub(crate) use indices::Exact;
pub use indices::IndexExpr;
pub(crate) use indices::MonoidRange;
pub use joint::JointKey;
pub(crate) use joint::Sort as JointSort;

type Term<'a> = Node<'a, ExprData>;
type Result<T> = std::result::Result<T, &'static str>;

pub use crate::ir::requirement::Encoding;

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
    /// Proven upper bound on the integer magnitude (in units of `2^-frac` for
    /// `Fixed`, or integer units for `Binary32`).
    pub max_magnitude: u64,
    /// Signedness of the proven output range.
    pub signedness: Signedness,
}

impl Selection {
    /// Narrowest packed integer encoding (`u1`, `u4`/`i4` nibble, `u8`/`i8`,
    /// `u16`/`i16`) certified by this selection when it is an exact integer
    /// (`Fixed { fractional_bits: 0 }`).
    #[must_use]
    pub const fn packed_encoding(&self) -> Option<Encoding> {
        if !matches!(self.encoding, Encoding::Fixed { fractional_bits: 0 }) {
            return None;
        }
        let width = match self.signedness {
            Signedness::Unsigned => {
                if self.max_magnitude <= 1 {
                    PackedWidth::Bits1
                } else if self.max_magnitude <= 15 {
                    PackedWidth::Bits4
                } else if self.max_magnitude <= 255 {
                    PackedWidth::Bits8
                } else if self.max_magnitude <= 65_535 {
                    PackedWidth::Bits16
                } else {
                    return None;
                }
            }
            Signedness::Signed => {
                if self.max_magnitude <= 7 {
                    PackedWidth::Bits4
                } else if self.max_magnitude <= 127 {
                    PackedWidth::Bits8
                } else if self.max_magnitude <= 32_767 {
                    PackedWidth::Bits16
                } else {
                    return None;
                }
            }
        };
        Some(Encoding::Packed {
            width,
            signedness: self.signedness,
        })
    }
}

#[derive(Clone, Copy)]
struct Encoded<T = ExprId> {
    id: T,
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
// The same fixed-point transfer functions can build IR or evaluate
// exact differences of a folded expression during schedule selection.
trait Arithmetic<T> {
    fn integer(&mut self, k: i32) -> T;
    fn apply(&mut self, op: O, x: T, y: T) -> Result<T>;
}
impl Arithmetic<ExprId> for ExprArena {
    fn integer(&mut self, k: i32) -> ExprId {
        self.push_lit(Lit::Int(k))
    }
    fn apply(&mut self, op: O, x: ExprId, y: ExprId) -> Result<ExprId> {
        Ok(self.push_binary(op, x, y))
    }
}
// Bound every partial sum, independently of the order chosen by extraction.
// As for an encoded term, magnitude counts units and error counts half-units.
struct SumBound {
    mag: u64,
    err: u64,
}

// Converting a word to a real is exact through 2^24. Beyond it charge
// one ulp in the largest binade the result can reach.
fn decoding_error(mag: u64, err: u64) -> Result<u64> {
    let conversion = if mag <= crate::ir::Fold::EXACT_BOUND {
        0
    } else {
        1u64 << (mag.ilog2() - 23)
    };
    err.checked_add(2 * conversion)
        .ok_or("error bound overflow")
}

fn decode(a: &mut ExprArena, word: ExprId, frac: u32) -> ExprId {
    let real = a.push_unary(O::IntToFloat, word);
    if frac == 0 {
        real
    } else {
        let scale = a.push_const(1.0 / (1u32 << frac) as f32);
        a.push_binary(O::Mul, real, scale)
    }
}

impl<T: Copy> Encoded<T> {
    fn sum_bound(self, trips: u64) -> Result<SumBound> {
        Ok(SumBound {
            mag: fits(
                self.mag
                    .checked_mul(trips)
                    .ok_or("sum magnitude overflow")?,
            )?,
            err: self.err.checked_mul(trips).ok_or("error bound overflow")?,
        })
    }

    fn literal(v: f32, a: &mut impl Arithmetic<T>) -> Result<Self> {
        let (units, frac) = Dyadic::from_f32(v)
            .ok_or("nonfinite fixed-point literal")?
            .to_fixed_i32()
            .ok_or("signed word range exceeded")?;
        if frac > 30 {
            return Err("literal needs more than 30 fractional bits");
        }
        let mag = fits(u64::from(units.unsigned_abs()))?;
        Ok(Self {
            id: a.integer(units),
            mag,
            err: 0,
            frac,
        })
    }
    fn align(self, a: &mut impl Arithmetic<T>, frac: u32) -> Result<Self> {
        if frac == self.frac {
            return Ok(self);
        }
        let scale = 1u64 << (frac - self.frac);
        let mag = fits(self.mag * scale)?;
        let k = a.integer(scale as i32);
        Ok(Self {
            id: a.apply(O::IMul, self.id, k)?,
            mag,
            err: self.err.checked_mul(scale).ok_or("error bound overflow")?,
            frac,
        })
    }
    fn combine(self, rhs: Self, op: O, a: &mut impl Arithmetic<T>) -> Result<Self> {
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
                id: a.apply(O::IMul, self.id, rhs.id)?,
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
            id: a.apply(int, x.id, y.id)?,
            mag,
            err,
            frac,
        })
    }
}

impl Encoded {
    // Keeping every product bit doubles the scale at each multiply.
    // Project a still-representable signed product onto a coarser grid.
    // Sar implements floor even for negatives. If the discarded remainder
    // is r, the old half-unit bound grows by 2r before changing units.
    fn project(self, frac: u32, a: &mut ExprArena) -> Result<Self> {
        if frac >= self.frac {
            return Ok(self);
        }
        let drop = self.frac - frac;
        let step = 1u64 << drop;
        let total = self
            .err
            .checked_add(2 * (step - 1))
            .ok_or("projection error overflow")?;
        let count = a.push_const(drop as f32);
        Ok(Self {
            id: a.push_binary(O::Sar, self.id, count),
            mag: self.mag.div_ceil(step),
            err: total.div_ceil(step),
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

fn range(n: Term<'_>, req: &Requirement) -> Result<KnownRange> {
    let ExprData::Fold(h) = *n else {
        unreachable!()
    };
    if let Some(range) = n.known_range() {
        return Ok(range);
    }
    let (lo, hi) = h.attach(n.children().skip(2));
    let low = endpoint(lo, req)?[0];
    let high = endpoint(hi, req)?[1];
    // Tighten the binder envelope with the declared schedule counts.
    let domain = h.index_domain();
    let lo = domain.range().start.max(u64::from(low));
    let hi = domain.range().end.min(u64::from(high));
    Ok(KnownRange::new(lo.min(hi)..hi, domain.stride()))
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
    /// Optional fractional width after products. Each trial has its own
    /// error certificate. Rounding never creates a graph equality.
    product_frac: Option<u32>,
    /// One bound per binder. Reused names get the union of their uses.
    index_max: [Option<u64>; Binder::COUNT],
}

fn candidate(source: Source<'_>, req: &Requirement, trial: Trial) -> Result<Selection> {
    let Source { arena: src, root } = source;
    let Trial {
        precision,
        product_frac,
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
        if let ExprData::Fold(h) = *n {
            let acc_var = h.fold().acc().var();
            let step = n.kids()[1];
            match (step.get(), &*step.kids()) {
                (ExprData::Op(O::Add), &[l, r]) if *l == ExprData::Var(acc_var) => {
                    stack.push(r);
                    stack.extend(n.children().skip(2));
                    continue;
                }
                (ExprData::Op(O::Add), &[l, r]) if *r == ExprData::Var(acc_var) => {
                    stack.push(l);
                    stack.extend(n.children().skip(2));
                    continue;
                }
                _ => {}
            }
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
                        limit: index_max
                            [Binder::from_var(axis).ok_or("invalid index")?.slot() as usize]
                            .ok_or("unbound index")? as f32,
                    },
                    Quantize::Integral,
                )?
            }
            ExprData::Const(Lit::Real(v)) => Encoded::literal(v, &mut a)?,
            ExprData::Op(op @ (O::Sin | O::Cos | O::Exp)) if src.uniforms().is_empty() => {
                transfer::symbolic::direct(&mut a, term(0), op)?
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
                    let value = term(0).combine(term(1), op, &mut a)?;
                    match (op, product_frac) {
                        (O::Mul, Some(frac)) => value.project(frac, &mut a)?,
                        _ => value,
                    }
                }
            }
            ExprData::Fold(h) => {
                let fold = h.fold();
                let init_node = n.kids()[0];
                let step_node = n.kids()[1];
                let acc_var = fold.acc().var();
                let is_zero = matches!(*init_node, ExprData::Const(Lit::Real(v)) if v == 0.0);
                let body_node = match (is_zero, step_node.get(), &*step_node.kids()) {
                    (true, ExprData::Op(O::Add), &[l, r]) if *l == ExprData::Var(acc_var) => r,
                    (true, ExprData::Op(O::Add), &[l, r]) if *r == ExprData::Var(acc_var) => l,
                    _ => return Err("only sums have a certified reduction"),
                };
                let trips = range(n, req)?.len();
                let body = terms[&src.id_of(body_node)];
                let SumBound { mag, err } = body.sum_bound(trips)?;
                let (lo, hi) = h.attach(
                    n.children()
                        .skip(2)
                        .map(|node| a.splice(src, src.id_of(node))),
                );
                let id = if h.known_range().is_some() {
                    let init_id = a.push_lit(Lit::Int(0));
                    let acc_id = a.push_var(acc_var);
                    let step_id = a.push_binary(O::IAdd, acc_id, body.id);
                    a.push_fold(fold, [lo, hi], [init_id, step_id])
                } else {
                    if mag > 1 << 24 || body.mag > 1 << 24 {
                        return Err("dynamic sum exceeds the exact accumulator range");
                    }
                    let units = a.push_unary(O::IntToFloat, body.id);
                    let init_id = a.push_lit(Lit::Real(0.0));
                    let acc_id = a.push_var(acc_var);
                    let step_id = a.push_binary(O::Add, acc_id, units);
                    let total = a.push_fold(fold, [lo, hi], [init_id, step_id]);
                    a.push_unary(O::TruncToInt, total)
                };
                Encoded {
                    id,
                    mag,
                    err,
                    frac: body.frac,
                }
            }
            _ => return Err("unsupported operation in precision-constrained expression"),
        };
        terms.insert(src.id_of(n), x);
    }
    let x = terms[&root];
    let err = decoding_error(x.mag, x.err)?;
    let (num, den) = req.abs_error;
    if u128::from(err) * u128::from(den.get()) > u128::from(num) << (x.frac + 1) {
        return Err("absolute error bound exceeded");
    }
    let all_unsigned = req.inputs.iter().all(|d| match *d {
        Domain::Count(_) => true,
        Domain::Real([lo, _]) => lo >= 0.0,
    }) && src.at(root).descendants().all(|n| match n.get() {
        ExprData::Op(O::Sub | O::Neg) => false,
        ExprData::Const(Lit::Real(v)) => *v >= 0.0,
        ExprData::Const(Lit::Int(v)) => *v >= 0,
        _ => true,
    });
    let root = decode(&mut a, x.id, x.frac);
    let signedness = if all_unsigned {
        Signedness::Unsigned
    } else {
        Signedness::Signed
    };
    Ok(Selection {
        arena: a,
        root,
        encoding: Encoding::Fixed {
            fractional_bits: x.frac,
        },
        error: (err, 1u64 << (x.frac + 1)),
        max_magnitude: x.mag,
        signedness,
    })
}

// An integral enclosure holds both the real and rounded values. Every
// endpoint through 2^24 is exactly representable, so monotone rounding
// cannot move a result outside that enclosure. Errors use units of 2^-23.
#[derive(Clone, Copy)]
struct Float {
    id: ExprId,
    mag: u64,
    err: u64,
    integral: bool,
}

fn native(src: &ExprArena, root: ExprId, req: &Requirement) -> Option<Selection> {
    let mut a = src.clone();
    let mut bounds = src.dag().side_table(None::<Float>);
    let mut live = src.dag().side_table(false);
    let mut stack = vec![src.at(root)];
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut live[n], true) || bounded_axis(n).is_some() {
            continue;
        }
        if let ExprData::Fold(h) = *n {
            let acc_var = h.fold().acc().var();
            let step = n.kids()[1];
            match (step.get(), &*step.kids()) {
                (ExprData::Op(O::Add), &[l, r]) if *l == ExprData::Var(acc_var) => {
                    stack.push(r);
                    stack.extend(n.children().skip(2));
                    continue;
                }
                (ExprData::Op(O::Add), &[l, r]) if *r == ExprData::Var(acc_var) => {
                    stack.push(l);
                    stack.extend(n.children().skip(2));
                    continue;
                }
                _ => {}
            }
        }
        stack.extend(n.children());
    }
    for n in src.dag().iter().filter(|n| live[*n]) {
        let leaf = |limit: f32, integral| Float {
            id: src.id_of(n),
            mag: limit.ceil() as u64,
            err: 0,
            integral,
        };
        let result = match *n {
            ExprData::Uniform(u) => match req.inputs[u.0 as usize] {
                Domain::Count([_, hi]) => leaf(hi as f32, true),
                Domain::Real([lo, hi]) => leaf(lo.abs().max(hi.abs()), false),
            },
            ExprData::Const(Lit::Real(v)) if v.is_finite() => leaf(v.abs(), v.fract() == 0.),
            _ if bounded_axis(n).is_some() => leaf(bounded_axis(n)?, false),
            ExprData::Op(op @ (O::Add | O::Sub | O::Mul | O::Min | O::Max)) => {
                let [l, r] = *n.kids() else { return None };
                let (x, y) = (bounds[l]?, bounds[r]?);
                let integral = x.integral && y.integral;
                // For a product use |x'| |y'-y| + |y| |x'-x|, where
                // each magnitude already includes the rounded operand.
                let (mag, inherited) = match op {
                    O::Mul => (
                        x.mag.checked_mul(y.mag)?,
                        x.mag
                            .checked_mul(y.err)?
                            .checked_add(y.mag.checked_mul(x.err)?)?,
                    ),
                    O::Add | O::Sub => (x.mag.checked_add(y.mag)?, x.err.checked_add(y.err)?),
                    O::Min | O::Max => (x.mag.max(y.mag), x.err.max(y.err)),
                    _ => unreachable!(),
                };
                if mag > 1 << 24 {
                    return None;
                }
                let round = if integral || matches!(op, O::Min | O::Max) {
                    0
                } else {
                    mag.max(1)
                };
                let raw = a.push_binary(op, x.id, y.id);
                // Observe the bits at each rounding boundary. The emitter
                // erases both reinterpretations, and the algebra cannot
                // reassociate an operation through its integer observation.
                let bits = a.push_unary(O::Bits, raw);
                let id = a.push_unary(O::Float, bits);
                Float {
                    id,
                    mag,
                    err: inherited.checked_add(round)?,
                    integral,
                }
            }
            _ => return None,
        };
        bounds[n] = Some(result);
    }
    let result = bounds[src.at(root)]?;
    let (num, den) = req.abs_error;
    if u128::from(result.err) * u128::from(den.get()) > u128::from(num) << 23 {
        return None;
    }
    Some(Selection {
        arena: a,
        root: result.id,
        encoding: Encoding::Binary32,
        error: (result.err, 1 << 23),
        max_magnitude: result.mag,
        signedness: Signedness::Signed,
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
    let price = |a: &ExprArena, root| {
        a.at(root)
            .descendants()
            .map(|n| price_of(n.kind()) as u128)
            .sum::<u128>()
    };
    Ok(candidates(src, root, req)?
        .into_iter()
        .min_by_key(|c| price(&c.arena, c.root))
        .expect("missing certified representation"))
}

/// Build an obligation without making a machine-dependent decision.
/// Identical terms have one edge even if several trials discovered them.
///
/// # Errors
/// Propagates invalid domains and unsatisfied precision requirements.
pub fn defer(src: &ExprArena, root: ExprId, req: &Requirement) -> Result<(ExprArena, ExprId)> {
    use crate::ir::requirement::{Certificate, Precision};
    let mut arena = ExprArena::new();
    for &u in src.uniforms() {
        arena.declare_uniform(u);
    }
    let mut kids = vec![arena.splice_term(src.term(root))];
    let mut alternatives = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for c in candidates(src, root, req)? {
        let id = arena.splice_term(c.arena.term(c.root));
        if seen.insert(id) {
            kids.push(id);
            alternatives.push(Certificate {
                encoding: c.encoding,
                error: c.error,
            });
        }
    }
    let proof = Precision {
        output: req.output.map(Into::into),
        inputs: req.inputs.iter().copied().map(Into::into).collect(),
        scheduled: req.scheduled,
        abs_error: req.abs_error,
        alternatives,
    };
    let result = arena.push_precision(proof.into(), &kids);
    Ok((arena, result))
}

/// Bound the mathematical source independently of any candidate's encoding.
/// Unsupported operations cannot certify a narrower result.
fn output_enclosure(
    src: &ExprArena,
    root: ExprId,
    req: &Requirement,
) -> crate::search::egraph::enclosure::Enclosure {
    use crate::search::egraph::enclosure::Enclosure as E;
    let mut facts = src.dag().side_table(E::ALL);
    for n in src.dag().iter() {
        facts[n] = match (n.get(), &*n.kids()) {
            (ExprData::Uniform(slot), _) => match req.inputs[slot.0 as usize] {
                Domain::Count([lo, hi]) => E::integer(lo.into(), hi.into()),
                Domain::Real(pair) => E::bounded(pair.map(f64::from), 0.),
            },
            (ExprData::Const(Lit::Real(v)), _) => E::exact(*v),
            (ExprData::Op(O::Add), &[a, b]) => facts[a] + facts[b],
            (ExprData::Op(O::Sub), &[a, b]) => facts[a] - facts[b],
            (ExprData::Op(O::Mul), &[a, b]) => facts[a] * facts[b],
            (ExprData::Op(O::Min), &[a, b]) => facts[a].min(facts[b]),
            (ExprData::Op(O::Max), &[a, b]) => facts[a].max(facts[b]),
            (ExprData::Op(O::If), &[_, a, b]) => facts[a].hull(facts[b]),
            _ => E::ALL,
        };
    }
    facts[src.at(root)]
}

fn satisfies_output(
    source: crate::search::egraph::enclosure::Enclosure,
    output: Domain,
    error: (u64, u64),
) -> bool {
    if !source.is_finite_ordered() {
        return false;
    }
    let (p, q) = error;
    match output {
        Domain::Count([lo, hi]) => {
            source.integral
                && p == 0
                && source.lower() >= f64::from(lo)
                && source.upper() <= f64::from(hi)
        }
        Domain::Real([lo, hi]) => {
            let margin = if p == 0 {
                0.
            } else {
                ((p as f64).next_up() / (q as f64).next_down()).next_up()
            };
            let bounds = crate::search::egraph::enclosure::Enclosure::bounded(
                [source.lower(), source.upper()],
                margin,
            );
            bounds.lower() >= f64::from(lo) && bounds.upper() <= f64::from(hi)
        }
    }
}

fn candidates(src: &ExprArena, root: ExprId, req: &Requirement) -> Result<Vec<Selection>> {
    let valid = |d: &Domain| match *d {
        Domain::Count([l, h]) => l <= h && u64::from(h) <= crate::ir::Fold::EXACT_BOUND,
        Domain::Real([l, h]) => l.is_finite() && h.is_finite() && l <= h,
    };
    if !req.inputs.iter().all(valid) {
        return Err("invalid input domain");
    }
    if req.output.as_ref().is_some_and(|d| !valid(d)) {
        return Err("invalid output domain");
    }
    if req.inputs.len() != src.uniforms().len() || req.scheduled > req.inputs.len() {
        return Err("contract and argument layout disagree");
    }
    // An index can be shared by a fold and a sibling outside that fold.
    // Check scope before collecting the union of bounds by binder slot.
    if src.at(root).free_index().is_some() {
        return Err("unbound index");
    }
    let mut index_max = [None; Binder::COUNT];
    for n in src.at(root).descendants().filter(|n| n.kind() == O::Reduce) {
        let ExprData::Fold(h) = *n else {
            unreachable!()
        };
        let slot = &mut index_max[h.fold().binder().slot() as usize];
        let last = crate::ir::fold::IndexDomain::from(range(n, req)?)
            .bounds()
            .map_or(0, |[_, i]| i);
        *slot = Some(slot.unwrap_or(0).max(last));
    }
    let mut legal: Vec<_> = native(src, root, req)
        .into_iter()
        .chain(transfer::guarded_power(src, root, req))
        .chain(packed_projection_candidate(src, root, req))
        .collect();
    let mut failure = None;
    let has_fractional_inputs = req.inputs.iter().any(|d| matches!(d, Domain::Real(_)))
        || src
            .at(root)
            .descendants()
            .any(|n| bounded_axis(n).is_some());
    let project_products = has_fractional_inputs
        && src
            .at(root)
            .descendants()
            .any(|n| matches!(n.kind(), O::Mul | O::Sin | O::Cos | O::Exp));
    let modes = (0..=24)
        .flat_map(|p| [Quantize::Truncate(p), Quantize::Nearest(p)])
        .take(if has_fractional_inputs { 50 } else { 1 });
    // Visit full-precision trials first so existing equal-price choices stand.
    let full = modes.clone().map(|m| (m, None));
    let projected = modes.filter(|_| project_products).map(|m| {
        let p = match m {
            Quantize::Truncate(p) | Quantize::Nearest(p) => p,
            Quantize::Integral => unreachable!(),
        };
        (m, Some(p))
    });
    for (mode, product_frac) in full.chain(projected) {
        let trial = Trial {
            precision: mode,
            product_frac,
            index_max,
        };
        match candidate(Source { arena: src, root }, req, trial) {
            Ok(mut c) => {
                let routed = projection::alternative(&mut c.arena, c.root);
                if routed != c.root {
                    legal.push(Selection {
                        arena: c.arena.clone(),
                        root: c.root,
                        encoding: c.encoding,
                        error: c.error,
                        max_magnitude: c.max_magnitude,
                        signedness: c.signedness,
                    });
                    c.root = routed;
                }
                legal.push(c);
            }
            Err(reason) => {
                // Rejection is local to this candidate. Preserve the first
                // diagnostic if the entire set of representations is illegal.
                failure.get_or_insert(reason);
            }
        }
    }
    if let Some(output) = req.output {
        let source = output_enclosure(src, root, req);
        legal.retain(|c| satisfies_output(source, output, c.error));
        if legal.is_empty() {
            return Err("cannot prove the declared result refinement");
        }
    }
    if legal.is_empty() {
        Err(failure.expect("empty representation search"))
    } else {
        Ok(legal)
    }
}

/// One basis term of a [`crate::search::egraph::decomposition::Projection`] handed to
/// lower-level representation selection: the basis expression, its proven
/// [`crate::search::egraph::enclosure::Enclosure`], and its projection weight.
#[derive(Clone)]
pub(crate) struct ProjectionTerm {
    pub(crate) kernel: crate::ir::Kernel,
    pub(crate) enclosure: crate::search::egraph::enclosure::Enclosure,
    pub(crate) weight: f64,
}

/// Convert an exact integer `f32` to `i128` without floating-point rounding.
/// Returns `None` for non-finite, fractional, or out-of-`i128` values.
fn exact_f32_to_i128(v: f32) -> Option<i128> {
    if !v.is_finite() {
        return None;
    }
    if v == 0.0 {
        return Some(0);
    }
    let bits = v.to_bits();
    let sign = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = (bits & 0x007F_FFFF) | 0x0080_0000;
    if exp < 0 {
        return None;
    }
    let shift = exp - 23;
    let mag: i128 = if shift >= 0 {
        let s = u32::try_from(shift).ok()?;
        if s >= 103 {
            // `mantissa << s` could exceed signed i128::MAX.
            return None;
        }
        i128::from(mantissa) << s
    } else {
        let r = u32::try_from(-shift).ok()?;
        if r > 23 || (mantissa & ((1u32 << r) - 1)) != 0 {
            return None;
        }
        i128::from(mantissa >> r)
    };
    Some(if sign { -mag } else { mag })
}

/// Linear-time reverse-topological DAG accumulator for `bias + Σ w_i * uniform_i`.
/// Visits each reachable DAG node at most once (`O(N)` even on deeply shared DAGs),
/// using exact checked `i128` scale propagation.
fn collect_linear_dag(
    src: &ExprArena,
    root: ExprId,
) -> Option<(BTreeMap<usize, i128>, i128, usize)> {
    let dag = src.dag();
    let mut scale = dag.side_table(0i128);
    let mut active = dag.side_table(false);
    let root_node = src.at(root);
    scale[root_node] = 1;
    active[root_node] = true;

    let mut terms: BTreeMap<usize, i128> = BTreeMap::new();
    let mut bias: i128 = 0;
    let mut visited: usize = 0;

    for n in dag.iter().rev() {
        if !active[n] {
            continue;
        }
        visited += 1;
        let s = scale[n];
        match *n.get() {
            ExprData::Const(Lit::Real(v)) => {
                let iv = exact_f32_to_i128(v)?;
                let term = s.checked_mul(iv)?;
                bias = bias.checked_add(term)?;
            }
            ExprData::Uniform(slot) => {
                let entry = terms.entry(slot.0 as usize).or_insert(0);
                *entry = entry.checked_add(s)?;
            }
            ExprData::Op(O::Add) => {
                let mut kids = n.children();
                let (Some(a), Some(b), None) = (kids.next(), kids.next(), kids.next()) else {
                    return None;
                };
                scale[a] = scale[a].checked_add(s)?;
                active[a] = true;
                scale[b] = scale[b].checked_add(s)?;
                active[b] = true;
            }
            ExprData::Op(O::Sub) => {
                let mut kids = n.children();
                let (Some(a), Some(b), None) = (kids.next(), kids.next(), kids.next()) else {
                    return None;
                };
                let neg = s.checked_neg()?;
                scale[a] = scale[a].checked_add(s)?;
                active[a] = true;
                scale[b] = scale[b].checked_add(neg)?;
                active[b] = true;
            }
            ExprData::Op(O::Neg) => {
                let mut kids = n.children();
                let (Some(a), None) = (kids.next(), kids.next()) else {
                    return None;
                };
                let neg = s.checked_neg()?;
                scale[a] = scale[a].checked_add(neg)?;
                active[a] = true;
            }
            ExprData::Op(O::Mul) => {
                let mut kids = n.children();
                let (Some(a), Some(b), None) = (kids.next(), kids.next(), kids.next()) else {
                    return None;
                };
                match (a.get(), b.get()) {
                    (ExprData::Const(Lit::Real(c)), _) => {
                        let ic = exact_f32_to_i128(*c)?;
                        let next = s.checked_mul(ic)?;
                        scale[b] = scale[b].checked_add(next)?;
                        active[b] = true;
                    }
                    (_, ExprData::Const(Lit::Real(c))) => {
                        let ic = exact_f32_to_i128(*c)?;
                        let next = s.checked_mul(ic)?;
                        scale[a] = scale[a].checked_add(next)?;
                        active[a] = true;
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    Some((terms, bias, visited))
}

/// Extract an exact integer linear combination `bias + Σ w_i * uniform_i` from
/// `src.at(root)` using exact checked `i128` coefficient accumulation (never
/// lossy `f64`), and when 2..=4 bounded integer inputs fit in packed 8-bit
/// lanes without 32-bit wrap, construct a real `UDot`/`IDot`/`UIDot` candidate.
fn packed_projection_candidate(
    src: &ExprArena,
    root: ExprId,
    req: &Requirement,
) -> Option<Selection> {
    use crate::search::egraph::enclosure::Enclosure;

    let (mut linear, bias, _visited) = collect_linear_dag(src, root)?;
    linear.retain(|_, w| *w != 0);
    // Require exact i32 bias and exact f32 representation of output bounds.
    if !(2..=4).contains(&linear.len()) || i32::try_from(bias).is_err() {
        return None;
    }

    let mut proj_terms = Vec::with_capacity(linear.len());
    let mut max_magnitude: u128 = bias.unsigned_abs();
    for (slot, weight) in linear {
        let Domain::Count([lo, hi]) = *req.inputs.get(slot)? else {
            return None;
        };
        if !(-128..=255).contains(&weight) {
            return None;
        }
        let mut a = ExprArena::new();
        let mut target_slot = None;
        for (i, &u) in src.uniforms().iter().enumerate() {
            let declared = a.declare_uniform(u);
            if i == slot {
                target_slot = Some(declared);
            }
        }
        let u_id = a.push_uniform(target_slot?);
        max_magnitude =
            max_magnitude.checked_add(u128::from(hi).checked_mul(weight.unsigned_abs())?)?;
        proj_terms.push(ProjectionTerm {
            kernel: crate::ir::Kernel::from_parts(a, u_id),
            enclosure: Enclosure::integer(f64::from(lo), f64::from(hi)),
            weight: weight as f64,
        });
    }
    // Output is converted back to binary32 via `Float`, which is exact through 2^24.
    if max_magnitude > (1u128 << 24) {
        return None;
    }

    let (encoding, kernel) = lower_projection(bias as f64, &proj_terms);
    let Encoding::Packed { signedness, .. } = encoding else {
        return None;
    };
    let mut arena = ExprArena::new();
    for &u in src.uniforms() {
        arena.declare_uniform(u);
    }
    let out_root = arena.splice_term(kernel.term());
    Some(Selection {
        arena,
        root: out_root,
        encoding,
        error: (0, 1),
        max_magnitude: max_magnitude as u64,
        signedness,
    })
}

/// Lower a linear projection `bias + Σ term.weight * term.kernel` using the
/// proven [`crate::search::egraph::enclosure::Enclosure`] on each basis leaf.
#[must_use]
pub(crate) fn lower_projection(
    bias: f64,
    terms: &[ProjectionTerm],
) -> (Encoding, crate::ir::Kernel) {
    use crate::ir::{
        Kernel, Word,
        contraction::{DotSigned, DotUnsigned, DotUnsignedSigned, inner_product},
    };

    let n = terms.len();
    if (2..=4).contains(&n) && bias.is_finite() {
        let mut all_v_u8 = true;
        let mut all_v_i8 = true;
        let mut all_w_u8 = true;
        let mut all_w_i8 = true;
        let mut all_exact_int = true;
        for t in terms {
            let e = t.enclosure;
            if !e.is_finite_ordered()
                || !e.integral
                || e.abs_error != 0.0
                || !t.weight.is_finite()
                || t.weight.fract() != 0.0
            {
                all_exact_int = false;
                break;
            }
            all_v_u8 &= e.lo >= 0.0 && e.hi <= 255.0;
            all_v_i8 &= e.lo >= -128.0 && e.hi <= 127.0;
            all_w_u8 &= (0.0..=255.0).contains(&t.weight);
            all_w_i8 &= (-128.0..=127.0).contains(&t.weight);
        }

        if all_exact_int {
            let pack = |v_signed: bool, w_signed: bool| -> (Kernel<Word>, Kernel<Word>) {
                let mask = Kernel::<Word>::word(255);
                let mut packed_v: Option<Kernel<Word>> = None;
                let mut w_bytes = [0u8; 4];
                for (lane, t) in terms.iter().enumerate() {
                    w_bytes[lane] = if w_signed {
                        (t.weight as i8) as u8
                    } else {
                        t.weight as u8
                    };
                    let mut lane_val = t.kernel.trunc_to_int();
                    if v_signed {
                        lane_val = lane_val.and(&mask);
                    }
                    if lane > 0 {
                        lane_val = lane_val.shl((lane * 8) as u32);
                    }
                    packed_v = Some(match packed_v {
                        None => lane_val,
                        Some(acc) => acc.or(&lane_val),
                    });
                }
                (
                    packed_v.expect("2..=4 terms"),
                    Kernel::<Word>::word(u32::from_le_bytes(w_bytes)),
                )
            };

            let lowered = if all_v_u8 && all_w_u8 {
                let (pv, pw) = pack(false, false);
                Some((
                    Encoding::Packed {
                        width: PackedWidth::Bits8,
                        signedness: Signedness::Unsigned,
                    },
                    inner_product::<DotUnsigned>(1, |_| pv, |_| pw),
                ))
            } else if all_v_i8 && all_w_i8 {
                let (pv, pw) = pack(true, true);
                Some((
                    Encoding::Packed {
                        width: PackedWidth::Bits8,
                        signedness: Signedness::Signed,
                    },
                    inner_product::<DotSigned>(1, |_| pv, |_| pw),
                ))
            } else if all_v_u8 && all_w_i8 {
                let (pv, pw) = pack(false, true);
                Some((
                    Encoding::Packed {
                        width: PackedWidth::Bits8,
                        signedness: Signedness::Signed,
                    },
                    inner_product::<DotUnsignedSigned>(1, |_| pv, |_| pw),
                ))
            } else if all_v_i8 && all_w_u8 {
                let (pv, pw) = pack(true, false);
                Some((
                    Encoding::Packed {
                        width: PackedWidth::Bits8,
                        signedness: Signedness::Signed,
                    },
                    inner_product::<DotUnsignedSigned>(1, |_| pw, |_| pv),
                ))
            } else {
                None
            };

            if let Some((encoding, dot_int)) = lowered {
                let mut k = dot_int.to_real();
                if bias != 0.0 {
                    k = k.add(&Kernel::constant(bias as f32));
                }
                return (encoding, k);
            }
        }
    }

    // Fallback: Binary32 scalar linear combination.
    let mut acc = if bias != 0.0 || terms.is_empty() {
        Some(Kernel::constant(bias as f32))
    } else {
        None
    };
    for t in terms {
        let term = t.kernel.mul(&Kernel::constant(t.weight as f32));
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term),
        });
    }
    (Encoding::Binary32, acc.expect("non-empty or biased"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{UniformDecl, UniformIdentity};

    #[test]
    fn every_implementation_must_meet_the_declared_output_interval() {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let x = a.push_uniform(slot);
        let sum = a.push_binary(O::Add, x, x);
        let mut req = Requirement {
            inputs: vec![Domain::Count([0, 255])],
            output: Some(Domain::Count([0, 255])),
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        assert_eq!(
            defer(&a, sum, &req).err(),
            Some("cannot prove the declared result refinement")
        );
        req.output = Some(Domain::Count([0, 510]));
        let (arena, result) = defer(&a, sum, &req).unwrap();
        let ExprData::Precision(proof) = arena.at(result).get() else {
            panic!("missing proof")
        };
        assert_eq!(proof.output, req.output.map(Into::into));
    }

    #[test]
    fn repricing_bit_routing_preserves_the_exact_error_contract() {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let n = a.push_uniform(slot);
        let value = a.push_binary(O::Add, n, n);
        let two = a.push_const(2.);
        let root = a.push_binary(O::Mul, value, two);
        let req = Requirement {
            output: None,
            inputs: vec![Domain::Count([0, 255])],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        for expensive in [O::IMul, O::Shl] {
            let s =
                select_with(&a, root, &req, |op| if op == expensive { 1000 } else { 1 }).unwrap();
            assert_eq!(s.error.0, 0);
        }
    }

    #[test]
    fn fold_decoding_spends_only_the_declared_error_budget() {
        use crate::ir::{Binder, Bound, Monoid};
        let mut a = ExprArena::new();
        let binder = Binder::from_slot(0).unwrap();
        let i = a.push_var(binder.var());
        let k = a.push_const(8_388_609.);
        let term = a.push_binary(O::Mul, i, k);
        let sum = a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(3)], term);
        // Exact sum 25,165,827. The order-independent bound for the word
        // accumulator is 3 × 16,777,218. Its largest decode ulp is four.
        let mut req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (4, 1.try_into().unwrap()),
        };
        let chosen = select(&a, sum, &req).unwrap();
        assert_eq!(chosen.encoding, Encoding::Fixed { fractional_bits: 0 });
        assert_eq!(chosen.error.0, 4 * chosen.error.1);
        req.abs_error.0 = 3;
        assert!(select(&a, sum, &req).is_err());
    }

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
            output: None,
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

    #[test]
    fn packed_encoding_stays_distinct_from_fixed_and_ignores_unreachable_negatives() {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let x = a.push_uniform(slot);
        // Unreachable negative literal must NOT flip reachable `x + x` to Signed.
        let _unreachable_neg = a.push_const(-5.0);
        let sum = a.push_binary(O::Add, x, x);

        let req = Requirement {
            output: None,
            inputs: vec![Domain::Count([0, 120])],
            scheduled: 0,
            abs_error: (1, 1.try_into().unwrap()),
        };
        let sel = select_with(&a, sum, &req, |op| op.default_cost()).unwrap();
        assert_eq!(sel.signedness, Signedness::Unsigned);
        assert_eq!(
            sel.packed_encoding(),
            Some(Encoding::Packed {
                width: PackedWidth::Bits8,
                signedness: Signedness::Unsigned,
            })
        );
        // `defer` records the actual implementation encoding (`Fixed`), NOT `Packed`,
        // unless a packed dot-product implementation was actually lowered.
        let (arena, root) = defer(&a, sum, &req).unwrap();
        let ExprData::Precision(p) = arena.at(root).get() else {
            panic!("expected Precision node");
        };
        assert!(
            p.alternatives
                .iter()
                .all(|c| !matches!(c.encoding, Encoding::Packed { .. })),
            "range-only Fixed candidate must not be mislabeled as Packed"
        );
    }

    #[test]
    fn ordinary_luma_54r_184g_18b_competes_between_packed_udot_and_fallback_by_cost() {
        let mut a = ExprArena::new();
        let r_slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let g_slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let b_slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let (r, g, b) = (
            a.push_uniform(r_slot),
            a.push_uniform(g_slot),
            a.push_uniform(b_slot),
        );
        let c54 = a.push_const(54.0);
        let c184 = a.push_const(184.0);
        let c18 = a.push_const(18.0);
        let t1 = a.push_binary(O::Mul, c54, r);
        let t2 = a.push_binary(O::Mul, c184, g);
        let t3 = a.push_binary(O::Mul, c18, b);
        let s1 = a.push_binary(O::Add, t1, t2);
        let root = a.push_binary(O::Add, s1, t3);

        let req = Requirement {
            output: None,
            inputs: vec![
                Domain::Count([0, 255]),
                Domain::Count([0, 255]),
                Domain::Count([0, 255]),
            ],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };

        // When hardware UDot is cheap relative to scalar IMul, selection picks Packed UDot.
        let packed_choice = select_with(&a, root, &req, |op| match op {
            O::UDot => 1,
            O::IMul => 50,
            _ => 1,
        })
        .expect("select packed candidate");
        assert_eq!(
            packed_choice.encoding,
            Encoding::Packed {
                width: PackedWidth::Bits8,
                signedness: Signedness::Unsigned,
            }
        );
        assert!(
            packed_choice
                .arena
                .at(packed_choice.root)
                .descendants()
                .any(|n| n.kind() == O::UDot),
            "packed candidate must actually lower to OpKind::UDot"
        );

        // When UDot is expensive (no dotprod hardware), selection picks Fixed fallback.
        let fallback_choice = select_with(&a, root, &req, |op| match op {
            O::UDot => 10_000,
            _ => op.default_cost(),
        })
        .expect("select fallback candidate");
        assert!(matches!(
            fallback_choice.encoding,
            Encoding::Binary32 | Encoding::Fixed { .. }
        ));
    }

    #[test]
    fn large_cancelling_coefficients_do_not_drop_uniform_term() {
        // Exact algebra: ((2^60 * x + x) - 2^60 * x) + y + z == x + y + z.
        // Lossy f64 accumulation would drop `x`; exact i128 preserves all 3 inputs!
        let mut a = ExprArena::new();
        let ux = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let uy = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let uz = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let (x, y, z) = (a.push_uniform(ux), a.push_uniform(uy), a.push_uniform(uz));
        let big = a.push_const(2.0f32.powi(60));
        let big_x_1 = a.push_binary(O::Mul, big, x);
        let plus_x = a.push_binary(O::Add, big_x_1, x);
        let big_x_2 = a.push_binary(O::Mul, big, x);
        let diff = a.push_binary(O::Sub, plus_x, big_x_2);
        let xy = a.push_binary(O::Add, diff, y);
        let root = a.push_binary(O::Add, xy, z);

        let req = Requirement {
            output: None,
            inputs: vec![
                Domain::Count([0, 1]),
                Domain::Count([0, 1]),
                Domain::Count([0, 1]),
            ],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };

        let all = candidates(&a, root, &req).expect("exact candidates exist");
        let packed = all
            .iter()
            .find(|c| matches!(c.encoding, Encoding::Packed { .. }))
            .expect("packed candidate constructed");
        // All 3 uniforms (0, 1, 2) must be live in the lowered candidate!
        let used_slots: std::collections::BTreeSet<u64> = packed
            .arena
            .at(packed.root)
            .descendants()
            .filter_map(|n| match *n.get() {
                ExprData::Uniform(slot) => Some(slot.0),
                _ => None,
            })
            .collect();
        assert_eq!(used_slots, [0, 1, 2].into_iter().collect());
    }

    #[test]
    fn lower_projection_selects_packed_u8_dot_or_binary32_fallback() {
        use crate::search::egraph::enclosure::Enclosure;

        let u8_terms = [
            ProjectionTerm {
                kernel: crate::ir::Kernel::x(),
                enclosure: Enclosure::integer(0.0, 255.0),
                weight: 54.0,
            },
            ProjectionTerm {
                kernel: crate::ir::Kernel::y(),
                enclosure: Enclosure::integer(0.0, 255.0),
                weight: 183.0,
            },
        ];
        let (enc, kernel) = lower_projection(0.0, &u8_terms);
        assert_eq!(
            enc,
            Encoding::Packed {
                width: PackedWidth::Bits8,
                signedness: Signedness::Unsigned,
            }
        );
        assert!(!kernel.dag().is_empty());

        let f32_terms = [
            ProjectionTerm {
                kernel: crate::ir::Kernel::x(),
                enclosure: Enclosure::integer(0.0, 255.0),
                weight: 0.25,
            },
            ProjectionTerm {
                kernel: crate::ir::Kernel::y(),
                enclosure: Enclosure::integer(0.0, 255.0),
                weight: 0.75,
            },
        ];
        let (enc_f32, _) = lower_projection(1.0, &f32_terms);
        assert_eq!(enc_f32, Encoding::Binary32);
    }

    #[test]
    fn collect_linear_dag_handles_shared_doubling_chain_in_linear_time() {
        // 35 consecutive doublings (`t = t + t`) form a 36-node DAG whose tree
        // expansion has 2^35 leaves. Reverse-topological propagation must visit
        // each node once (<= 36 visits) and compute the exact 2^35 weight.
        let mut a = ExprArena::new();
        let u0 = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let mut t = a.push_uniform(u0);
        for _ in 0..35 {
            t = a.push_binary(O::Add, t, t);
        }
        let (terms, bias, visited) = collect_linear_dag(&a, t).expect("exact linear DAG");
        assert!(visited <= 36, "expected linear visits <= 36, got {visited}");
        assert_eq!(bias, 0);
        assert_eq!(terms.get(&0), Some(&(1i128 << 35)));
    }
}
