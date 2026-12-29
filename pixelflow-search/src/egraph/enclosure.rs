//! E-class value-and-error enclosure analysis and proven-branch pruning rules.
//!
//! Each e-class carries an [`Enclosure`] over-approximating the set of values
//! its expression can produce, including any accumulated absolute error bound:
//!
//! **Law:** every concrete evaluation `v` of class `C` satisfies
//! `lo - abs_error <= v <= hi + abs_error` (and is finite/ordered when
//! `!unordered`).
//!
//! Like `var_fact`, enclosures are seeded in `EGraph::add` by monotone transfer
//! functions over children's facts, merged in `EGraph::union` by intersection
//! (tighter proven bounds win), and can be tightened externally via
//! `EGraph::assert_enclosure` from declared input refinements.

use super::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};
use pixelflow_ir::{Lit, OpKind, arena::Admits};

/// Sound scalar interval plus non-negative absolute error bound for an e-class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Enclosure {
    /// Nominal lower bound (exact `f64`, rounded downward on arithmetic ops).
    pub lo: f64,
    /// Nominal upper bound (exact `f64`, rounded upward on arithmetic ops).
    pub hi: f64,
    /// Maximum absolute error (`>= 0.0`), rounded outward on arithmetic ops.
    pub abs_error: f64,
    /// True if NaN / unordered values cannot be ruled out.
    pub unordered: bool,
    /// True if every value in this class is proven to be an exact integer.
    pub integral: bool,
    /// True if two disjoint enclosures were intersected for the same e-class.
    pub contradictory: bool,
}

/// Exact outward-rounded addition `(lo, hi)` bracketing the true real sum `a + b`
/// via Dekker/Knuth TwoSum.
fn add_outward(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, s);
    }
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    if e > 0.0 {
        (s, s.next_up())
    } else if e < 0.0 {
        (s.next_down(), s)
    } else {
        (s, s)
    }
}

/// Threshold below which `a.mul_add(b, -p)` can itself underflow into the
/// subnormal zone (`2^-960 > f64::MIN_POSITIVE * 2^53`), so a zero FMA
/// residual is no longer proof that `p` is exact.
const FMA_RESIDUAL_SAFE: f64 = f64::from_bits((1023u64 - 960) << 52);

/// Exact outward-rounded multiplication `(lo, hi)` bracketing the true real product `a * b`
/// via FMA TwoProd (`e = a * b - p`), guarding against subnormal/zero underflow.
fn mul_outward(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() {
        return (p, p);
    }
    if a == 0.0 || b == 0.0 {
        return (0.0, 0.0);
    }
    if p == 0.0 {
        // Both factors are nonzero so the true real product is strictly nonzero
        // but underflowed to zero; bracket between 0 and the smallest subnormal.
        return if (a > 0.0) == (b > 0.0) {
            (0.0, 0.0f64.next_up())
        } else {
            (0.0f64.next_down(), 0.0)
        };
    }
    let e = a.mul_add(b, -p);
    if e > 0.0 {
        (p, p.next_up())
    } else if e < 0.0 {
        (p.next_down(), p)
    } else if p.abs() < FMA_RESIDUAL_SAFE {
        // Residual may have underflowed in the subnormal zone; bracket outward.
        (p.next_down(), p.next_up())
    } else {
        (p, p)
    }
}

impl Enclosure {
    /// Top of the lattice: any value, including infinities and NaN.
    pub const ALL: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        abs_error: 0.0,
        unordered: true,
        integral: false,
        contradictory: false,
    };

    /// Bottom/error state: two disjoint facts were asserted for the same e-class.
    /// Comparisons decline to prune on a contradictory enclosure so union order
    /// can never silently drop a branch.
    pub const CONTRADICTORY: Self = Self {
        lo: f64::NAN,
        hi: f64::NAN,
        abs_error: 0.0,
        unordered: true,
        integral: false,
        contradictory: true,
    };

    /// Exact finite constant (or `ALL` if non-finite).
    #[must_use]
    pub fn exact(value: f32) -> Self {
        if !value.is_finite() {
            return Self::ALL;
        }
        let v = f64::from(value);
        Self {
            lo: v,
            hi: v,
            abs_error: 0.0,
            unordered: false,
            integral: v.fract() == 0.0,
            contradictory: false,
        }
    }

    /// Finite ordered interval `[lo, hi]` with absolute error bound `abs_error`.
    ///
    /// # Panics
    /// If endpoints are non-finite, `lo > hi`, or `abs_error` is negative/non-finite.
    #[must_use]
    pub fn bounded([lo, hi]: [f64; 2], abs_error: f64) -> Self {
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "invalid enclosure bounds [{lo}, {hi}]"
        );
        assert!(
            abs_error.is_finite() && abs_error >= 0.0,
            "invalid enclosure abs_error {abs_error}"
        );
        Self {
            lo,
            hi,
            abs_error,
            unordered: false,
            integral: false,
            contradictory: false,
        }
    }

    /// Total conversion from a declared [`Admits`] domain to a sound [`Enclosure`].
    /// Open-ended `Within` bounds (`-inf` / `+inf`) safely decline to [`Self::ALL`]
    /// rather than panicking.
    #[must_use]
    pub fn from_admits(admits: Admits) -> Self {
        match admits {
            Admits::Finite => Self::ALL,
            Admits::Within([lo, hi]) => {
                let (lo, hi) = (f64::from(lo), f64::from(hi));
                if lo.is_finite() && hi.is_finite() && lo <= hi {
                    Self::bounded([lo, hi], 0.0)
                } else {
                    Self::ALL
                }
            }
            Admits::Count([lo, hi]) if lo <= hi => Self::integer(f64::from(lo), f64::from(hi)),
            Admits::Count(_) => Self::ALL,
            Admits::Whole(max) => Self::integer(0.0, f64::from(max)),
        }
    }

    /// Exact integer interval `[lo, hi]` with zero error.
    #[must_use]
    pub fn integer(lo: f64, hi: f64) -> Self {
        let mut e = Self::bounded([lo, hi], 0.0);
        e.integral = true;
        e
    }

    /// Whether this enclosure guarantees finite, ordered endpoints.
    #[must_use]
    pub fn is_finite_ordered(self) -> bool {
        !self.contradictory
            && !self.unordered
            && self.lo.is_finite()
            && self.hi.is_finite()
            && self.abs_error.is_finite()
            && self.lo <= self.hi
    }

    /// Conservative lower bound including error (`lo - abs_error`, rounded down).
    #[must_use]
    pub fn lower(self) -> f64 {
        if !self.is_finite_ordered() {
            return f64::NEG_INFINITY;
        }
        if self.abs_error == 0.0 {
            self.lo
        } else {
            (self.lo - self.abs_error).next_down()
        }
    }

    /// Conservative upper bound including error (`hi + abs_error`, rounded up).
    #[must_use]
    pub fn upper(self) -> f64 {
        if !self.is_finite_ordered() {
            return f64::INFINITY;
        }
        if self.abs_error == 0.0 {
            self.hi
        } else {
            (self.hi + self.abs_error).next_up()
        }
    }

    /// Lattice meet: both enclosures hold for the same e-class, so keep the
    /// tighter proven outer envelope. If one side is `ALL`, return the other.
    /// Disjoint finite enclosures yield [`Self::CONTRADICTORY`] symmetrically.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        if self.contradictory || other.contradictory {
            return Self::CONTRADICTORY;
        }
        if !self.is_finite_ordered() {
            return other;
        }
        if !other.is_finite_ordered() {
            return self;
        }
        let lo_a = self.lower();
        let hi_a = self.upper();
        let lo_b = other.lower();
        let hi_b = other.upper();
        let lo = lo_a.max(lo_b);
        let hi = hi_a.min(hi_b);
        if lo > hi {
            return Self::CONTRADICTORY;
        }
        let integral = self.integral || other.integral;
        if lo_a == lo_b && hi_a == hi_b {
            let pick = if self.abs_error <= other.abs_error {
                self
            } else {
                other
            };
            return Self { integral, ..pick };
        }
        if lo_a >= lo_b && hi_a <= hi_b {
            return Self { integral, ..self };
        }
        if lo_b >= lo_a && hi_b <= hi_a {
            return Self { integral, ..other };
        }
        Self {
            lo,
            hi,
            abs_error: 0.0,
            unordered: false,
            integral,
            contradictory: false,
        }
    }

    /// Lattice join (smallest enclosure containing both arms of an `If`).
    #[must_use]
    pub fn hull(self, other: Self) -> Self {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return Self::ALL;
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            abs_error: self.abs_error.max(other.abs_error),
            unordered: false,
            integral: self.integral && other.integral,
            contradictory: false,
        }
    }

    /// Sound transfer for `sin(a)` and `cos(a)`: `[-1, 1]` where the argument
    /// is proven inside the functions' domain, and nothing otherwise. Outside
    /// `|a| < TRIG_DOMAIN` both are NaN by contract, so an unbounded argument
    /// has no ordered result and a comparison against it proves nothing.
    #[must_use]
    pub fn sine(self) -> Self {
        let domain = f64::from(pixelflow_ir::passes::TRIG_DOMAIN);
        if !self.is_finite_ordered() || self.lower() <= -domain || self.upper() >= domain {
            return Self::ALL;
        }
        Self::bounded([-1.0, 1.0], 0.0)
    }

    /// Sound transfer for `|a|`.
    #[must_use]
    pub fn abs(self) -> Self {
        if !self.is_finite_ordered() {
            return Self::ALL;
        }
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            self.lo.abs().min(self.hi.abs())
        };
        let hi = self.lo.abs().max(self.hi.abs());
        Self {
            lo,
            hi,
            abs_error: self.abs_error,
            unordered: false,
            integral: self.integral,
            contradictory: false,
        }
    }

    /// Sound transfer for `min(a, b)`.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return Self::ALL;
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.min(other.hi),
            abs_error: self.abs_error.max(other.abs_error),
            unordered: false,
            integral: self.integral && other.integral,
            contradictory: false,
        }
    }

    /// Sound transfer for `max(a, b)`.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return Self::ALL;
        }
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.max(other.hi),
            abs_error: self.abs_error.max(other.abs_error),
            unordered: false,
            integral: self.integral && other.integral,
            contradictory: false,
        }
    }

    /// Prove `self < other` across the entire error-inflated enclosures.
    #[must_use]
    pub fn prove_lt(self, other: Self) -> Option<bool> {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return None;
        }
        if self.upper() < other.lower() {
            Some(true)
        } else if self.lower() >= other.upper() {
            Some(false)
        } else {
            None
        }
    }

    /// Prove `self <= other` across the entire error-inflated enclosures.
    #[must_use]
    pub fn prove_le(self, other: Self) -> Option<bool> {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return None;
        }
        if self.upper() <= other.lower() {
            Some(true)
        } else if self.lower() > other.upper() {
            Some(false)
        } else {
            None
        }
    }

    /// Prove `self > other`.
    #[must_use]
    pub fn prove_gt(self, other: Self) -> Option<bool> {
        other.prove_lt(self)
    }

    /// Prove `self >= other`.
    #[must_use]
    pub fn prove_ge(self, other: Self) -> Option<bool> {
        other.prove_le(self)
    }
}

impl core::ops::Add for Enclosure {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return Self::ALL;
        }
        let (lo, _) = add_outward(self.lo, other.lo);
        let (_, hi) = add_outward(self.hi, other.hi);
        let err = if self.abs_error == 0.0 && other.abs_error == 0.0 {
            0.0
        } else {
            add_outward(self.abs_error, other.abs_error).1
        };
        if lo.is_finite() && hi.is_finite() && err.is_finite() {
            Self {
                lo,
                hi,
                abs_error: err,
                unordered: false,
                integral: self.integral && other.integral && err == 0.0,
                contradictory: false,
            }
        } else {
            Self::ALL
        }
    }
}

impl core::ops::Neg for Enclosure {
    type Output = Self;

    fn neg(self) -> Self {
        if !self.is_finite_ordered() {
            return Self::ALL;
        }
        Self {
            lo: -self.hi,
            hi: -self.lo,
            abs_error: self.abs_error,
            unordered: false,
            integral: self.integral,
            contradictory: false,
        }
    }
}

impl core::ops::Sub for Enclosure {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

impl core::ops::Mul for Enclosure {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        if !self.is_finite_ordered() || !other.is_finite_ordered() {
            return Self::ALL;
        }
        let corners = [
            mul_outward(self.lo, other.lo),
            mul_outward(self.lo, other.hi),
            mul_outward(self.hi, other.lo),
            mul_outward(self.hi, other.hi),
        ];
        let lo = corners
            .into_iter()
            .map(|(l, _)| l)
            .fold(f64::INFINITY, f64::min);
        let hi = corners
            .into_iter()
            .map(|(_, h)| h)
            .fold(f64::NEG_INFINITY, f64::max);
        let max_a = self.lo.abs().max(self.hi.abs());
        let max_b = other.lo.abs().max(other.hi.abs());
        let err = if self.abs_error == 0.0 && other.abs_error == 0.0 {
            0.0
        } else {
            let t1 = mul_outward(max_a, other.abs_error).1;
            let t2 = mul_outward(max_b, self.abs_error).1;
            let t3 = mul_outward(self.abs_error, other.abs_error).1;
            add_outward(add_outward(t1, t2).1, t3).1
        };
        if lo.is_finite() && hi.is_finite() && err.is_finite() {
            Self {
                lo,
                hi,
                abs_error: err,
                unordered: false,
                integral: self.integral && other.integral && err == 0.0,
                contradictory: false,
            }
        } else {
            Self::ALL
        }
    }
}

/// Compute the initial [`Enclosure`] of an e-node from its children's facts.
pub(crate) fn eval_node(node: &ENode, child: impl Fn(EClassId) -> Enclosure) -> Enclosure {
    match *node {
        ENode::Const(Lit::Real(v)) => Enclosure::exact(v),
        ENode::Uniform(decl) => Enclosure::from_admits(decl.id.admits()),
        ENode::Op { op, children } => match (op, children.as_ref()) {
            (OpKind::Neg, &[a]) => -child(a),
            (OpKind::Abs, &[a]) => child(a).abs(),
            (OpKind::Add, &[a, b]) => child(a) + child(b),
            (OpKind::Sub, &[a, b]) => child(a) - child(b),
            (OpKind::Mul, &[a, b]) => child(a) * child(b),
            (OpKind::Min, &[a, b]) => child(a).min(child(b)),
            (OpKind::Max, &[a, b]) => child(a).max(child(b)),
            (OpKind::MulAdd, &[a, b, c]) => child(a) * child(b) + child(c),
            (OpKind::NegMulAdd, &[a, b, c]) => child(c) - child(a) * child(b),
            (OpKind::Floor, &[a]) => {
                let ea = child(a);
                if ea.is_finite_ordered() {
                    let lo = ea.lower().floor();
                    let hi = ea.upper().floor();
                    if lo.is_finite() && hi.is_finite() {
                        Enclosure::integer(lo, hi)
                    } else {
                        Enclosure::ALL
                    }
                } else {
                    Enclosure::ALL
                }
            }
            (OpKind::Sin | OpKind::Cos, &[a]) => child(a).sine(),
            (OpKind::If, &[_, t, f]) => child(t).hull(child(f)),
            _ => Enclosure::ALL,
        },
        ENode::Reduce { header, children } => {
            use pixelflow_ir::Monoid;
            let Some(&body) = children.as_ref().first() else {
                return Enclosure::ALL;
            };
            let body_enc = child(body);
            let Some(range) = header.known_range() else {
                return Enclosure::ALL;
            };
            let trips = range.len();
            if trips == 0 {
                return match header.fold().monoid() {
                    Monoid::SUM => Enclosure::exact(0.0),
                    Monoid::PRODUCT => Enclosure::exact(1.0),
                    _ => Enclosure::ALL,
                };
            }
            if !body_enc.is_finite_ordered() {
                return Enclosure::ALL;
            }
            match header.fold().monoid() {
                Monoid::MIN | Monoid::MAX => body_enc,
                Monoid::SUM => {
                    if trips > (1u64 << 53) {
                        return Enclosure::ALL;
                    }
                    let t = trips as f64;
                    let (lo, _) = mul_outward(body_enc.lo, t);
                    let (_, hi) = mul_outward(body_enc.hi, t);
                    let err = if body_enc.abs_error == 0.0 {
                        0.0
                    } else {
                        mul_outward(body_enc.abs_error, t).1
                    };
                    if lo.is_finite() && hi.is_finite() && err.is_finite() {
                        Enclosure {
                            lo,
                            hi,
                            abs_error: err,
                            unordered: false,
                            integral: body_enc.integral && err == 0.0,
                            contradictory: false,
                        }
                    } else {
                        Enclosure::ALL
                    }
                }
                _ => Enclosure::ALL,
            }
        }
        _ => Enclosure::ALL,
    }
}

/// Fold ordered comparisons (`Lt`, `Le`, `Gt`, `Ge`) to `Lit::Mask(true/false)`
/// whenever the operands' e-class [`Enclosure`]s prove the result.
pub struct PruneProvenCompare;

impl PruneProvenCompare {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for PruneProvenCompare {
    fn default() -> Self {
        Self
    }
}

impl Rewrite for PruneProvenCompare {
    fn name(&self) -> &str {
        "prune-proven-compare"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[OpKind::Lt, OpKind::Le, OpKind::Gt, OpKind::Ge])
    }

    fn apply(&self, graph: &EGraph, _site: EClassId, node: &ENode) -> Option<RewriteAction> {
        let &ENode::Op { op, children } = node else {
            return None;
        };
        let &[a, b] = children.as_ref() else {
            return None;
        };
        let (ea, eb) = (graph.enclosure(a), graph.enclosure(b));
        let proven = match op {
            OpKind::Lt => ea.prove_lt(eb),
            OpKind::Le => ea.prove_le(eb),
            OpKind::Gt => ea.prove_gt(eb),
            OpKind::Ge => ea.prove_ge(eb),
            _ => None,
        }?;
        Some(RewriteAction::Create(ENode::Const(Lit::Mask(proven))))
    }
}

/// Eliminate `If(cond, then_arm, else_arm)` when `cond` is proven `Mask(true)`
/// or `Mask(false)`.
pub struct PruneConstantIf;

impl PruneConstantIf {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for PruneConstantIf {
    fn default() -> Self {
        Self
    }
}

impl Rewrite for PruneConstantIf {
    fn name(&self) -> &str {
        "prune-constant-if"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::If)
    }

    fn apply(&self, graph: &EGraph, _site: EClassId, node: &ENode) -> Option<RewriteAction> {
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != OpKind::If {
            return None;
        }
        let &[cond, then_arm, else_arm] = children.as_ref() else {
            return None;
        };
        match graph.const_fact(cond) {
            Some(Lit::Mask(true)) => Some(RewriteAction::Union(then_arm)),
            Some(Lit::Mask(false)) => Some(RewriteAction::Union(else_arm)),
            _ => None,
        }
    }
}

/// Rules powered by e-class [`Enclosure`] facts.
#[must_use]
pub fn enclosure_rules() -> Vec<Box<dyn Rewrite>> {
    vec![PruneProvenCompare::new(), PruneConstantIf::new()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{Budget, Optimizer, RuleSet, Saturation};
    use pixelflow_ir::ExprData;

    #[test]
    fn value_0_to_255_times_2_eliminates_select_below_530_and_keeps_tight_guard() {
        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let x = g.add(ENode::Var(0));
        // Input x in [0, 255] with absolute error 1/1000.
        g.assert_enclosure(x, Enclosure::bounded([0.0, 255.0], 1.0 / 1000.0));

        let two = g.add(ENode::constant(2.0));
        let y = g.add(ENode::apply(OpKind::Mul, &[x, two]));

        // y's enclosure is automatically [0, 510] with error ~2/1000.
        let ey = g.enclosure(y);
        assert_eq!(ey.lo, 0.0);
        assert_eq!(ey.hi, 510.0);
        assert!((ey.abs_error - 0.002).abs() < 1e-12);
        assert!(ey.upper() < 510.003);

        // Select filtering out values >= 530: `if y < 530 { y } else { 0 }`.
        let c530 = g.add(ENode::constant(530.0));
        let zero = g.add(ENode::constant(0.0));
        let cond_530 = g.add(ENode::apply(OpKind::Lt, &[y, c530]));
        let select_530 = g.add(ENode::apply(OpKind::If, &[cond_530, y, zero]));

        // Tight guard `if y < 510 { y } else { 0 }` MUST NOT be eliminated because
        // `510 + 2/1000 > 510`.
        let c510 = g.add(ENode::constant(510.0));
        let cond_510 = g.add(ENode::apply(OpKind::Lt, &[y, c510]));
        let select_510 = g.add(ENode::apply(OpKind::If, &[cond_510, y, zero]));

        let mut opt = Optimizer::production_with_rules(RuleSet::new(enclosure_rules()))
            .budget(Budget::Applications(32));
        opt.saturate_term(&mut g);

        // `select_530` is unioned directly with `y` — no `If` or `Lt` in extracted IR!
        assert_eq!(g.find(select_530), g.find(y));
        let (arena, root) = opt.extract_prefix(&g, select_530);
        assert!(
            !arena
                .dag()
                .iter()
                .any(|n| matches!(n.get(), ExprData::Op(OpKind::If | OpKind::Lt))),
            "expected If and Lt to be eliminated, got {}",
            arena.display(root)
        );

        // `select_510` is NOT proven true because error could push y above 510.
        assert_ne!(g.find(select_510), g.find(y));
    }

    #[test]
    fn bounded_uniform_seeds_enclosure_automatically() {
        use pixelflow_ir::arena::{Parameter, UniformDecl, UniformIdentity};

        static BYTE_PARAM: Parameter = Parameter {
            of: "test",
            name: "b",
            admits: Admits::Count([0, 255]),
        };

        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let u = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&BYTE_PARAM),
            default: None,
        }));
        let two = g.add(ENode::constant(2.0));
        let y = g.add(ENode::apply(OpKind::Mul, &[u, two]));
        assert_eq!(g.enclosure(y).lo, 0.0);
        assert_eq!(g.enclosure(y).hi, 510.0);

        let c530 = g.add(ENode::constant(530.0));
        let zero = g.add(ENode::constant(0.0));
        let cond = g.add(ENode::apply(OpKind::Lt, &[y, c530]));
        let select = g.add(ENode::apply(OpKind::If, &[cond, y, zero]));

        let mut opt = Optimizer::production_with_rules(RuleSet::new(enclosure_rules()))
            .budget(Budget::Applications(32));
        opt.saturate_term(&mut g);
        assert_eq!(g.find(select), g.find(y));
    }

    /// `sin` of an argument that may leave the trig domain may be NaN, and
    /// `NaN <= 1` is false: the guard `if sin(x) <= 1 { a } else { b }` keeps
    /// both arms. Inside the domain the bound holds and the guard goes.
    #[test]
    fn a_sine_is_bounded_only_inside_its_domain() {
        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let x = g.add(ENode::Var(0));
        let [a, b] = [1, 2].map(|v| g.add(ENode::Var(v)));
        let one = g.add(ENode::constant(1.0));
        let guard = |g: &mut Saturation, arg| {
            let sin = g.add(ENode::apply(OpKind::Sin, &[arg]));
            let le = g.add(ENode::apply(OpKind::Le, &[sin, one]));
            (sin, g.add(ENode::apply(OpKind::If, &[le, a, b])))
        };
        let (unbounded_sin, unbounded) = guard(&mut g, x);
        let inside = g.add(ENode::Var(3));
        g.assert_enclosure(inside, Enclosure::bounded([-100.0, 100.0], 0.0));
        let (bounded_sin, bounded) = guard(&mut g, inside);
        let edge = g.add(ENode::Var(4));
        let domain = f64::from(pixelflow_ir::passes::TRIG_DOMAIN);
        g.assert_enclosure(edge, Enclosure::bounded([0.0, domain], 0.0));
        let (edge_sin, _) = guard(&mut g, edge);

        assert!(!g.enclosure(unbounded_sin).is_finite_ordered());
        assert!(!g.enclosure(edge_sin).is_finite_ordered());
        assert!(g.enclosure(bounded_sin).is_finite_ordered());

        let mut opt = Optimizer::production_with_rules(RuleSet::new(enclosure_rules()))
            .budget(Budget::Applications(32));
        opt.saturate_term(&mut g);
        assert_ne!(g.find(unbounded), g.find(a), "a NaN guard was deleted");
        assert_eq!(g.find(bounded), g.find(a));
    }

    #[test]
    fn singleton_plus_tiny_exact_value_does_not_falsely_prune_gt() {
        // Exact algebra: for x = 1 and eps = 2^-60 (exact f32), x + eps > x is true.
        // Outward rounding brackets 1 + 2^-60 as [1.0, 1.0.next_up()], so prove_gt
        // declines to prune instead of falsely proving `false`.
        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let x = g.add(ENode::Var(0));
        g.assert_enclosure(x, Enclosure::exact(1.0));
        let eps = g.add(ENode::constant(2.0f32.powi(-60)));
        let sum = g.add(ENode::apply(OpKind::Add, &[x, eps]));
        assert!(g.enclosure(sum).upper() > 1.0);
        assert_eq!(g.enclosure(sum).prove_gt(g.enclosure(x)), None);

        let cond = g.add(ENode::apply(OpKind::Gt, &[sum, x]));
        let one = g.add(ENode::constant(1.0));
        let zero = g.add(ENode::constant(0.0));
        let select = g.add(ENode::apply(OpKind::If, &[cond, one, zero]));

        let mut opt = Optimizer::production_with_rules(RuleSet::new(enclosure_rules()))
            .budget(Budget::Applications(32));
        opt.saturate_term(&mut g);
        assert_ne!(g.find(select), g.find(zero));
    }

    #[test]
    fn intersect_contradiction_is_explicit_and_order_independent() {
        let a = Enclosure::bounded([0.0, 1.0], 0.0);
        let b = Enclosure::bounded([2.0, 3.0], 0.0);
        let ab = a.intersect(b);
        let ba = b.intersect(a);
        assert!(ab.contradictory);
        assert!(ba.contradictory);
        assert!(!ab.is_finite_ordered());
        assert_eq!(ab.prove_lt(Enclosure::exact(10.0)), None);
        assert_eq!(ba.prove_lt(Enclosure::exact(10.0)), None);
    }

    #[test]
    fn open_ended_admits_within_does_not_panic_and_stays_sound() {
        use pixelflow_ir::arena::{Parameter, UniformDecl, UniformIdentity};

        static OPEN_HI: Parameter = Parameter {
            of: "test",
            name: "hi_open",
            admits: Admits::Within([1.0, f32::INFINITY]),
        };
        static OPEN_LO: Parameter = Parameter {
            of: "test",
            name: "lo_open",
            admits: Admits::Within([f32::NEG_INFINITY, 0.0]),
        };
        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let u_hi = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&OPEN_HI),
            default: None,
        }));
        let u_lo = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&OPEN_LO),
            default: None,
        }));
        assert_eq!(g.enclosure(u_hi), Enclosure::ALL);
        assert_eq!(g.enclosure(u_lo), Enclosure::ALL);
    }

    #[test]
    fn underflowing_product_of_nonzero_factors_does_not_falsely_prove_zero() {
        // 9 factors of 2^-120 => true real product is 2^-1080 > 0, which underflows
        // both f64 product and FMA residual to 0. Must NOT prove `prod > 0 == false`.
        let tiny = Enclosure::exact(2.0f32.powi(-120));
        let mut pos_prod = tiny;
        for _ in 0..8 {
            pos_prod = pos_prod * tiny;
        }
        assert!(pos_prod.upper() > 0.0);
        assert_eq!(pos_prod.prove_gt(Enclosure::exact(0.0)), None);

        // Negative sign: (-2^-120) * (2^-120)^8 < 0 must NOT prove `prod < 0 == false`.
        let neg_prod = (-tiny) * pos_prod;
        assert!(neg_prod.lower() < 0.0);
        assert_eq!(neg_prod.prove_lt(Enclosure::exact(0.0)), None);

        // Observable conditional `if prod > 0 { 1 } else { 0 }` must not prune to 0.
        let mut g = Saturation::over(RuleSet::new(enclosure_rules()));
        let c = g.add(ENode::constant(2.0f32.powi(-120)));
        let mut acc = c;
        for _ in 0..8 {
            acc = g.add(ENode::apply(OpKind::Mul, &[acc, c]));
        }
        let zero = g.add(ENode::constant(0.0));
        let one = g.add(ENode::constant(1.0));
        let cond = g.add(ENode::apply(OpKind::Gt, &[acc, zero]));
        let select = g.add(ENode::apply(OpKind::If, &[cond, one, zero]));
        let mut opt = Optimizer::production_with_rules(RuleSet::new(enclosure_rules()))
            .budget(Budget::Applications(32));
        opt.saturate_term(&mut g);
        assert_ne!(g.find(select), g.find(zero));
    }
}
