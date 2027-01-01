//! E-class bilinear / affine common-factor decomposition and factoring
//! (`FactorDecomposition`).
//!
//! Each e-class carries a canonical [`Decomposition`]:
//! `bias + Σ_{i < len} coeff_i · (left_i · right_i)` (with `right_i = None` for
//! linear terms `coeff_i · left_i`, and `left_i <= right_i` for bilinear
//! products `coeff_i · left_i · right_i`), invariant to associativity and
//! commutativity.
//!
//! This layer stays strictly algebraic and width-/ISA-agnostic:
//! 1. **Rank-1 bilinear / common-factor factoring:** when a common factor `f`
//!    divides every term (e.g. `X * Y + X` or `(X * Z + X) + X * Y`), factor
//!    out `f · residual` in one step without associativity/commutativity tree
//!    blowup. This is algebraic common-factor factoring over degree-<=2
//!    monomials, NOT general Ashenhurst–Curtis functional decomposition.
//! 2. **Canonical linear projection:** [`Decomposition::projection`]
//!    exposes a discovered covector [`Projection`] (`bias + Σ w_i · x_i`)
//!    alongside each basis class's [`super::enclosure::Enclosure`] so
//!    lower-level representation selection and target lowering decide bit
//!    width, packing, and instructions (e.g. `UDOT`/`SDOT` vs `FMLA`).

use super::fold_rules::{HeadRef, PlanBuilder};
use super::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};
use crate::ir::{Lit, OpKind};

/// Maximum number of canonical terms tracked in a [`Decomposition`].
pub const MAX_TERMS: usize = 4;

/// `a + b` where the sum is a finite `f64` with nothing rounded away, else
/// `None` (Knuth's TwoSum: the residual is the exact rounding error).
///
/// A coefficient is a claim about the term's exact value, so one that was
/// rounded is a wrong claim: `(2^60 + 1) - 2^60` must be 1 and not 0, or the
/// term it weighs is dropped from a form that is then unioned with the class.
fn exact_sum(a: f64, b: f64) -> Option<f64> {
    let sum = a + b;
    if !sum.is_finite() {
        return None;
    }
    let virtual_b = sum - a;
    let residual = (a - (sum - virtual_b)) + (b - virtual_b);
    (residual == 0.0).then_some(sum)
}

/// `a * b` where the product is a finite `f64` with nothing rounded away,
/// else `None` (the fused residual `a * b - p` is the exact rounding error).
/// A product small enough that the residual could itself underflow is
/// declined: zero there is no evidence.
fn exact_product(a: f64, b: f64) -> Option<f64> {
    /// Below this the residual of a product can underflow: `2^-960`.
    const RESIDUAL_IS_EXACT_FROM: f64 = f64::from_bits((1023u64 - 960) << 52);
    if a == 0.0 || b == 0.0 {
        return Some(0.0);
    }
    let product = a * b;
    if !product.is_finite() || product.abs() < RESIDUAL_IS_EXACT_FROM {
        return None;
    }
    (a.mul_add(b, -product) == 0.0).then_some(product)
}

/// `weight` as the `f32` constant a plan can hold, or `None` where no `f32`
/// is that value: a coefficient past `f32`'s range is not `inf`, and one
/// between two `f32`s is neither of them.
fn as_constant(weight: f64) -> Option<f32> {
    let constant = weight as f32;
    (f64::from(constant) == weight).then_some(constant)
}

/// One monomial key: either linear `(a, None)` or bilinear `(a, Some(b))` with
/// `a <= b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Monomial {
    pub left: EClassId,
    pub right: Option<EClassId>,
}

impl Monomial {
    const ZERO: Self = Self {
        left: EClassId(0),
        right: None,
    };

    #[must_use]
    pub const fn linear(a: EClassId) -> Self {
        Self {
            left: a,
            right: None,
        }
    }

    #[must_use]
    pub fn bilinear(a: EClassId, b: EClassId) -> Self {
        if a <= b {
            Self {
                left: a,
                right: Some(b),
            }
        } else {
            Self {
                left: b,
                right: Some(a),
            }
        }
    }

    /// If `factor` divides this monomial, return the residual factor (`None` = 1,
    /// `Some(other)` = `other`).
    #[must_use]
    pub fn divide(self, factor: EClassId) -> Option<Option<EClassId>> {
        match self.right {
            None if self.left == factor => Some(None),
            Some(r) if self.left == factor => Some(Some(r)),
            Some(r) if r == factor => Some(Some(self.left)),
            _ => None,
        }
    }
}

/// A canonical linear projection (covector) `bias + Σ_{i < len} w_i · x_i`,
/// sorted by basis class ID and invariant to associativity/commutativity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    pub bias: f64,
    weights: [(EClassId, f64); MAX_TERMS],
    len: u8,
}

impl Projection {
    /// The `(basis_class, weight)` pairs of this projection.
    #[must_use]
    pub fn weights(&self) -> &[(EClassId, f64)] {
        &self.weights[..usize::from(self.len)]
    }
}

/// Canonical bilinear / affine decomposition of an e-class, invariant to
/// associativity and commutativity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Decomposition {
    /// Basis leaf: `1.0 * self_class`.
    Basis,
    /// `bias + Σ_{i < len} terms[i].1 * terms[i].0`, sorted by [`Monomial`].
    Form {
        bias: f64,
        terms: [(Monomial, f64); MAX_TERMS],
        len: u8,
    },
    /// Degree > 2, non-finite, or exceeded `MAX_TERMS`.
    #[default]
    Unknown,
}

impl Decomposition {
    /// Pure finite constant `c`.
    #[must_use]
    pub fn constant(value: f64) -> Self {
        if !value.is_finite() {
            return Self::Unknown;
        }
        Self::Form {
            bias: value,
            terms: [(Monomial::ZERO, 0.0); MAX_TERMS],
            len: 0,
        }
    }

    fn materialize(self, class: EClassId) -> Self {
        match self {
            Self::Basis => {
                let mut terms = [(Monomial::ZERO, 0.0); MAX_TERMS];
                terms[0] = (Monomial::linear(class), 1.0);
                Self::Form {
                    bias: 0.0,
                    terms,
                    len: 1,
                }
            }
            other => other,
        }
    }

    /// Scale every term and the bias by `factor`.
    #[must_use]
    pub fn scale(self, factor: f64) -> Self {
        if !factor.is_finite() {
            return Self::Unknown;
        }
        if factor == 0.0 {
            return Self::constant(0.0);
        }
        let Self::Form { bias, terms, len } = self else {
            return Self::Unknown;
        };
        let Some(new_bias) = exact_product(bias, factor) else {
            return Self::Unknown;
        };
        let mut out = [(Monomial::ZERO, 0.0); MAX_TERMS];
        let mut out_len = 0usize;
        for &(m, w) in &terms[..usize::from(len)] {
            // Neither is zero, so an exact product is not either.
            let Some(nw) = exact_product(w, factor) else {
                return Self::Unknown;
            };
            out[out_len] = (m, nw);
            out_len += 1;
        }
        Self::Form {
            bias: new_bias,
            terms: out,
            len: out_len as u8,
        }
    }

    /// Add two materialized forms, merging identical monomials.
    #[must_use]
    pub fn add_forms(self, other: Self) -> Self {
        let (
            Self::Form {
                bias: ba,
                terms: ta,
                len: la,
            },
            Self::Form {
                bias: bb,
                terms: tb,
                len: lb,
            },
        ) = (self, other)
        else {
            return Self::Unknown;
        };
        let Some(bias) = exact_sum(ba, bb) else {
            return Self::Unknown;
        };
        let mut out = [(Monomial::ZERO, 0.0); MAX_TERMS];
        let mut out_len = 0usize;
        let (mut i, mut j) = (0usize, 0usize);
        let (na, nb) = (usize::from(la), usize::from(lb));
        while i < na || j < nb {
            let (mono, weight) = if j >= nb || (i < na && ta[i].0 < tb[j].0) {
                let pair = ta[i];
                i += 1;
                pair
            } else if i >= na || tb[j].0 < ta[i].0 {
                let pair = tb[j];
                j += 1;
                pair
            } else {
                let Some(sum) = exact_sum(ta[i].1, tb[j].1) else {
                    return Self::Unknown;
                };
                let m = ta[i].0;
                i += 1;
                j += 1;
                (m, sum)
            };
            if weight == 0.0 {
                continue;
            }
            if out_len >= MAX_TERMS {
                return Self::Unknown;
            }
            out[out_len] = (mono, weight);
            out_len += 1;
        }
        Self::Form {
            bias,
            terms: out,
            len: out_len as u8,
        }
    }

    /// Multiply two materialized forms up to degree 2 (constants × anything,
    /// or linear × linear → bilinear).
    #[must_use]
    pub fn mul_forms(self, other: Self) -> Self {
        let (
            Self::Form {
                bias: ba,
                terms: ta,
                len: la,
            },
            Self::Form {
                bias: bb,
                terms: tb,
                len: lb,
            },
        ) = (self, other)
        else {
            return Self::Unknown;
        };
        if la == 0 {
            return other.scale(ba);
        }
        if lb == 0 {
            return self.scale(bb);
        }
        // Only multiply linear × linear (all right == None) so degree stays <= 2.
        let na = usize::from(la);
        let nb = usize::from(lb);
        if ta[..na].iter().any(|(m, _)| m.right.is_some())
            || tb[..nb].iter().any(|(m, _)| m.right.is_some())
        {
            return Self::Basis;
        }
        // Start with constant * linear parts: ba * other + bb * self - ba * bb.
        let mut acc = other.scale(ba).add_forms(self.scale(bb));
        if ba != 0.0 && bb != 0.0 {
            let Some(twice_counted) = exact_product(ba, bb) else {
                return Self::Unknown;
            };
            acc = acc.add_forms(Self::constant(-twice_counted));
        }
        for &(ma, wa) in &ta[..na] {
            for &(mb, wb) in &tb[..nb] {
                // Neither weight is zero, so an exact product is not either.
                let Some(w) = exact_product(wa, wb) else {
                    return Self::Unknown;
                };
                let mut single = [(Monomial::ZERO, 0.0); MAX_TERMS];
                single[0] = (Monomial::bilinear(ma.left, mb.left), w);
                acc = acc.add_forms(Self::Form {
                    bias: 0.0,
                    terms: single,
                    len: 1,
                });
                if matches!(acc, Self::Unknown) {
                    return Self::Basis;
                }
            }
        }
        acc
    }

    /// If this decomposition is a linear projection `bias + Σ w_i · x_i` (no
    /// bilinear terms), return it as a [`Projection`] for downstream
    /// representation selection and target lowering.
    #[must_use]
    pub fn projection(&self) -> Option<Projection> {
        let Self::Form { bias, terms, len } = *self else {
            return None;
        };
        let n = usize::from(len);
        let mut weights = [(EClassId(0), 0.0); MAX_TERMS];
        for (slot, &(m, w)) in terms[..n].iter().enumerate() {
            if m.right.is_some() {
                return None;
            }
            weights[slot] = (m.left, w);
        }
        Some(Projection { bias, weights, len })
    }

    /// Merge two facts on `EGraph::union`: prefer a richer `Form` over `Basis`
    /// or `Unknown`.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Form { .. }, Self::Unknown | Self::Basis) => self,
            (Self::Unknown | Self::Basis, Self::Form { .. }) => other,
            (Self::Basis, Self::Unknown) | (Self::Unknown, Self::Basis) => Self::Basis,
            (Self::Form { len: la, .. }, Self::Form { len: lb, .. }) => {
                if lb > la {
                    other
                } else {
                    self
                }
            }
            (Self::Basis, Self::Basis) => Self::Basis,
            (Self::Unknown, Self::Unknown) => Self::Unknown,
        }
    }
}

/// Compact 4-byte handle stored per e-class in `SaturationColumns`:
/// `0 = Unknown`, `1 = Basis`, `k >= 2` indexes `DecompositionPool::forms[k - 2]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecompositionSlot(u32);

#[derive(Clone, Copy, Debug, PartialEq)]
struct FormData {
    bias: f64,
    terms: [(Monomial, f64); MAX_TERMS],
    len: u8,
}

/// Side pool holding non-trivial [`Decomposition::Form`] payloads so leaf and
/// unknown e-classes pay only 4 bytes in `SaturationColumns`.
#[derive(Clone, Default)]
pub(crate) struct DecompositionPool {
    forms: Vec<FormData>,
}

impl DecompositionPool {
    #[inline]
    pub(crate) fn insert(&mut self, decomp: Decomposition) -> DecompositionSlot {
        match decomp {
            Decomposition::Unknown => DecompositionSlot(0),
            Decomposition::Basis => DecompositionSlot(1),
            Decomposition::Form { bias, terms, len } => {
                let idx = u32::try_from(self.forms.len()).expect("decomposition pool overflow");
                self.forms.push(FormData { bias, terms, len });
                DecompositionSlot(idx + 2)
            }
        }
    }

    #[inline]
    pub(crate) fn get(&self, slot: DecompositionSlot) -> Decomposition {
        match slot.0 {
            0 => Decomposition::Unknown,
            1 => Decomposition::Basis,
            k => {
                let f = self.forms[(k - 2) as usize];
                Decomposition::Form {
                    bias: f.bias,
                    terms: f.terms,
                    len: f.len,
                }
            }
        }
    }

    #[inline]
    pub(crate) fn merge(&self, a: DecompositionSlot, b: DecompositionSlot) -> DecompositionSlot {
        match (a.0, b.0) {
            (x, y) if x == y => a,
            (_, 0) => a,
            (0, _) => b,
            (2.., 1) => a,
            (1, 2..) => b,
            (x, y) => {
                if self.forms[(y - 2) as usize].len > self.forms[(x - 2) as usize].len {
                    b
                } else {
                    a
                }
            }
        }
    }
}

/// Compute the initial [`Decomposition`] of an e-node from its children's facts.
pub(crate) fn eval_node(node: &ENode, child: impl Fn(EClassId) -> Decomposition) -> Decomposition {
    let mat = |c: EClassId| child(c).materialize(c);
    match *node {
        ENode::Const(Lit::Real(v)) => Decomposition::constant(f64::from(v)),
        ENode::Op { op, children } => match (op, children.as_ref()) {
            (OpKind::Neg, &[a]) => mat(a).scale(-1.0),
            (OpKind::Add, &[a, b]) => mat(a).add_forms(mat(b)),
            (OpKind::Sub, &[a, b]) => mat(a).add_forms(mat(b).scale(-1.0)),
            (OpKind::Mul, &[a, b]) => mat(a).mul_forms(mat(b)),
            (OpKind::MulAdd, &[a, b, c]) => mat(a).mul_forms(mat(b)).add_forms(mat(c)),
            (OpKind::NegMulAdd, &[a, b, c]) => {
                mat(c).add_forms(mat(a).mul_forms(mat(b)).scale(-1.0))
            }
            _ => Decomposition::Basis,
        },
        _ => Decomposition::Basis,
    }
}

/// Rank-1 bilinear / common-factor factoring over an e-class's canonical
/// [`Decomposition`]: when `bias == 0` and a common factor `f` divides every
/// term (`>= 2` terms, at least one bilinear), emit `f * residual`.
///
/// This is algebraic common-factor factoring, not general Ashenhurst–Curtis
/// functional decomposition.
pub struct FactorDecomposition;

impl FactorDecomposition {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for FactorDecomposition {
    fn default() -> Self {
        Self
    }
}

fn try_bilinear_cut(graph: &EGraph, bias: f64, terms: &[(Monomial, f64)]) -> Option<RewriteAction> {
    if bias != 0.0 || terms.len() < 2 {
        return None;
    }
    // Only fire when at least one term is bilinear (`X * Y + X` → `X * (Y + 1)`).
    if !terms.iter().any(|(m, _)| m.right.is_some()) {
        return None;
    }
    // Canonicalize each monomial's classes and collect candidate common factors
    // from the first term.
    let mut canon = [(Monomial::ZERO, 0.0); MAX_TERMS];
    for (slot, &(m, w)) in terms.iter().enumerate() {
        let m = match m.right {
            None => Monomial::linear(graph.find(m.left)),
            Some(r) => Monomial::bilinear(graph.find(m.left), graph.find(r)),
        };
        canon[slot] = (m, w);
    }
    let first = canon[0].0;
    let candidates = [Some(first.left), first.right];
    for factor in candidates.into_iter().flatten() {
        let mut residuals = [(None::<EClassId>, 0.0); MAX_TERMS];
        let mut all_divide = true;
        for (slot, &(m, w)) in canon[..terms.len()].iter().enumerate() {
            if let Some(res) = m.divide(factor) {
                residuals[slot] = (res, w);
            } else {
                all_divide = false;
                break;
            }
        }
        if !all_divide {
            continue;
        }
        let mut p = PlanBuilder::default();
        let mut sum: Option<HeadRef> = None;
        for &(res, w) in &residuals[..terms.len()] {
            let term = match res {
                None => p.constant(as_constant(w)?),
                Some(c) if w == 1.0 => HeadRef::Class(c),
                Some(c) if w == -1.0 => p.op(OpKind::Neg, vec![HeadRef::Class(c)]),
                Some(c) => {
                    let cw = p.constant(as_constant(w)?);
                    p.op(OpKind::Mul, vec![cw, HeadRef::Class(c)])
                }
            };
            sum = Some(match sum {
                None => term,
                Some(acc) => p.op(OpKind::Add, vec![acc, term]),
            });
        }
        let residual = sum?;
        let root = p.op(OpKind::Mul, vec![HeadRef::Class(factor), residual]);
        return Some(RewriteAction::Plan(p.finish(root)));
    }
    None
}

impl Rewrite for FactorDecomposition {
    fn name(&self) -> &str {
        "factor-decomposition"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[OpKind::Add, OpKind::Sub, OpKind::MulAdd, OpKind::NegMulAdd])
    }

    fn apply(&self, graph: &EGraph, site: EClassId, node: &ENode) -> Option<RewriteAction> {
        if !matches!(
            node,
            ENode::Op {
                op: OpKind::Add | OpKind::Sub | OpKind::MulAdd | OpKind::NegMulAdd,
                ..
            }
        ) {
            return None;
        }
        let Decomposition::Form { bias, terms, len } = graph.decomposition(site) else {
            return None;
        };
        try_bilinear_cut(graph, bias, &terms[..usize::from(len)])
    }
}

/// Rules powered by e-class [`Decomposition`] facts.
#[must_use]
pub fn decomposition_rules() -> Vec<Box<dyn Rewrite>> {
    vec![FactorDecomposition::new()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{Admits, Parameter, UniformDecl, UniformIdentity};
    use crate::search::egraph::{Budget, Optimizer, RuleSet, Saturation};

    static R_PARAM: Parameter = Parameter {
        of: "luma",
        name: "r",
        admits: Admits::Count([0, 255]),
        stage: crate::ir::arena::BindingStage::Frame,
    };
    static G_PARAM: Parameter = Parameter {
        of: "luma",
        name: "g",
        admits: Admits::Count([0, 255]),
        stage: crate::ir::arena::BindingStage::Frame,
    };
    static B_PARAM: Parameter = Parameter {
        of: "luma",
        name: "b",
        admits: Admits::Count([0, 255]),
        stage: crate::ir::arena::BindingStage::Frame,
    };

    #[test]
    fn factors_bilinear_x_times_y_plus_x_into_x_times_y_plus_one() {
        let mut g = Saturation::over(RuleSet::new(decomposition_rules()));
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let xy = g.add(ENode::apply(OpKind::Mul, &[x, y]));
        let expr = g.add(ENode::apply(OpKind::Add, &[xy, x]));

        let mut opt = Optimizer::production_with_rules(RuleSet::new(decomposition_rules()))
            .budget(Budget::Applications(8));
        opt.saturate_term(&mut g);

        // `expr` now contains `Mul(x, Add(1, y))` (or `Mul(x, Add(y, 1))`)!
        let has_factored_mul = g.graph().nodes(g.find(expr)).any(|n| {
            let ENode::Op {
                op: OpKind::Mul,
                children,
            } = n
            else {
                return false;
            };
            let &[lhs, _rhs] = children.as_ref() else {
                return false;
            };
            g.find(lhs) == g.find(x)
        });
        assert!(
            has_factored_mul,
            "expected X * Y + X to factor into X * (Y + 1)"
        );
    }

    /// The factored alternatives of `expr`: each `Mul(x, _)` in its class.
    fn factored(g: &Saturation, expr: EClassId, x: EClassId) -> usize {
        g.graph()
            .nodes(g.find(expr))
            .filter(|n| {
                let ENode::Op {
                    op: OpKind::Mul,
                    children,
                } = n
                else {
                    return false;
                };
                matches!(children.as_ref(), &[lhs, _] if g.find(lhs) == g.find(x))
            })
            .count()
    }

    fn saturated(g: &mut Saturation) {
        let mut opt = Optimizer::production_with_rules(RuleSet::new(decomposition_rules()))
            .budget(Budget::Applications(8));
        opt.saturate_term(g);
    }

    /// A coefficient that cancels only after rounding is not zero: in
    /// `((2^60·xy + xy) - 2^60·xy) + xz + x` the `xy` term weighs one. A form
    /// that lost it would factor to `x·(1 + z)` and be unioned with the sum,
    /// which is 3 and not 2 at `(1, 1, 1)`. An inexact step is `Unknown`.
    #[test]
    fn a_coefficient_that_would_round_away_leaves_the_class_unknown() {
        let mut g = Saturation::over(RuleSet::new(decomposition_rules()));
        let [x, y, z] = [0, 1, 2].map(|v| g.add(ENode::Var(v)));
        let big = g.add(ENode::constant(2.0f32.powi(60)));
        let xy = g.add(ENode::apply(OpKind::Mul, &[x, y]));
        let xz = g.add(ENode::apply(OpKind::Mul, &[x, z]));
        let big_xy = g.add(ENode::apply(OpKind::Mul, &[big, xy]));
        let inflated = g.add(ENode::apply(OpKind::Add, &[big_xy, xy]));
        let cancelled = g.add(ENode::apply(OpKind::Sub, &[inflated, big_xy]));
        let with_xz = g.add(ENode::apply(OpKind::Add, &[cancelled, xz]));
        let expr = g.add(ENode::apply(OpKind::Add, &[with_xz, x]));

        assert_eq!(g.decomposition(inflated), Decomposition::Unknown);
        assert_eq!(g.decomposition(expr), Decomposition::Unknown);
        saturated(&mut g);
        assert_eq!(factored(&g, expr, x), 0, "a term was dropped and factored");
    }

    /// A weight no `f32` holds is not emitted as the nearest one: `2^200`
    /// is finite here and `inf` as a constant, which would make
    /// `2^100·(2^100·x) + x·y` infinite at every `x`.
    #[test]
    fn a_weight_past_the_constants_range_is_not_factored() {
        let mut g = Saturation::over(RuleSet::new(decomposition_rules()));
        let [x, y] = [0, 1].map(|v| g.add(ENode::Var(v)));
        let big = g.add(ENode::constant(2.0f32.powi(100)));
        let scaled = g.add(ENode::apply(OpKind::Mul, &[big, x]));
        let twice = g.add(ENode::apply(OpKind::Mul, &[scaled, big]));
        let xy = g.add(ENode::apply(OpKind::Mul, &[x, y]));
        let expr = g.add(ENode::apply(OpKind::Add, &[twice, xy]));

        saturated(&mut g);
        assert_eq!(factored(&g, expr, x), 0, "an infinite constant was planned");
    }

    #[test]
    fn exact_arithmetic_declines_what_it_would_round() {
        assert_eq!(exact_sum(2.0f64.powi(40), 1.0), Some(2.0f64.powi(40) + 1.0));
        // `2^60 + 1` needs 61 bits: the sum that lost the review's coefficient.
        assert_eq!(exact_sum(2.0f64.powi(60), 1.0), None);
        assert_eq!(exact_sum(f64::MAX, f64::MAX), None);
        assert_eq!(exact_product(3.0, 0.0), Some(0.0));
        assert_eq!(
            exact_product(2.0f64.powi(100), 2.0f64.powi(100)),
            Some(2.0f64.powi(200))
        );
        assert_eq!(exact_product(2.0f64.powi(-600), 2.0f64.powi(-600)), None);
        assert_eq!(exact_product(1.0 + f64::EPSILON, 1.0 + f64::EPSILON), None);
        assert_eq!(as_constant(0.5), Some(0.5));
        assert_eq!(as_constant(2.0f64.powi(200)), None);
        assert_eq!(as_constant(1.0 + f64::EPSILON), None);
    }

    #[test]
    fn discovers_canonical_inner_product_and_bounds_regardless_of_order() {
        let mut g = Saturation::over(RuleSet::new(decomposition_rules()));
        let r = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&R_PARAM),
            default: None,
        }));
        let g_ch = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&G_PARAM),
            default: None,
        }));
        let b = g.add(ENode::Uniform(UniformDecl {
            id: UniformIdentity::of(&B_PARAM),
            default: None,
        }));
        let c54 = g.add(ENode::constant(54.0));
        let c184 = g.add(ENode::constant(184.0));
        let c18 = g.add(ENode::constant(18.0));

        // Two different parenthesizations/orders of the same linear projection.
        let tb = g.add(ENode::apply(OpKind::Mul, &[c18, b]));
        let tr = g.add(ENode::apply(OpKind::Mul, &[r, c54]));
        let tg = g.add(ENode::apply(OpKind::Mul, &[c184, g_ch]));
        let ab = g.add(ENode::apply(OpKind::Add, &[tb, tr]));
        let order_a = g.add(ENode::apply(OpKind::Add, &[ab, tg]));
        let gb = g.add(ENode::apply(OpKind::Add, &[tg, tb]));
        let order_b = g.add(ENode::apply(OpKind::Add, &[tr, gb]));

        let proj_a = g.decomposition(order_a).projection().expect("projection");
        let proj_b = g.decomposition(order_b).projection().expect("projection");
        assert_eq!(proj_a, proj_b);
        assert_eq!(proj_a.bias, 0.0);
        assert_eq!(proj_a.weights().len(), 3);
        // Every basis leaf retains its proven integer Enclosure for lower layers.
        for &(class, _) in proj_a.weights() {
            let enc = g.enclosure(class);
            assert!(enc.integral && enc.lo == 0.0 && enc.hi == 255.0);
        }
    }
}
