//! E-class bilinear / affine value-cut decomposition and factoring
//! (`FactorDecomposition`).
//!
//! Each e-class carries a canonical [`Decomposition`]:
//! `bias + Σ_{i < len} coeff_i · (left_i · right_i)` (with `right_i = None` for
//! linear terms `coeff_i · left_i`, and `left_i <= right_i` for bilinear
//! products `coeff_i · left_i · right_i`), invariant to associativity and
//! commutativity.
//!
//! One denotation handles both:
//! 1. **Rank-1 bilinear / Ashenhurst–Curtis factorization:** when a common
//!    factor `f` divides every term (e.g. `X * Y + X` or `(X * Z + X) + X * Y`),
//!    factor out `f · residual` in one step without A/C tree blowup.
//! 2. **Packed 8-bit inner product (`UDot` / `IDot` / `UIDot`):** when a 2–4
//!    term linear form has proven 8-bit integer basis leaves (from
//!    [`super::enclosure::Enclosure`]) and exact 8-bit integer weights, propose
//!    the exact hardware dot-product instruction directly into the e-class.

use super::fold_rules::{HeadRef, PlanBuilder};
use super::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};
use pixelflow_ir::{Lit, OpKind, ShiftCount};

/// Maximum number of canonical terms tracked in a [`Decomposition`].
pub const MAX_TERMS: usize = 4;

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
        let new_bias = bias * factor;
        if !new_bias.is_finite() {
            return Self::Unknown;
        }
        let mut out = [(Monomial::ZERO, 0.0); MAX_TERMS];
        let mut out_len = 0usize;
        for &(m, w) in &terms[..usize::from(len)] {
            let nw = w * factor;
            if !nw.is_finite() {
                return Self::Unknown;
            }
            if nw != 0.0 {
                out[out_len] = (m, nw);
                out_len += 1;
            }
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
        let bias = ba + bb;
        if !bias.is_finite() {
            return Self::Unknown;
        }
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
                let sum = ta[i].1 + tb[j].1;
                let m = ta[i].0;
                i += 1;
                j += 1;
                (m, sum)
            };
            if !weight.is_finite() {
                return Self::Unknown;
            }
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
            acc = acc.add_forms(Self::constant(-(ba * bb)));
        }
        for &(ma, wa) in &ta[..na] {
            for &(mb, wb) in &tb[..nb] {
                let w = wa * wb;
                if !w.is_finite() {
                    return Self::Unknown;
                }
                if w == 0.0 {
                    continue;
                }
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
            (OpKind::NegMulAdd, &[a, b, c]) => mat(c).add_forms(mat(a).mul_forms(mat(b)).scale(-1.0)),
            _ => Decomposition::Basis,
        },
        _ => Decomposition::Basis,
    }
}

/// Factor an e-class using its canonical [`Decomposition`] and
/// [`super::enclosure::Enclosure`]:
///
/// 1. **Rank-1 bilinear cut:** if `bias == 0` and a common factor `f` divides
///    every term (`>= 2` terms, at least one bilinear), emit `f * residual`.
/// 2. **Packed 8-bit inner product:** if 2–4 linear terms have proven 8-bit
///    integer operands and exact 8-bit integer weights, emit `UDot`/`IDot`/`UIDot`.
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

fn try_bilinear_cut(
    graph: &EGraph,
    bias: f64,
    terms: &[(Monomial, f64)],
) -> Option<RewriteAction> {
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
                None => p.constant(w as f32),
                Some(c) if w == 1.0 => HeadRef::Class(c),
                Some(c) if w == -1.0 => p.op(OpKind::Neg, vec![HeadRef::Class(c)]),
                Some(c) => {
                    let cw = p.constant(w as f32);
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

fn try_packed_dot(
    graph: &EGraph,
    bias: f64,
    terms: &[(Monomial, f64)],
) -> Option<RewriteAction> {
    let n = terms.len();
    if !(2..=4).contains(&n) || !bias.is_finite() {
        return None;
    }
    let mut canon = [(EClassId(0), 0.0); 4];
    let mut all_v_u8 = true;
    let mut all_v_i8 = true;
    let mut all_w_u8 = true;
    let mut all_w_i8 = true;
    for (slot, &(m, w)) in terms.iter().enumerate() {
        if m.right.is_some() || !w.is_finite() || w.fract() != 0.0 {
            return None;
        }
        let root = graph.find(m.left);
        if canon[..slot].iter().any(|&(prev, _)| prev == root) {
            return None;
        }
        let enc = graph.enclosure(root);
        if !enc.is_finite_ordered() || !enc.integral || enc.abs_error != 0.0 {
            return None;
        }
        all_v_u8 &= enc.lo >= 0.0 && enc.hi <= 255.0;
        all_v_i8 &= enc.lo >= -128.0 && enc.hi <= 127.0;
        all_w_u8 &= (0.0..=255.0).contains(&w);
        all_w_i8 &= (-128.0..=127.0).contains(&w);
        canon[slot] = (root, w);
    }

    let (dot_op, v_signed, w_signed, swap_args) = if all_v_u8 && all_w_u8 {
        (OpKind::UDot, false, false, false)
    } else if all_v_i8 && all_w_i8 {
        (OpKind::IDot, true, true, false)
    } else if all_v_u8 && all_w_i8 {
        (OpKind::UIDot, false, true, false)
    } else if all_v_i8 && all_w_u8 {
        (OpKind::UIDot, true, false, true)
    } else {
        return None;
    };

    let mut p = PlanBuilder::default();
    let mask_byte = v_signed.then(|| p.lit(Lit::Int(255)));
    let mut packed_v: Option<HeadRef> = None;
    let mut weight_bytes = [0u8; 4];

    for (lane, &(class, w)) in canon[..n].iter().enumerate() {
        weight_bytes[lane] = if w_signed { (w as i8) as u8 } else { w as u8 };
        let mut lane_val = p.op(OpKind::TruncToInt, vec![HeadRef::Class(class)]);
        if let Some(mask) = mask_byte {
            lane_val = p.op(OpKind::BitAnd, vec![lane_val, mask]);
        }
        if lane > 0 {
            let count = ShiftCount::from_literal((lane * 8) as f32)?;
            lane_val = p.shl(lane_val, count);
        }
        packed_v = Some(match packed_v {
            None => lane_val,
            Some(acc) => p.op(OpKind::BitOr, vec![acc, lane_val]),
        });
    }

    let packed_v = packed_v?;
    let packed_w = p.lit(Lit::Int(u32::from_le_bytes(weight_bytes) as i32));
    let zero = p.lit(Lit::Int(0));
    let (lhs, rhs) = if swap_args {
        (packed_w, packed_v)
    } else {
        (packed_v, packed_w)
    };
    let dot = p.op(dot_op, vec![zero, lhs, rhs]);
    let mut root = p.op(OpKind::IntToFloat, vec![dot]);
    if bias != 0.0 {
        let b = p.constant(bias as f32);
        root = p.op(OpKind::Add, vec![root, b]);
    }
    Some(RewriteAction::Plan(p.finish(root)))
}

impl Rewrite for FactorDecomposition {
    fn name(&self) -> &str {
        "factor-decomposition"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[
            OpKind::Add,
            OpKind::Sub,
            OpKind::MulAdd,
            OpKind::NegMulAdd,
        ])
    }

    fn apply(&self, graph: &EGraph, site: EClassId, _node: &ENode) -> Option<RewriteAction> {
        let Decomposition::Form { bias, terms, len } = graph.decomposition(site) else {
            return None;
        };
        let slice = &terms[..usize::from(len)];
        try_bilinear_cut(graph, bias, slice).or_else(|| try_packed_dot(graph, bias, slice))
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
    use crate::egraph::{Budget, Optimizer, RuleSet, Saturation};
    use pixelflow_ir::arena::{Admits, Parameter, UniformDecl, UniformIdentity};

    static R_PARAM: Parameter = Parameter {
        of: "luma",
        name: "r",
        admits: Admits::Count([0, 255]),
    };
    static G_PARAM: Parameter = Parameter {
        of: "luma",
        name: "g",
        admits: Admits::Count([0, 255]),
    };
    static B_PARAM: Parameter = Parameter {
        of: "luma",
        name: "b",
        admits: Admits::Count([0, 255]),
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

    #[test]
    fn discovers_udot_from_unrolled_scalar_luma_in_any_order() {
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

        // Scrambled order and association: `(18*b + 54*r) + 184*g`.
        let tb = g.add(ENode::apply(OpKind::Mul, &[c18, b]));
        let tr = g.add(ENode::apply(OpKind::Mul, &[r, c54]));
        let tg = g.add(ENode::apply(OpKind::Mul, &[c184, g_ch]));
        let sum1 = g.add(ENode::apply(OpKind::Add, &[tb, tr]));
        let luma = g.add(ENode::apply(OpKind::Add, &[sum1, tg]));

        let mut opt = Optimizer::production_with_rules(RuleSet::new(decomposition_rules()))
            .budget(Budget::Applications(8));
        opt.saturate_term(&mut g);

        let has_udot = g.graph().nodes(g.find(luma)).any(|n| {
            let ENode::Op {
                op: OpKind::IntToFloat,
                children,
            } = n
            else {
                return false;
            };
            let &[dot_class] = children.as_ref() else {
                return false;
            };
            g.graph()
                .nodes(dot_class)
                .any(|m| matches!(m, ENode::Op { op: OpKind::UDot, .. }))
        });
        assert!(has_udot, "expected FactorDecomposition to propose OpKind::UDot");
    }
}
