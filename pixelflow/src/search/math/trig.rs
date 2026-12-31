//! Trigonometric identities derived from angle addition formulas.
//!
//! The core insight: most trig identities derive from just two formulas:
//! - sin(a + b) = sin(a)cos(b) + cos(a)sin(b)
//! - cos(a + b) = cos(a)cos(b) - sin(a)sin(b)
//!
//! Combined with canonicalization (a - b → a + neg(b)) and the Parity trait
//! (sin is odd, cos is even), we get:
//! - sin(a - b) via canonicalization then angle addition
//! - sin(2a) = sin(a + a) when e-graph sees a + a
//! - cos(2a) variants from angle addition + Pythagorean
//!
//! The Pythagorean identity sin²(x) + cos²(x) = 1 is explicit (not derivable).
//!
//! Deep connection: These rules ARE the exponential Homomorphism rules via
//! Euler's identity e^(ix) = cos(x) + i·sin(x). The angle addition formulas
//! are just the real/imaginary parts of e^(i(a+b)) = e^(ia) · e^(ib).

use std::marker::PhantomData;

use super::bindings::{squares, unary_members};
use crate::arena_pat;
use crate::ir::OpKind;
use crate::ir::arena::{ExprArena, ExprId};
use crate::search::egraph::decision::binding;
use crate::search::egraph::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};

// ============================================================================
// AngleAddition Trait
// ============================================================================

/// The sign of the second term in an angle addition formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

/// Expansion coefficients for angle addition formulas.
///
/// f(a + b) = term1_op1(a) * term1_op2(b) + sign * term2_op1(a) * term2_op2(b)
#[derive(Debug, Clone, Copy)]
pub struct AngleExpansion {
    /// First term: op1(a) * op2(b)
    pub term1_op1: OpKind,
    pub term1_op2: OpKind,
    /// Second term: sign * op1(a) * op2(b)
    pub term2_op1: OpKind,
    pub term2_op2: OpKind,
    pub term2_sign: Sign,
}

/// Angle addition formulas for trig functions.
///
/// Implementing this trait derives the rule:
/// f(a + b) → term1_op1(a)*term1_op2(b) + sign*term2_op1(a)*term2_op2(b)
pub trait AngleAddition: Send + Sync {
    /// The trig operation (sin or cos).
    fn op() -> OpKind;
    /// The expansion formula.
    fn expansion() -> AngleExpansion;
}

// ============================================================================
// AngleAddition Declarations
// ============================================================================

/// sin(a + b) = sin(a)cos(b) + cos(a)sin(b)
pub struct SinAngleAddition;

impl AngleAddition for SinAngleAddition {
    fn op() -> OpKind {
        OpKind::Sin
    }
    fn expansion() -> AngleExpansion {
        AngleExpansion {
            term1_op1: OpKind::Sin,
            term1_op2: OpKind::Cos,
            term2_op1: OpKind::Cos,
            term2_op2: OpKind::Sin,
            term2_sign: Sign::Plus,
        }
    }
}

/// cos(a + b) = cos(a)cos(b) - sin(a)sin(b)
pub struct CosAngleAddition;

impl AngleAddition for CosAngleAddition {
    fn op() -> OpKind {
        OpKind::Cos
    }
    fn expansion() -> AngleExpansion {
        AngleExpansion {
            term1_op1: OpKind::Cos,
            term1_op2: OpKind::Cos,
            term2_op1: OpKind::Sin,
            term2_op2: OpKind::Sin,
            term2_sign: Sign::Minus,
        }
    }
}

// ============================================================================
// Derived Rules
// ============================================================================

/// Rule for angle addition: Op(a + b) → expansion
///
/// Matches: Sin(Add(a, b)) or Cos(Add(a, b))
/// Creates: term1_op1(a)*term1_op2(b) +/- term2_op1(a)*term2_op2(b)
pub struct AngleAdditionRule<T: AngleAddition>(PhantomData<T>);

impl<T: AngleAddition> AngleAdditionRule<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: AngleAddition> Default for AngleAdditionRule<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: AngleAddition> Rewrite for AngleAdditionRule<T> {
    fn name(&self) -> &str {
        // Use a static string based on the op kind
        match T::op() {
            OpKind::Sin => "sin-angle-addition",
            OpKind::Cos => "cos-angle-addition",
            _ => "angle-addition",
        }
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::op())
    }

    fn apply(&self, graph: &EGraph, site: EClassId, node: &ENode) -> Option<RewriteAction> {
        self.scheduled(
            graph,
            binding::Member { class: site, node },
            binding::Order::FIRST,
        )
    }

    fn scheduled(
        &self,
        egraph: &EGraph,
        binding::Member { class: _, node }: binding::Member<'_>,
        order: binding::Order<'_>,
    ) -> Option<RewriteAction> {
        // Match: Op(Add(a, b))
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != T::op() {
            return None;
        }
        if children.len() != 1 {
            return None;
        }

        let arg = children[0];

        let choices = binding::Operand::Left(arg)
            .binary(egraph, OpKind::Add)
            .map(|(row, a, b)| {
                (row, {
                    let exp = T::expansion();
                    RewriteAction::AngleAddition {
                        term1_op1: exp.term1_op1,
                        term1_op2: exp.term1_op2,
                        term2_op1: exp.term2_op1,
                        term2_op2: exp.term2_op2,
                        term2_sign: exp.term2_sign,
                        a,
                        b,
                    }
                })
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un T::op(), (bin OpKind::Add, (var 0), (var 1))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        let exp = T::expansion();
        // term1: Mul(term1_op1(V0), term1_op2(V1))
        let term1 = arena_pat!(
            __a,
            bin OpKind::Mul,
            (un exp.term1_op1, (var 0)),
            (un exp.term1_op2, (var 1))
        );
        // term2: Mul(term2_op1(V0), term2_op2(V1))
        let term2 = arena_pat!(
            __a,
            bin OpKind::Mul,
            (un exp.term2_op1, (var 0)),
            (un exp.term2_op2, (var 1))
        );
        // Combine: Plus -> Add(term1, term2), Minus -> Sub(term1, term2)
        let combiner = match exp.term2_sign {
            Sign::Plus => OpKind::Add,
            Sign::Minus => OpKind::Sub,
        };
        Some(__a.push_binary(combiner, term1, term2))
    }
}

// ============================================================================
// Pythagorean Identity
// ============================================================================

/// Pythagorean identity: sin²(x) + cos²(x) → 1
///
/// This is an explicit rule that cannot be derived from angle addition.
/// Matches: Add(Mul(Sin(x), Sin(x)), Mul(Cos(y), Cos(y))) where x == y
pub struct Pythagorean;

impl Pythagorean {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for Pythagorean {
    fn name(&self) -> &str {
        "pythagorean"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Add)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        if node.op() != Some(OpKind::Add) {
            return None;
        }
        let (left, right) = node.binary_operands()?;
        // Every proof has the same result. Only existence matters.
        let same_angle = |lhs, rhs| {
            let arguments = |source, op| {
                squares(egraph, source)
                    .flat_map(move |(_, x)| unary_members(egraph, x, op))
                    .map(|(_, arg)| egraph.find(arg))
            };
            arguments(binding::Operand::Left(lhs), OpKind::Sin)
                .any(|x| arguments(binding::Operand::Right(rhs), OpKind::Cos).any(|y| x == y))
        };
        (same_angle(left, right) || same_angle(right, left))
            .then(|| RewriteAction::Create(ENode::constant(1.0)))
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Add(Mul(Sin(V0), Sin(V0)), Mul(Cos(V0), Cos(V0)))
        let sin_l = arena_pat!(__a, un OpKind::Sin, (var 0));
        let sin_r = arena_pat!(__a, un OpKind::Sin, (var 0));
        let sin_sq = __a.push_binary(OpKind::Mul, sin_l, sin_r);
        let cos_l = arena_pat!(__a, un OpKind::Cos, (var 0));
        let cos_r = arena_pat!(__a, un OpKind::Cos, (var 0));
        let cos_sq = __a.push_binary(OpKind::Mul, cos_l, cos_r);
        Some(__a.push_binary(OpKind::Add, sin_sq, cos_sq))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, cst 1.0))
    }
}

// ============================================================================
// Reverse Angle Addition (Product-to-Sum)
// ============================================================================

/// Reverse angle addition: sin(a)cos(b) + cos(a)sin(b) → sin(a + b)
///
/// This is the inverse of angle addition. Combined with the forward rule,
/// it allows the e-graph to discover double angle identities:
///   - sin(x)*cos(x) appears in sin(x)cos(x) + cos(x)sin(x) = 2*sin(x)*cos(x)
///   - reverse rule recognizes this as sin(x + x) = sin(2x)
///   - therefore sin(x)*cos(x) = sin(2x)/2
pub struct ReverseAngleAddition;

impl ReverseAngleAddition {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for ReverseAngleAddition {
    fn name(&self) -> &str {
        "reverse-angle-addition"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Add)
    }

    fn apply(&self, graph: &EGraph, site: EClassId, node: &ENode) -> Option<RewriteAction> {
        self.scheduled(
            graph,
            binding::Member { class: site, node },
            binding::Order::FIRST,
        )
    }

    fn scheduled(
        &self,
        graph: &EGraph,
        binding::Member { class: _, node }: binding::Member<'_>,
        order: binding::Order<'_>,
    ) -> Option<RewriteAction> {
        if node.op() != Some(OpKind::Add) {
            return None;
        }
        let (left, right) = node.binary_operands()?;
        if !graph.may_hold(left, OpKind::Mul) || !graph.may_hold(right, OpKind::Mul) {
            return None;
        }

        let choices = angle_terms(
            graph,
            binding::Operand::Left(left),
            [OpKind::Sin, OpKind::Cos],
        )
        .flat_map(|(lhs, [a, b])| {
            angle_terms(
                graph,
                binding::Operand::Right(right),
                [OpKind::Cos, OpKind::Sin],
            )
            .filter_map(move |(rhs, angles)| {
                if angles != [a, b] {
                    return None;
                }
                let row = binding::Inputs {
                    left_member: lhs.left_member,
                    right_member: rhs.right_member,
                    ordered: lhs.ordered * rhs.ordered,
                    swap_left: lhs.swap_left * rhs.ordered,
                    swap_right: lhs.ordered * rhs.swap_right,
                    swap_both: lhs.swap_left * rhs.swap_right,
                    ..Default::default()
                };
                Some((
                    row,
                    RewriteAction::ReverseAngleAddition {
                        trig_op: OpKind::Sin,
                        a,
                        b,
                    },
                ))
            })
        });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(
            arena_pat!(__a, bin OpKind::Add, (bin OpKind::Mul, (un OpKind::Sin, (var 0)), (un OpKind::Cos, (var 1))), (bin OpKind::Mul, (un OpKind::Cos, (var 0)), (un OpKind::Sin, (var 1)))),
        )
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un OpKind::Sin, (bin OpKind::Add, (var 0), (var 1))))
    }
}

/// Enumerate each product in member order and try the declared ports first.
/// Match the argument classes across both terms only after binding both angles.
fn angle_terms(
    graph: &EGraph,
    source: binding::Operand,
    [first, second]: [OpKind; 2],
) -> impl Iterator<Item = (binding::Inputs, [EClassId; 2])> + '_ {
    source
        .binary(graph, OpKind::Mul)
        .flat_map(move |(row, l, r)| {
            let swapped = binding::Inputs {
                ordered: 0,
                swap_left: u128::from(matches!(source, binding::Operand::Left(_))),
                swap_right: u128::from(matches!(source, binding::Operand::Right(_))),
                ..row
            };
            [(row, l, r), (swapped, r, l)]
                .into_iter()
                .flat_map(move |(row, x, y)| {
                    unary_members(graph, x, first).flat_map(move |(_, a)| {
                        let a = graph.find(a);
                        unary_members(graph, y, second).map(move |(_, b)| (row, [a, graph.find(b)]))
                    })
                })
        })
}

// ============================================================================
// Half Angle Product Identity
// ============================================================================

/// Half angle product: sin(x)*cos(x) → sin(x + x)/2 = sin(2x)/2
///
/// This rule directly handles the common case where we have sin(x)*cos(x)
/// with the same argument. It complements the reverse angle addition rule
/// which only fires on the full sum pattern.
///
/// Derivation:
///   sin(2x) = sin(x + x) = sin(x)cos(x) + cos(x)sin(x) = 2*sin(x)*cos(x)
///   Therefore: sin(x)*cos(x) = sin(2x)/2
pub struct HalfAngleProduct;

impl HalfAngleProduct {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for HalfAngleProduct {
    fn name(&self) -> &str {
        "half-angle-product"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Mul)
    }

    fn apply(&self, graph: &EGraph, site: EClassId, node: &ENode) -> Option<RewriteAction> {
        self.scheduled(
            graph,
            binding::Member { class: site, node },
            binding::Order::FIRST,
        )
    }

    fn scheduled(
        &self,
        graph: &EGraph,
        binding::Member { class: _, node }: binding::Member<'_>,
        order: binding::Order<'_>,
    ) -> Option<RewriteAction> {
        if node.op() != Some(OpKind::Mul) {
            return None;
        }
        let (left, right) = node.binary_operands()?;
        let pairs = |first, second, orientation: binding::Inputs| {
            unary_members(graph, left, first).flat_map(move |(left_member, a)| {
                let x = graph.find(a);
                unary_members(graph, right, second).map(move |(right_member, b)| {
                    if graph.find(b) != x {
                        return None;
                    }
                    let row = binding::Inputs {
                        left_member,
                        right_member,
                        ..orientation
                    };
                    Some((row, RewriteAction::HalfAngleProduct { x }))
                })
            })
        };
        let ordered = binding::Inputs {
            ordered: 1,
            ..Default::default()
        };
        let swapped = binding::Inputs {
            swap_root: 1,
            ..Default::default()
        };
        // Preserve the old priority of the first pair in each orientation,
        // including when the first ordered pair fails its equality check.
        let mut direct = pairs(OpKind::Sin, OpKind::Cos, ordered);
        let mut reverse = pairs(OpKind::Cos, OpKind::Sin, swapped);
        let heads = [direct.next(), reverse.next()];
        let choices = heads
            .into_iter()
            .flatten()
            .chain(direct)
            .chain(reverse)
            .flatten();
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Mul, (un OpKind::Sin, (var 0)), (un OpKind::Cos, (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(
            arena_pat!(__a, bin OpKind::Div, (un OpKind::Sin, (bin OpKind::Add, (var 0), (var 0))), (cst 2.0)),
        )
    }
}

// ============================================================================
// Rule Collection
// ============================================================================

/// All trigonometric rules.
///
/// The rules work together to discover double angle identities:
///   - Forward angle addition: sin(x + x) → sin(x)cos(x) + cos(x)sin(x)
///   - Reverse angle addition: sin(a)cos(b) + cos(a)sin(b) → sin(a + b)
///   - Half angle product: sin(x)*cos(x) → sin(x + x)/2 (when a == b)
///
/// This means sin(x)*cos(x) and sin(2x)/2 end up in the same equivalence class
/// WITHOUT needing an explicit "double angle" rule.
#[must_use]
pub fn trig_rules() -> Vec<Box<dyn Rewrite>> {
    vec![
        // Angle addition formulas (forward direction)
        AngleAdditionRule::<SinAngleAddition>::new(),
        AngleAdditionRule::<CosAngleAddition>::new(),
        // Reverse angle addition (sum-to-product)
        ReverseAngleAddition::new(),
        // Half angle product (single product case)
        HalfAngleProduct::new(),
        // Pythagorean identity
        Pythagorean::new(),
    ]
}
