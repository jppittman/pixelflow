//! CPU instruction fusion rewrite rules.
//!
//! These rules encode knowledge about CPU instruction sets, not mathematical
//! identities. They transform patterns into fused instructions that execute
//! as a single operation on modern hardware.
//!
//! ## FMA (Fused Multiply-Add)
//! `a * b + c` → `muladd(a, b, c)` — single instruction on AVX2/NEON
//!
//! ## Negated FMA (Fused Multiply-Subtract)
//! `c - a * b` → `neg_mul_add(a, b, c)` — single instruction (`FMLS` / `vfnmadd`)
//!
//! ## Absolute difference and absolute comparison
//! `|a - b|` → `abs_diff(a, b)` and `|a| > |b|` → `abs_gt(a, b)` (with `<`,
//! `<=`, `>=`) — single instructions on aarch64 (`FABD`, `FACGT`, `FACGE`)
//!
//! ## Reciprocal Square Root (rsqrt)
//! `1 / sqrt(x)` → `rsqrt(x)` — fast approximate on x86 (rsqrtps/vrsqrtps)
//!

use crate::arena_pat;
use crate::ir::OpKind;
use crate::ir::arena::{ExprArena, ExprId};
use crate::search::egraph::decision::binding;
use crate::search::egraph::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};

// ============================================================================
// FMA Fusion
// ============================================================================

/// Fused Multiply-Add: a * b + c → muladd(a, b, c)
///
/// Modern CPUs (AVX2, ARM NEON) have single-instruction FMA.
/// This reduces latency and improves numerical precision (one rounding).
pub struct FmaFusion;

impl FmaFusion {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for FmaFusion {
    fn default() -> Self {
        Self
    }
}

impl Rewrite for FmaFusion {
    fn name(&self) -> &str {
        "fma-fusion"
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
        egraph: &EGraph,
        binding::Member { class: _, node }: binding::Member<'_>,
        order: binding::Order<'_>,
    ) -> Option<RewriteAction> {
        // Match: Add(Mul(a, b), c)
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != OpKind::Add {
            return None;
        }
        if children.len() != 2 {
            return None;
        }

        let left = children[0];
        let right = children[1];

        let product = |source: binding::Operand, addend| {
            source.binary(egraph, OpKind::Mul).map(move |(row, a, b)| {
                let fused = ENode::apply(OpKind::MulAdd, &[a, b, addend]);
                (row, RewriteAction::Create(fused))
            })
        };
        let choices = product(binding::Operand::Left(left), right)
            .chain(product(binding::Operand::Swapped(right), left));
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Add, (bin OpKind::Mul, (var 0), (var 1)), (var 2)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, tern OpKind::MulAdd, (var 0), (var 1), (var 2)))
    }
}

// ============================================================================
// Negated FMA Fusion
// ============================================================================

/// Fused Negative Multiply-Add: `c - a * b` → `neg_mul_add(a, b, c)`.
///
/// Modern CPUs (`FMLS` on NEON, `VFNMADD231PS` on AVX2/AVX-512) and GPU
/// shaders (`fma(-(a), b, c)`) compute `c - a * b` with one rounding and no
/// separate negation instruction.
pub(crate) struct NegFmaFusion;

impl NegFmaFusion {
    #[must_use]
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for NegFmaFusion {
    fn default() -> Self {
        Self
    }
}

impl Rewrite for NegFmaFusion {
    fn name(&self) -> &str {
        "neg-fma-fusion"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Sub)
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
        // Match: Sub(c, Mul(a, b))
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != OpKind::Sub || children.len() != 2 {
            return None;
        }

        let minuend = children[0];
        let subtrahend = children[1];

        let choices = binding::Operand::Right(subtrahend)
            .binary(egraph, OpKind::Mul)
            .map(move |(row, a, b)| {
                let fused = ENode::apply(OpKind::NegMulAdd, &[a, b, minuend]);
                (row, RewriteAction::Create(fused))
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Sub, (var 2), (bin OpKind::Mul, (var 0), (var 1))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, tern OpKind::NegMulAdd, (var 0), (var 1), (var 2)))
    }
}

// ============================================================================
// Absolute difference
// ============================================================================

/// Absolute difference: `|a - b|` → `abs_diff(a, b)`.
///
/// One instruction on aarch64 (`FABD`). A target without it emits the
/// subtract and the absolute value, and prices the op as those two, so the
/// form costs that target nothing either way.
pub(crate) struct AbsDiffFusion;

impl AbsDiffFusion {
    #[must_use]
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for AbsDiffFusion {
    fn name(&self) -> &str {
        "abs-diff-fusion"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Abs)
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
        // Match: Abs(Sub(a, b))
        let (OpKind::Abs, &[difference]) = (node.op()?, node.children_slice()) else {
            return None;
        };
        let choices = binding::Operand::Left(difference)
            .binary(egraph, OpKind::Sub)
            .map(|(row, a, b)| {
                let fused = ENode::apply(OpKind::AbsDiff, &[a, b]);
                (row, RewriteAction::Create(fused))
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un OpKind::Abs, (bin OpKind::Sub, (var 0), (var 1))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::AbsDiff, (var 0), (var 1)))
    }
}

// ============================================================================
// Absolute comparison
// ============================================================================

/// Absolute comparison: `|a| ? |b|` → `abs_?(a, b)`, one rule for each of the
/// four ordered predicates.
///
/// One instruction on aarch64 (`FACGT`/`FACGE`, operands swapped for the two
/// "less" predicates). Each predicate keeps its own op, because `Lt`/`Le` are
/// ordered on every target while `Gt`/`Ge` are unordered on x86: rewriting
/// `|a| < |b|` to `abs_gt(b, a)` would change what a NaN answers there.
///
/// The rule is its template and nothing more, so the matcher generated from
/// the template is the same rule; [`AbsBoundFusion`] is the guarded case of a
/// constant operand.
pub(crate) struct AbsCompareFusion {
    compare: OpKind,
    fused: OpKind,
    name: &'static str,
}

impl AbsCompareFusion {
    /// The four rules: one per ordered predicate.
    #[must_use]
    pub(crate) fn all() -> [Box<Self>; 4] {
        [
            (OpKind::Lt, "abs-lt-fusion"),
            (OpKind::Le, "abs-le-fusion"),
            (OpKind::Gt, "abs-gt-fusion"),
            (OpKind::Ge, "abs-ge-fusion"),
        ]
        .map(|(compare, name)| {
            let fused = magnitude_comparison(compare).expect("an ordered predicate");
            Box::new(Self {
                compare,
                fused,
                name,
            })
        })
    }
}

/// The comparison of magnitudes an ordered comparison of values becomes.
fn magnitude_comparison(compare: OpKind) -> Option<OpKind> {
    match compare {
        OpKind::Lt => Some(OpKind::AbsLt),
        OpKind::Le => Some(OpKind::AbsLe),
        OpKind::Gt => Some(OpKind::AbsGt),
        OpKind::Ge => Some(OpKind::AbsGe),
        _ => None,
    }
}

/// Whether `class` holds a constant that is its own magnitude: a real in
/// `[+0, +inf]`. A NaN is not (its magnitude clears the sign bit, and the bits
/// are what a lane holds), and a negative zero compares as `+0` but is left to
/// the general form.
fn is_own_magnitude(graph: &EGraph, class: EClassId) -> bool {
    graph
        .nodes(class)
        .filter_map(ENode::as_f32)
        .any(|v| v.to_bits() <= f32::INFINITY.to_bits())
}

impl Rewrite for AbsCompareFusion {
    fn name(&self) -> &str {
        self.name
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.compare)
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
        // Match: compare(Abs(a), Abs(b))
        let &[left, right] = node.children_slice() else {
            return None;
        };
        if node.op()? != self.compare {
            return None;
        }
        let magnitudes = |source| super::bindings::unary_operand(graph, source, OpKind::Abs);
        let rights: Vec<_> = magnitudes(binding::Operand::Right(right)).collect();
        let choices = magnitudes(binding::Operand::Left(left)).flat_map(|(row, a)| {
            rights.iter().map(move |&(right_row, b)| {
                let mut row = row;
                row.right_member = right_row.right_member;
                let fused = ENode::apply(self.fused, &[a, b]);
                (row, RewriteAction::Create(fused))
            })
        });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(
            __a,
            bin self.compare,
            (un OpKind::Abs, (var 0)),
            (un OpKind::Abs, (var 1))
        ))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.fused, (var 0), (var 1)))
    }
}

/// Absolute comparison against a bound: `|a| ? c` → `abs_?(a, c)` for a
/// constant `c` in `[+0, +inf]`, on either side, for each ordered predicate.
///
/// Such a constant is its own magnitude, so this is [`AbsCompareFusion`] with
/// `|c|` already folded to `c`. It is a guard on a constant's value, which a
/// template cannot say, so the rule declares none and is matched by this code.
pub(crate) struct AbsBoundFusion;

impl AbsBoundFusion {
    #[must_use]
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for AbsBoundFusion {
    fn name(&self) -> &str {
        "abs-bound-fusion"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[OpKind::Lt, OpKind::Le, OpKind::Gt, OpKind::Ge])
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
        let fused = magnitude_comparison(node.op()?)?;
        let &[left, right] = node.children_slice() else {
            return None;
        };
        let magnitudes = |source, bound| {
            is_own_magnitude(graph, bound)
                .then(|| super::bindings::unary_operand(graph, source, OpKind::Abs))
                .into_iter()
                .flatten()
        };
        let bounded_above = magnitudes(binding::Operand::Left(left), right)
            .map(|(row, a)| (row, ENode::apply(fused, &[a, right])));
        let bounded_below = magnitudes(binding::Operand::Right(right), left)
            .map(|(row, b)| (row, ENode::apply(fused, &[left, b])));
        let choices = bounded_above
            .chain(bounded_below)
            .map(|(row, node)| (row, RewriteAction::Create(node)));
        order.select(graph, choices)
    }
}

// ============================================================================
// Reciprocal Square Root
// ============================================================================

/// Reciprocal square root: 1 / sqrt(x) → rsqrt(x)
///
/// Common pattern in vector normalization: v / |v| = v * rsqrt(dot(v,v))
/// CPUs have fast approximate rsqrt (rsqrtps/vrsqrtps on x86).
pub struct RecipSqrt;

impl RecipSqrt {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Default for RecipSqrt {
    fn default() -> Self {
        Self
    }
}

impl Rewrite for RecipSqrt {
    fn name(&self) -> &str {
        "recip-sqrt"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[OpKind::Div, OpKind::Recip])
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
        let operand = match (node.op()?, node.children_slice()) {
            (OpKind::Div, &[num, denom]) if is_one(graph, num) => binding::Operand::Right(denom),
            (OpKind::Recip, &[arg]) => binding::Operand::Left(arg),
            _ => return None,
        };
        let choices =
            super::bindings::unary_operand(graph, operand, OpKind::Sqrt).map(|(row, x)| {
                (
                    row,
                    RewriteAction::Create(ENode::apply(OpKind::Rsqrt, &[x])),
                )
            });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un OpKind::Recip, (un OpKind::Sqrt, (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un OpKind::Rsqrt, (var 0)))
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

fn is_one(egraph: &EGraph, class: EClassId) -> bool {
    egraph
        .nodes(class)
        .filter_map(ENode::as_f32)
        .any(|v| (v - 1.0).abs() < 1e-10)
}

// ============================================================================
// Rule Collection
// ============================================================================

/// The fusions every tier offers, the `kernel!` step included: each names an
/// instruction that every selectable target has, so fusing before the target
/// is known costs nothing.
///
/// - FMA: `a * b + c` → `muladd(a, b, c)` (FmaFusion)
/// - NegFMA: `c - a * b` → `neg_mul_add(a, b, c)` (NegFmaFusion)
/// - Rsqrt: `1/sqrt(x)` → `rsqrt(x)` (RecipSqrt)
#[must_use]
pub fn fusion_rules() -> Vec<Box<dyn Rewrite>> {
    vec![FmaFusion::new(), NegFmaFusion::new(), RecipSqrt::new()]
}

/// The absolute fusions, which only the runtime tier offers.
///
/// - AbsDiff: `|a - b|` → `abs_diff(a, b)` (AbsDiffFusion)
/// - AbsCompare: `|a| ? |b|` → `abs_?(a, b)` for `<`, `<=`, `>`, `>=`
///   (AbsCompareFusion), and `|a| ? c` for a constant `c >= 0` (AbsBoundFusion)
///
/// Only aarch64 has the instruction. Elsewhere the op is its steps, and worth
/// taking only when nothing else reads those steps. That is a question of the
/// target's prices, which the `kernel!` step does not have, and no rule takes
/// a fused op back to its steps. A kernel fused there would also hide the
/// `Lt(Abs(x - c), c)` shape that the passes ahead of saturation read.
#[must_use]
pub(crate) fn absolute_fusion_rules() -> Vec<Box<dyn Rewrite>> {
    let mut rules: Vec<Box<dyn Rewrite>> = vec![AbsDiffFusion::new(), AbsBoundFusion::new()];
    rules.extend(
        AbsCompareFusion::all()
            .into_iter()
            .map(|rule| rule as Box<dyn Rewrite>),
    );
    rules
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::{Budget, EGraph, Optimizer, Rewrite, RuleSet};

    #[test]
    fn neg_fma_fusion_rewrites_sub_mul_and_not_mul_sub() {
        let rule = NegFmaFusion::new();

        // c - a * b -> NegMulAdd(a, b, c)
        let mut g = EGraph::new();
        let a = g.add(ENode::Var(0));
        let b = g.add(ENode::Var(1));
        let c = g.add(ENode::Var(2));
        let prod = g.add(ENode::apply(OpKind::Mul, &[a, b]));
        let sub = g.add(ENode::apply(OpKind::Sub, &[c, prod]));
        let node = *g.nodes(sub).next().expect("sub node");
        let action = rule
            .apply(&g, sub, &node)
            .expect("Sub(c, Mul(a, b)) must match NegFmaFusion");
        assert!(
            matches!(
                action,
                RewriteAction::Create(n) if n == ENode::apply(OpKind::NegMulAdd, &[a, b, c])
            ),
            "unexpected action: {action:?}"
        );

        // a * b - c must NOT match NegFmaFusion (Sub is not commutative!)
        let rev = g.add(ENode::apply(OpKind::Sub, &[prod, c]));
        let rev_node = *g.nodes(rev).next().expect("rev node");
        assert!(
            rule.apply(&g, rev, &rev_node).is_none(),
            "Sub(Mul(a, b), c) must not match NegFmaFusion"
        );
    }

    #[test]
    fn abs_diff_fusion_rewrites_the_magnitude_of_a_difference_and_nothing_else() {
        let rule = AbsDiffFusion::new();
        let mut g = EGraph::new();
        let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
        let difference = g.add(ENode::apply(OpKind::Sub, &[a, b]));
        let magnitude = g.add(ENode::apply(OpKind::Abs, &[difference]));
        let node = *g.nodes(magnitude).next().expect("abs node");
        let action = rule.apply(&g, magnitude, &node).expect("|a - b| matches");
        assert!(
            matches!(
                action,
                RewriteAction::Create(n) if n == ENode::apply(OpKind::AbsDiff, &[a, b])
            ),
            "unexpected action: {action:?}"
        );

        // |a + b| and |a| - |b| are not differences under a magnitude.
        let sum = g.add(ENode::apply(OpKind::Add, &[a, b]));
        let of_sum = g.add(ENode::apply(OpKind::Abs, &[sum]));
        let node = *g.nodes(of_sum).next().expect("abs node");
        assert!(rule.apply(&g, of_sum, &node).is_none());
        let [ma, mb] = [a, b].map(|v| g.add(ENode::apply(OpKind::Abs, &[v])));
        let outside = g.add(ENode::apply(OpKind::Sub, &[ma, mb]));
        let node = *g.nodes(outside).next().expect("sub node");
        assert!(rule.apply(&g, outside, &node).is_none());
    }

    #[test]
    fn abs_compare_fusion_keeps_each_predicate_and_its_operand_order() {
        for rule in AbsCompareFusion::all() {
            let (compare, fused) = (rule.compare, rule.fused);
            let mut g = EGraph::new();
            let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
            let [ma, mb] = [a, b].map(|v| g.add(ENode::apply(OpKind::Abs, &[v])));
            let create = |g: &EGraph, class| {
                let node = *g.nodes(class).next().expect("compare node");
                match rule.apply(g, class, &node) {
                    Some(RewriteAction::Create(n)) => Some(n),
                    Some(other) => panic!("unexpected action: {other:?}"),
                    None => None,
                }
            };

            // |a| ? |b| -> fused(a, b): the same predicate, the same order.
            let both = g.add(ENode::apply(compare, &[ma, mb]));
            assert_eq!(create(&g, both), Some(ENode::apply(fused, &[a, b])));

            // One magnitude is not two: the rule is its template.
            let two = g.add(ENode::constant(2.0));
            let bounded = g.add(ENode::apply(compare, &[ma, two]));
            assert_eq!(create(&g, bounded), None);
            let plain = g.add(ENode::apply(compare, &[ma, b]));
            assert_eq!(create(&g, plain), None);

            // Another predicate's node is not this rule's.
            let other = g.add(ENode::apply(OpKind::Eq, &[ma, mb]));
            assert_eq!(create(&g, other), None);
        }
    }

    #[test]
    fn abs_bound_fusion_takes_a_constant_that_is_its_own_magnitude() {
        let rule = AbsBoundFusion::new();
        for (compare, fused) in [
            (OpKind::Lt, OpKind::AbsLt),
            (OpKind::Le, OpKind::AbsLe),
            (OpKind::Gt, OpKind::AbsGt),
            (OpKind::Ge, OpKind::AbsGe),
        ] {
            let mut g = EGraph::new();
            let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
            let [ma, mb] = [a, b].map(|v| g.add(ENode::apply(OpKind::Abs, &[v])));
            let create = |g: &EGraph, class| {
                let node = *g.nodes(class).next().expect("compare node");
                match rule.apply(g, class, &node) {
                    Some(RewriteAction::Create(n)) => Some(n),
                    Some(other) => panic!("unexpected action: {other:?}"),
                    None => None,
                }
            };
            // A constant in [+0, +inf] is its own magnitude, on either side,
            // and keeps its side.
            for value in [0.0, 2.0, f32::INFINITY] {
                let bound = g.add(ENode::constant(value));
                let above = g.add(ENode::apply(compare, &[ma, bound]));
                assert_eq!(create(&g, above), Some(ENode::apply(fused, &[a, bound])));
                let below = g.add(ENode::apply(compare, &[bound, mb]));
                assert_eq!(create(&g, below), Some(ENode::apply(fused, &[bound, b])));
            }
            // A negative constant, a negative zero, a NaN and a plain value
            // are not: `|a| > -1` is true where `|a| > |-1|` need not be.
            for value in [-1.0, -0.0, f32::NAN] {
                let constant = g.add(ENode::constant(value));
                let against = g.add(ENode::apply(compare, &[ma, constant]));
                assert_eq!(create(&g, against), None, "{compare:?} against {value}");
            }
            let plain = g.add(ENode::apply(compare, &[ma, b]));
            assert_eq!(create(&g, plain), None);
        }
        // `Eq` and `Ne` have no comparison of magnitudes.
        let mut g = EGraph::new();
        let a = g.add(ENode::Var(0));
        let ma = g.add(ENode::apply(OpKind::Abs, &[a]));
        let two = g.add(ENode::constant(2.0));
        let equal = g.add(ENode::apply(OpKind::Eq, &[ma, two]));
        let node = *g.nodes(equal).next().expect("eq node");
        assert!(rule.apply(&g, equal, &node).is_none());
    }

    /// Saturate `build`'s term under the runtime tier's rules and the
    /// production prices and return every op kind the extraction kept.
    fn extracted_kinds(build: impl FnOnce(&mut EGraph) -> EClassId) -> Vec<OpKind> {
        extracted_kinds_under(RuleSet::runtime(), build)
    }

    fn extracted_kinds_under(
        rules: RuleSet,
        build: impl FnOnce(&mut EGraph) -> EClassId,
    ) -> Vec<OpKind> {
        let mut opt = Optimizer::production()
            .rules(rules)
            .budget(Budget::Applications(256));
        let mut g = opt.egraph();
        let root = build(&mut g);
        opt.saturate_term(&mut g);
        let (out, out_root) = opt.extract_prefix(&g, root);
        // Only what the root reaches: the arena may hold more than the term.
        let (mut pending, mut seen, mut kinds) = (vec![out_root], Vec::new(), Vec::new());
        while let Some(id) = pending.pop() {
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let node = out.at(id);
            kinds.push(node.kind());
            pending.extend(node.children().map(|child| out.id_of(child)));
        }
        kinds
    }

    #[test]
    fn extraction_prefers_the_fused_form_where_nothing_else_reads_its_parts() {
        let kinds = extracted_kinds(|g| {
            let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
            let difference = g.add(ENode::apply(OpKind::Sub, &[a, b]));
            g.add(ENode::apply(OpKind::Abs, &[difference]))
        });
        assert!(kinds.contains(&OpKind::AbsDiff), "{kinds:?}");
        assert!(!kinds.contains(&OpKind::Sub) && !kinds.contains(&OpKind::Abs));

        for (compare, fused) in [
            (OpKind::Lt, OpKind::AbsLt),
            (OpKind::Le, OpKind::AbsLe),
            (OpKind::Gt, OpKind::AbsGt),
            (OpKind::Ge, OpKind::AbsGe),
        ] {
            let kinds = extracted_kinds(|g| {
                let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
                let [ma, mb] = [a, b].map(|v| g.add(ENode::apply(OpKind::Abs, &[v])));
                let mask = g.add(ENode::apply(compare, &[ma, mb]));
                g.add(ENode::apply(OpKind::If, &[mask, a, b]))
            });
            assert!(kinds.contains(&fused), "{compare:?}: {kinds:?}");
            assert!(!kinds.contains(&OpKind::Abs), "{compare:?}: {kinds:?}");
        }
    }

    /// The `kernel!` step saturates before the target is known, under the
    /// neutral prices, and no rule takes a fused op back to its steps. So it
    /// is not offered these fusions at all: what it hands the runtime tier
    /// still reads as `Abs`, `Sub` and the plain comparison.
    #[test]
    fn the_macro_step_is_not_offered_an_absolute_fusion() {
        let fused = [
            OpKind::AbsDiff,
            OpKind::AbsLt,
            OpKind::AbsLe,
            OpKind::AbsGt,
            OpKind::AbsGe,
        ];
        let unfused = |kinds: Vec<OpKind>| {
            assert!(!kinds.iter().any(|k| fused.contains(k)), "{kinds:?}");
        };
        unfused(extracted_kinds_under(RuleSet::production(), |g| {
            let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
            let difference = g.add(ENode::apply(OpKind::Sub, &[a, b]));
            g.add(ENode::apply(OpKind::Abs, &[difference]))
        }));
        for compare in [OpKind::Lt, OpKind::Le, OpKind::Gt, OpKind::Ge] {
            // Against another magnitude, then against a bound.
            for bound in [None, Some(4.0)] {
                unfused(extracted_kinds_under(RuleSet::production(), |g| {
                    let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
                    let ma = g.add(ENode::apply(OpKind::Abs, &[a]));
                    let rhs = match bound {
                        Some(c) => g.add(ENode::constant(c)),
                        None => g.add(ENode::apply(OpKind::Abs, &[b])),
                    };
                    let mask = g.add(ENode::apply(compare, &[ma, rhs]));
                    g.add(ENode::apply(OpKind::If, &[mask, a, b]))
                }));
            }
        }
    }

    /// The decision the emitter used to make by counting a value's readers is
    /// the extractor's, made by price: a difference something else also reads
    /// is computed once and its magnitude taken, not computed twice.
    #[test]
    fn extraction_keeps_a_shared_difference_and_takes_its_magnitude() {
        let kinds = extracted_kinds(|g| {
            let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
            let difference = g.add(ENode::apply(OpKind::Sub, &[a, b]));
            let magnitude = g.add(ENode::apply(OpKind::Abs, &[difference]));
            // `d / |d|`: both the difference and its magnitude are read.
            g.add(ENode::apply(OpKind::Div, &[difference, magnitude]))
        });
        assert!(!kinds.contains(&OpKind::AbsDiff), "{kinds:?}");
        assert_eq!(kinds.iter().filter(|&&k| k == OpKind::Sub).count(), 1);
        assert_eq!(kinds.iter().filter(|&&k| k == OpKind::Abs).count(), 1);
    }

    #[test]
    fn extraction_prefers_neg_mul_add_over_sub_mul_and_neg_fma() {
        let mut opt = Optimizer::production().budget(Budget::Applications(256));
        let mut g = opt.egraph();
        let [a, b, c] = [0, 1, 2].map(|i| g.add(ENode::Var(i)));
        let prod = g.add(ENode::apply(OpKind::Mul, &[a, b]));
        let root_class = g.add(ENode::apply(OpKind::Sub, &[c, prod]));
        opt.saturate_term(&mut g);
        let (out, out_root) = opt.extract_prefix(&g, root_class);
        assert_eq!(
            out.at(out_root).kind(),
            OpKind::NegMulAdd,
            "expected NegMulAdd to win extraction, got {}",
            out.display(out_root)
        );
    }
}
