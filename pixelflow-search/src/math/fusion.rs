//! CPU instruction fusion rewrite rules.
//!
//! These rules encode knowledge about CPU instruction sets, not mathematical
//! identities. They transform patterns into fused instructions that execute
//! as a single operation on modern hardware.
//!
//! ## FMA (Fused Multiply-Add)
//! `a * b + c` → `muladd(a, b, c)` — single instruction on AVX2/NEON
//!
//! ## Reciprocal Square Root (rsqrt)
//! `1 / sqrt(x)` → `rsqrt(x)` — fast approximate on x86 (rsqrtps/vrsqrtps)
//!

use crate::arena_pat;
use crate::egraph::decision::binding;
use crate::egraph::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};
use pixelflow_ir::OpKind;
use pixelflow_ir::arena::{ExprArena, ExprId};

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

/// All CPU instruction fusion rules.
///
/// These are performance optimization rules, not mathematical identities:
/// - FMA: `a * b + c` → `muladd(a, b, c)` (FmaFusion)
/// - Rsqrt: `1/sqrt(x)` → `rsqrt(x)` (RecipSqrt)
#[must_use]
pub fn fusion_rules() -> Vec<Box<dyn Rewrite>> {
    vec![FmaFusion::new(), RecipSqrt::new()]
}
