//! Symbolic differentiation as e-graph rewrites.
//!
//! Autodiff is a single operator, `Dwrt(expr, var)` ([`OpKind::Dwrt`]). The
//! author writes `D(expr, var)` and never learns the mechanism: the chain rule
//! lives here, as one rewrite rule that expands a `Dwrt` node one step toward
//! the leaves. Equality saturation runs it to fixpoint, and the residual
//! arithmetic is then optimised by the ordinary algebra/fusion rules in the
//! same e-graph — there is no ordering problem, symbolic differentiation and
//! FMA fusion saturate together.
//!
//! A `Dwrt` that survives saturation (an operator with no differentiation
//! rule, or a budget miss) is left in the graph with a prohibitive cost so the
//! extractor never prefers it. The fallback tier is the runtime `lower_dwrt`
//! pass in pixelflow-ir — the same algebra applied directly to the arena —
//! which errors loudly on genuinely non-differentiable ops.
//!
//! The actual derivative construction lives in `EGraph::build_derivative`,
//! reached through [`RewriteAction::Differentiate`]; this rule only recognises
//! a derivative node and picks a representative of the differentiand to hand
//! off.
//!
//! A derivative is an operator with a parameter, not a binary operation: its
//! axis is an [`Axis`] that no rule may rewrite and no class holds
//! ([`ENode::Derivative`]). The arena spells the axis as a `Const` operand
//! (`Dwrt(e, Const)`), and [`spelled`] is the one reading of that spelling.

use super::graph::EGraph;
use super::node::{EClassId, ENode};
use super::rewrite::{Rewrite, RewriteAction, RootShapes};
use alloc::boxed::Box;
use alloc::vec::Vec;
use pixelflow_ir::arena::Axis;
use pixelflow_ir::kind::OpKind;
use pixelflow_ir::{ExprData, Lit, Node};

/// The operand and axis of the derivative at `n` as a term spells it,
/// `Dwrt(e, Const)`: the operand's node, and the axis the second child's
/// literal names. `None` if that child is not a `Const` naming an [`Axis`].
///
/// The one reading of the spelling, for everything that carries a term into a
/// graph: the axis is read here and never visited, so no class is made for
/// it.
pub(crate) fn spelled(n: Node<'_, ExprData>) -> Option<(Node<'_, ExprData>, Axis)> {
    let mut children = n.children();
    let (operand, axis) = (children.next()?, children.next()?);
    let ExprData::Const(Lit::Real(literal)) = *axis.get() else {
        return None;
    };
    Some((operand, Axis::from_literal(literal)?))
}

/// The chain rule: expand `Dwrt(expr, var)` one differentiation step.
pub struct ChainRule;

impl ChainRule {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for ChainRule {
    fn name(&self) -> &str {
        "differentiate"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Dwrt)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let &ENode::Derivative { axis, operand } = node else {
            return None;
        };

        // Differentiate a representative of the differentiand. All nodes in the
        // class are equal, so any non-`Dwrt` representative gives the same
        // derivative; skipping `Dwrt` nodes avoids differentiating a pending
        // derivative back into itself.
        let inner = egraph.nodes(operand).find(|n| !is_dwrt(n)).cloned()?;

        Some(RewriteAction::Differentiate { inner, axis })
    }
}

fn is_dwrt(node: &ENode) -> bool {
    matches!(node, ENode::Derivative { .. })
}

/// The differentiation rule set: just the chain rule. It only matches `Dwrt`
/// nodes, so it is inert for kernels that contain no derivatives.
#[must_use]
pub fn derivative_rules() -> Vec<Box<dyn Rewrite>> {
    vec![ChainRule::new()]
}
