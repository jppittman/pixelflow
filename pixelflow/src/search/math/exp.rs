//! Exponential and logarithmic identities via categorical traits.
//!
//! Two key algebraic structures:
//!
//! ## FunctionInverse - Inverse function pairs
//! f(f⁻¹(x)) = x and f⁻¹(f(x)) = x
//!
//! Examples:
//! - exp/ln: exp(ln(x)) = x, ln(exp(x)) = x
//! - exp2/log2: 2^(log2(x)) = x, log2(2^x) = x
//! - sqrt/square (partial): sqrt(x²) = |x|, (√x)² = x (for x ≥ 0)
//!
//! ## Homomorphism - Structure-preserving maps
//! f(a ⊕ b) = f(a) ⊗ f(b)
//!
//! Examples:
//! - exp: exp(a + b) = exp(a) * exp(b) (additive → multiplicative)
//! - ln: ln(a * b) = ln(a) + ln(b) (multiplicative → additive)
//!
//! Deep connection: Via Euler's identity e^(ix) = cos(x) + i·sin(x),
//! the exp Homomorphism IS the trig angle addition rules in the complex plane.

use std::marker::PhantomData;

use crate::arena_pat;
use crate::ir::OpKind;
use crate::ir::arena::{ExprArena, ExprId};
use crate::search::egraph::decision::binding;
use crate::search::egraph::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};

// ============================================================================
// FunctionInverse Trait
// ============================================================================

/// A pair of mutually inverse functions.
///
/// Implementing this trait derives two rules:
/// - f(f⁻¹(x)) → x
/// - f⁻¹(f(x)) → x
pub trait FunctionInverse: Send + Sync {
    /// The forward function (e.g., exp).
    fn forward() -> OpKind;
    /// The backward/inverse function (e.g., ln).
    fn backward() -> OpKind;
}

// ============================================================================
// FunctionInverse Declarations
// ============================================================================

/// exp and ln are inverses: exp(ln(x)) = x, ln(exp(x)) = x
pub struct ExpLn;

impl FunctionInverse for ExpLn {
    fn forward() -> OpKind {
        OpKind::Exp
    }
    fn backward() -> OpKind {
        OpKind::Ln
    }
}

/// exp2 and log2 are inverses: 2^(log2(x)) = x, log2(2^x) = x
pub struct Exp2Log2;

impl FunctionInverse for Exp2Log2 {
    fn forward() -> OpKind {
        OpKind::Exp2
    }
    fn backward() -> OpKind {
        OpKind::Log2
    }
}

// ============================================================================
// FunctionInverse Derived Rules
// ============================================================================

/// Rule: f(f⁻¹(x)) → x (forward cancels backward)
///
/// Example: exp(ln(x)) → x
pub struct ForwardBackward<T: FunctionInverse>(PhantomData<T>);

impl<T: FunctionInverse> ForwardBackward<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: FunctionInverse> Default for ForwardBackward<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: FunctionInverse> Rewrite for ForwardBackward<T> {
    fn name(&self) -> &str {
        match T::forward() {
            OpKind::Exp => "exp-ln-cancel",
            OpKind::Exp2 => "exp2-log2-cancel",
            _ => "forward-backward-cancel",
        }
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::forward())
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
        let choices = super::bindings::nested_unary(graph, node, [T::forward(), T::backward()])
            .map(|(row, x)| (row, RewriteAction::Union(x)));
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un T::forward(), (un T::backward(), (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

/// Rule: f⁻¹(f(x)) → x (backward cancels forward)
///
/// Example: ln(exp(x)) → x
pub struct BackwardForward<T: FunctionInverse>(PhantomData<T>);

impl<T: FunctionInverse> BackwardForward<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: FunctionInverse> Default for BackwardForward<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: FunctionInverse> Rewrite for BackwardForward<T> {
    fn name(&self) -> &str {
        match T::backward() {
            OpKind::Ln => "ln-exp-cancel",
            OpKind::Log2 => "log2-exp2-cancel",
            _ => "backward-forward-cancel",
        }
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::backward())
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
        let choices = super::bindings::nested_unary(graph, node, [T::backward(), T::forward()])
            .map(|(row, x)| (row, RewriteAction::Union(x)));
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un T::backward(), (un T::forward(), (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

// ============================================================================
// Homomorphism Trait
// ============================================================================

/// A structure-preserving map: f(a ⊕ b) = f(a) ⊗ f(b)
///
/// Implementing this trait derives the rule:
/// f(source_op(a, b)) → target_op(f(a), f(b))
pub trait Homomorphism: Send + Sync {
    /// The function (e.g., exp, ln).
    fn func() -> OpKind;
    /// The source operation (e.g., Add for exp).
    fn source_op() -> OpKind;
    /// The target operation (e.g., Mul for exp).
    fn target_op() -> OpKind;
}

// ============================================================================
// Homomorphism Declarations
// ============================================================================

/// exp is a homomorphism from (R, +) to (R⁺, ×)
/// exp(a + b) = exp(a) * exp(b)
pub struct ExpHomomorphism;

impl Homomorphism for ExpHomomorphism {
    fn func() -> OpKind {
        OpKind::Exp
    }
    fn source_op() -> OpKind {
        OpKind::Add
    }
    fn target_op() -> OpKind {
        OpKind::Mul
    }
}

/// ln is a homomorphism from (R⁺, ×) to (R, +)
/// ln(a * b) = ln(a) + ln(b)
pub struct LnHomomorphism;

impl Homomorphism for LnHomomorphism {
    fn func() -> OpKind {
        OpKind::Ln
    }
    fn source_op() -> OpKind {
        OpKind::Mul
    }
    fn target_op() -> OpKind {
        OpKind::Add
    }
}

// ============================================================================
// Homomorphism Derived Rules
// ============================================================================

/// Rule: f(a ⊕ b) → f(a) ⊗ f(b)
///
/// Example: exp(a + b) → exp(a) * exp(b)
pub struct HomomorphismRule<T: Homomorphism>(PhantomData<T>);

impl<T: Homomorphism> HomomorphismRule<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: Homomorphism> Default for HomomorphismRule<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: Homomorphism> Rewrite for HomomorphismRule<T> {
    fn name(&self) -> &str {
        match T::func() {
            OpKind::Exp => "exp-homomorphism",
            OpKind::Ln => "ln-homomorphism",
            _ => "homomorphism",
        }
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::func())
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
        // Match: func(source_op(a, b))
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != T::func() {
            return None;
        }
        if children.len() != 1 {
            return None;
        }

        let arg = children[0];

        let choices = binding::Operand::Left(arg)
            .binary(egraph, T::source_op())
            .map(|(row, a, b)| {
                (
                    row,
                    RewriteAction::Homomorphism {
                        func: T::func(),
                        target_op: T::target_op(),
                        a,
                        b,
                    },
                )
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, un T::func(), (bin T::source_op(), (var 0), (var 1))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // TargetOp(Func(V0), Func(V1))
        let fk = T::func();
        Some(arena_pat!(__a, bin T::target_op(), (un fk, (var 0)), (un fk, (var 1))))
    }
}

// ============================================================================
// Power Rules (Special Cases)
// ============================================================================

/// Rule: x^a * x^b → x^(a+b)
///
/// This is the inverse of the exponential homomorphism rule.
/// Combines powers with the same base.
pub struct PowerCombine;

impl PowerCombine {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for PowerCombine {
    fn name(&self) -> &str {
        "power-combine"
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
        if !graph.may_hold(left, OpKind::Pow) || !graph.may_hold(right, OpKind::Pow) {
            return None;
        }

        let choices = binding::Operand::Left(left)
            .binary(graph, OpKind::Pow)
            .flat_map(|(left_row, base, exp_a)| {
                let canonical = graph.find(base);
                binding::Operand::Right(right)
                    .binary(graph, OpKind::Pow)
                    .filter_map(move |(right_row, other, exp_b)| {
                        if graph.find(other) != canonical {
                            return None;
                        }
                        let row = binding::Inputs {
                            right_member: right_row.right_member,
                            ..left_row
                        };
                        Some((row, RewriteAction::PowerCombine { base, exp_a, exp_b }))
                    })
            });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(
            arena_pat!(__a, bin OpKind::Mul, (bin OpKind::Pow, (var 0), (var 1)), (bin OpKind::Pow, (var 0), (var 2))),
        )
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Pow, (var 0), (bin OpKind::Add, (var 1), (var 2))))
    }
}

// ============================================================================
// Rule Collection
// ============================================================================

/// All exponential/logarithmic rules.
///
/// Inf/NaN inputs are UB in this language — these rules are sound
/// over the well-defined domain.
#[must_use]
pub fn exp_rules() -> Vec<Box<dyn Rewrite>> {
    vec![
        // Inverse cancellation
        ForwardBackward::<ExpLn>::new(),
        BackwardForward::<ExpLn>::new(),
        ForwardBackward::<Exp2Log2>::new(),
        BackwardForward::<Exp2Log2>::new(),
        // Homomorphisms
        HomomorphismRule::<ExpHomomorphism>::new(),
        HomomorphismRule::<LnHomomorphism>::new(),
        // Power rules
        PowerCombine::new(),
    ]
}
