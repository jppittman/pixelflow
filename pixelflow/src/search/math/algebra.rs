//! Core algebraic rewrite rules.
//!
//! This module contains:
//! - `InversePair` trait: derives 4 rules from one trait impl (canonicalize, involution, cancellation, annihilation)
//! - Basic algebraic rules: commutativity, identity, annihilator, associativity, idempotent
//! - Distributivity and factoring

use std::marker::PhantomData;

use crate::arena_pat;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::{Lit, OpKind};
use crate::search::egraph::decision::binding;
use crate::search::egraph::{EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes};

// ============================================================================
// InversePair: The Core Algebraic Relationship
// ============================================================================

/// A complete inverse relationship between operations.
///
/// An inverse pair captures the full algebraic structure:
/// - BASE: The fundamental binary operation (Add, Mul)
/// - INVERSE: The unary inverse operation (Neg, Recip)
/// - DERIVED: Syntactic sugar for BASE(a, INVERSE(b)) (Sub, Div)
/// - IDENTITY: The identity element for BASE (0, 1)
///
/// From one InversePair, we derive four rewrite rules:
/// - Canonicalize: a ⊖ b → a ⊕ inv(b)
/// - Involution: inv(inv(x)) → x
/// - Cancellation: (x ⊕ a) ⊖ a → x
/// - InverseAnnihilation: x ⊕ inv(x) → identity
pub trait InversePair: Send + Sync {
    /// The base operation (Add, Mul)
    fn base() -> OpKind;
    /// The inverse operation (Neg, Recip)
    fn inverse() -> OpKind;
    /// The derived operation (Sub, Div)
    fn derived() -> OpKind;
    /// The identity element (0.0 for Add, 1.0 for Mul)
    fn identity() -> f32;
}

/// Addition and Negation are inverses.
/// - x + neg(x) = 0
/// - neg(neg(x)) = x
/// - a - b = a + neg(b)
/// - (x + a) - a = x
pub struct AddNeg;
impl InversePair for AddNeg {
    fn base() -> OpKind {
        OpKind::Add
    }
    fn inverse() -> OpKind {
        OpKind::Neg
    }
    fn derived() -> OpKind {
        OpKind::Sub
    }
    fn identity() -> f32 {
        0.0
    }
}

/// Multiplication and Reciprocal are inverses.
/// - x * recip(x) = 1
/// - recip(recip(x)) = x
/// - a / b = a * recip(b)
/// - (x * a) / a = x
pub struct MulRecip;
impl InversePair for MulRecip {
    fn base() -> OpKind {
        OpKind::Mul
    }
    fn inverse() -> OpKind {
        OpKind::Recip
    }
    fn derived() -> OpKind {
        OpKind::Div
    }
    fn identity() -> f32 {
        1.0
    }
}

// ============================================================================
// Rules Derived from InversePair
// ============================================================================

/// Canonicalize: a ⊖ b → a ⊕ inv(b)
///
/// Reduces the operator set by expressing derived ops in terms of base + inverse.
/// - `Canonicalize::<AddNeg>`: a - b → a + neg(b)
/// - `Canonicalize::<MulRecip>`: a / b → a * recip(b)
pub struct Canonicalize<T: InversePair>(PhantomData<T>);

impl<T: InversePair> Canonicalize<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: InversePair> Default for Canonicalize<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: InversePair> Rewrite for Canonicalize<T> {
    fn name(&self) -> &str {
        "canonicalize"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::derived())
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(T::derived())
    }

    fn apply(&self, _egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        if node.op() != Some(T::derived()) {
            return None;
        }
        let (a, b) = node.binary_operands()?;

        Some(RewriteAction::Canonicalize {
            target: T::base(),
            inverse: T::inverse(),
            a,
            b,
        })
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin T::derived(), (var 0), (var 1)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin T::base(), (var 0), (un T::inverse(), (var 1))))
    }
}

/// Involution: inv(inv(x)) → x
///
/// The unary inverse is its own inverse.
/// - `Involution::<AddNeg>`: neg(neg(x)) → x
/// - `Involution::<MulRecip>`: recip(recip(x)) → x
pub struct Involution<T: InversePair>(PhantomData<T>);

impl<T: InversePair> Involution<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: InversePair> Default for Involution<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: InversePair> Rewrite for Involution<T> {
    fn name(&self) -> &str {
        "involution"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::inverse())
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(T::derived())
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
        let choices = super::bindings::nested_unary(graph, node, [T::inverse(), T::inverse()])
            .map(|(row, x)| (row, RewriteAction::Union(x)));
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Inverse(Inverse(V0))
        let inv = T::inverse();
        Some(arena_pat!(__a, un inv, (un inv, (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

/// Cancellation: (x ⊕ a) ⊖ a → x
///
/// The derived op cancels the base op when applied to the same operand.
/// - `Cancellation::<AddNeg>`: (x + a) - a → x
/// - `Cancellation::<MulRecip>`: (x * a) / a → x
pub struct Cancellation<T: InversePair>(PhantomData<T>);

impl<T: InversePair> Cancellation<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: InversePair> Default for Cancellation<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: InversePair> Rewrite for Cancellation<T> {
    fn name(&self) -> &str {
        "cancellation"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::derived())
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(T::derived())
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
        if node.op() != Some(T::derived()) {
            return None;
        }
        let (numerator, canceller) = node.binary_operands()?;
        let canceller = graph.find(canceller);
        let choices = binding::Operand::Left(numerator)
            .binary(graph, T::base())
            .filter_map(|(mut row, a, b)| {
                if graph.find(b) == canceller {
                    return Some((row, RewriteAction::Union(a)));
                }
                if !T::base().is_commutative() || graph.find(a) != canceller {
                    return None;
                }
                row.ordered = 0;
                row.swap_left = 1;
                Some((row, RewriteAction::Union(b)))
            });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin T::derived(), (bin T::base(), (var 0), (var 1)), (var 1)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

/// InverseAnnihilation: x ⊕ inv(x) → identity
///
/// An element combined with its inverse yields the identity.
/// - `InverseAnnihilation::<AddNeg>`: x + neg(x) → 0
/// - `InverseAnnihilation::<MulRecip>`: x * recip(x) → 1
pub struct InverseAnnihilation<T: InversePair>(PhantomData<T>);

impl<T: InversePair> InverseAnnihilation<T> {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self(PhantomData))
    }
}

impl<T: InversePair> Default for InverseAnnihilation<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: InversePair> Rewrite for InverseAnnihilation<T> {
    fn name(&self) -> &str {
        "inverse-annihilation"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(T::base())
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(T::derived())
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        if node.op() != Some(T::base()) {
            return None;
        }
        let (a, b) = node.binary_operands()?;

        // x ⊕ inv(x) → identity
        for node_b in egraph.nodes(b) {
            if node_b.op() == Some(T::inverse())
                && let Some(&inner) = node_b.children().first()
                && egraph.find(inner) == egraph.find(a)
            {
                return Some(RewriteAction::Create(ENode::constant(T::identity())));
            }
        }

        // inv(x) ⊕ x → identity
        for node_a in egraph.nodes(a) {
            if node_a.op() == Some(T::inverse())
                && let Some(&inner) = node_a.children().first()
                && egraph.find(inner) == egraph.find(b)
            {
                return Some(RewriteAction::Create(ENode::constant(T::identity())));
            }
        }

        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin T::base(), (var 0), (un T::inverse(), (var 0))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, cst T::identity()))
    }
}

// ============================================================================
// Basic Algebraic Rules (not derived from InversePair)
// ============================================================================

/// Associativity: (a op b) op c → a op (b op c)
pub struct Associative {
    op: OpKind,
}

impl Associative {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for Associative {
    fn name(&self) -> &str {
        "associative"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.op)
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(self.op)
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
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }

        let (left, right) = node.binary_operands()?;

        let choices = binding::Operand::Left(left)
            .binary(egraph, self.op)
            .map(|(row, a, b)| {
                (
                    row,
                    RewriteAction::Associate {
                        op: self.op,
                        a,
                        b,
                        c: right,
                    },
                )
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(Op(V0, V1), V2)
        let k = self.op;
        Some(arena_pat!(__a, bin k, (bin k, (var 0), (var 1)), (var 2)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(V0, Op(V1, V2))
        let k = self.op;
        Some(arena_pat!(__a, bin k, (var 0), (bin k, (var 1), (var 2))))
    }
}

/// Reverse associativity: a op (b op c) → (a op b) op c
pub struct ReverseAssociative {
    op: OpKind,
}

impl ReverseAssociative {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for ReverseAssociative {
    fn name(&self) -> &str {
        "reverse-associative"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.op)
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(self.op)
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
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }

        let (left, right) = node.binary_operands()?;

        let choices = binding::Operand::Right(right)
            .binary(egraph, self.op)
            .map(|(row, b, c)| {
                (
                    row,
                    RewriteAction::ReverseAssociate {
                        op: self.op,
                        a: left,
                        b,
                        c,
                    },
                )
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(V0, Op(V1, V2))
        let k = self.op;
        Some(arena_pat!(__a, bin k, (var 0), (bin k, (var 1), (var 2))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(Op(V0, V1), V2)
        let k = self.op;
        Some(arena_pat!(__a, bin k, (bin k, (var 0), (var 1)), (var 2)))
    }
}

/// Commutativity: a op b → b op a
pub struct Commutative {
    op: OpKind,
}

impl Commutative {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for Commutative {
    fn name(&self) -> &str {
        "commutative"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.op)
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(self.op)
    }

    fn apply(&self, _egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }

        let (a, b) = node.binary_operands()?;
        if a == b {
            return None;
        }

        let swapped = ENode::apply(self.op, &[b, a]);
        Some(RewriteAction::Create(swapped))
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.op, (var 0), (var 1)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.op, (var 1), (var 0)))
    }
}

/// Distributivity: A * (B + C) → A*B + A*C
pub struct Distributive {
    outer: OpKind,
    inner: OpKind,
}

impl Distributive {
    #[must_use]
    pub fn new(outer: OpKind, inner: OpKind) -> Box<Self> {
        Box::new(Self { outer, inner })
    }
}

impl Rewrite for Distributive {
    fn name(&self) -> &str {
        "distribute"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.outer)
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
        let node_op = node.op()?;
        if node_op != self.outer {
            return None;
        }

        let (a, other) = node.binary_operands()?;
        if !egraph.may_hold(other, self.inner) {
            return None;
        }

        let choices = binding::Operand::Right(other)
            .binary(egraph, self.inner)
            .map(|(row, b, c)| {
                (
                    row,
                    RewriteAction::Distribute {
                        outer: self.outer,
                        inner: self.inner,
                        a,
                        b,
                        c,
                    },
                )
            });
        order.select(egraph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.outer, (var 0), (bin self.inner, (var 1), (var 2))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Inner(Outer(V0, V1), Outer(V0, V2))
        let ok = self.outer;
        let ik = self.inner;
        Some(arena_pat!(__a, bin ik, (bin ok, (var 0), (var 1)), (bin ok, (var 0), (var 2))))
    }
}

/// Factoring: A*B + A*C → A * (B + C)
pub struct Factor {
    outer: OpKind,
    inner: OpKind,
}

impl Factor {
    #[must_use]
    pub fn new(outer: OpKind, inner: OpKind) -> Box<Self> {
        Box::new(Self { outer, inner })
    }
}

/// Each port is one-hot in the basis of canonical operand classes.
/// Bit `2*i+j` is `(L R^T)[i,j]` over GF(2). The sparse dot product of two
/// one-hot rows is just equality of their column indices. Keep all four
/// bits until selection: equal operands can yield multiple matches.
#[inline]
fn common_ports<T: Eq>(l: [T; 2], r: [T; 2]) -> u8 {
    u8::from(l[0] == r[0])
        | (u8::from(l[0] == r[1]) << 1)
        | (u8::from(l[1] == r[0]) << 2)
        | (u8::from(l[1] == r[1]) << 3)
}

/// Iterate the support of L Rᵀ in row-major order. Two equal ports
/// remain separate coordinates even when their producers coincide.
fn factor_inputs<T: Copy>(
    mut matches: u8,
    l: [T; 2],
    r: [T; 2],
) -> impl Iterator<Item = (usize, [T; 3])> {
    std::iter::from_fn(move || {
        if matches == 0 {
            return None;
        }
        let k = matches.trailing_zeros() as usize;
        matches &= matches - 1;
        let (i, j) = (k >> 1, k & 1);
        Some((k, [l[i], l[i ^ 1], r[j ^ 1]]))
    })
}

impl Rewrite for Factor {
    fn name(&self) -> &str {
        "factor"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(self.outer)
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
        if node.op()? != self.outer {
            return None;
        }
        let (left, right) = node.binary_operands()?;
        if !graph.may_hold(left, self.inner) || !graph.may_hold(right, self.inner) {
            return None;
        }

        // A leaf rejects just that member. Preserve member positions across
        // filtering so the schedule can distinguish two equivalent products.
        let products = |id| {
            graph.nodes(id).enumerate().filter_map(|(i, n)| {
                if n.op() != Some(self.inner) {
                    return None;
                }
                let (a, b) = n
                    .binary_operands()
                    .expect("factor expects a binary product");
                Some((i, [a, b]))
            })
        };
        let choices = products(left).flat_map(|(li, l)| {
            let lc = l.map(|x| graph.find(x));
            products(right).flat_map(move |(ri, r)| {
                let gram = common_ports(lc, r.map(|x| graph.find(x)));
                factor_inputs(gram, l, r).map(move |(port, [common, unique_l, unique_r])| {
                    let input = binding::Inputs {
                        left_member: li as u128,
                        right_member: ri as u128,
                        ordered: u128::from(port == 0),
                        swap_right: u128::from(port == 1),
                        swap_left: u128::from(port == 2),
                        swap_both: u128::from(port == 3),
                        ..binding::Inputs::default()
                    };
                    let action = RewriteAction::Factor {
                        outer: self.outer,
                        inner: self.inner,
                        common,
                        unique_l,
                        unique_r,
                    };
                    (input, action)
                })
            })
        });
        order.select(graph, choices)
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Outer(Inner(V0, V1), Inner(V0, V2))
        let ok = self.outer;
        let ik = self.inner;
        Some(arena_pat!(__a, bin ok, (bin ik, (var 0), (var 1)), (bin ik, (var 0), (var 2))))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.inner, (var 0), (bin self.outer, (var 1), (var 2))))
    }
}

/// Identity: x op identity → x
pub struct Identity {
    op: OpKind,
}

impl Identity {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for Identity {
    fn name(&self) -> &str {
        "identity"
    }

    fn root_shapes(&self) -> RootShapes {
        if self.op.identity().is_none() {
            return RootShapes::nothing();
        }
        RootShapes::kind(self.op)
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(self.op)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }

        let id_val = self.op.identity()?;
        let (a, b) = node.binary_operands()?;

        if egraph.contains_const(b, id_val) {
            return Some(RewriteAction::Union(a));
        }
        if egraph.contains_const(a, id_val) {
            return Some(RewriteAction::Union(b));
        }
        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(V0, Const(identity))
        let id_val = self.op.identity()?;
        Some(arena_pat!(__a, bin self.op, (var 0), (cst id_val)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

/// Annihilator: x op annihilator → annihilator
pub struct Annihilator {
    op: OpKind,
}

impl Annihilator {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for Annihilator {
    fn name(&self) -> &str {
        "annihilator"
    }

    fn root_shapes(&self) -> RootShapes {
        if self.op.annihilator().is_none() {
            return RootShapes::nothing();
        }
        RootShapes::kind(self.op)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }

        let zero_val = self.op.annihilator()?;
        let (a, b) = node.binary_operands()?;

        if egraph.contains_const(a, zero_val) || egraph.contains_const(b, zero_val) {
            return Some(RewriteAction::Create(ENode::constant(zero_val)));
        }
        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Op(V0, Const(annihilator))
        let ann = self.op.annihilator()?;
        Some(arena_pat!(__a, bin self.op, (var 0), (cst ann)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        // Const(annihilator)
        let ann = self.op.annihilator()?;
        Some(arena_pat!(__a, cst ann))
    }
}

/// Idempotence: x op x → x
pub struct Idempotent {
    op: OpKind,
}

impl Idempotent {
    #[must_use]
    pub fn new(op: OpKind) -> Box<Self> {
        Box::new(Self { op })
    }
}

impl Rewrite for Idempotent {
    fn name(&self) -> &str {
        "idempotent"
    }

    fn root_shapes(&self) -> RootShapes {
        if !self.op.is_idempotent() {
            return RootShapes::nothing();
        }
        RootShapes::kind(self.op)
    }

    fn specialization(&self) -> Option<crate::ir::OpKind> {
        Some(self.op)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let node_op = node.op()?;
        if node_op != self.op {
            return None;
        }
        if !self.op.is_idempotent() {
            return None;
        }

        let (a, b) = node.binary_operands()?;

        if egraph.find(a) == egraph.find(b) {
            return Some(RewriteAction::Union(a));
        }
        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin self.op, (var 0), (var 0)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, var 0))
    }
}

// ============================================================================
// Doubling: a + a ↔ 2 * a
// ============================================================================

/// Doubling: a + a → 2 * a
///
/// This is a special case of the general pattern N * a = Sum(a, N).
/// For now we only handle the N=2 case which is common in trig identities.
///
/// Combined with the inverse (halving), this enables:
///   - sin(x)*cos(x) + cos(x)*sin(x) = 2*sin(x)*cos(x) = sin(2x)
///   - Therefore sin(x)*cos(x) = sin(2x)/2
pub struct Doubling;

impl Doubling {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for Doubling {
    fn name(&self) -> &str {
        "doubling"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Add)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        // Match: Add(a, b) where a == b
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != OpKind::Add {
            return None;
        }
        if children.len() != 2 {
            return None;
        }

        let a = children[0];
        let b = children[1];

        // Check if a == b (same e-class)
        if egraph.find(a) == egraph.find(b) {
            // a + a → 2 * a
            return Some(RewriteAction::Doubling { a });
        }

        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Add, (var 0), (var 0)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Mul, (cst 2.0), (var 0)))
    }
}

/// Halving: 2 * a → a + a (reverse of doubling)
///
/// This allows the e-graph to explore both representations.
pub struct Halving;

impl Halving {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for Halving {
    fn name(&self) -> &str {
        "halving"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Mul)
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        // Match: Mul(2, a) or Mul(a, 2)
        let &ENode::Op { op, children } = node else {
            return None;
        };
        if op != OpKind::Mul {
            return None;
        }
        if children.len() != 2 {
            return None;
        }

        let left = children[0];
        let right = children[1];

        // Check for 2 * a
        if egraph.contains_const(left, 2.0) {
            return Some(RewriteAction::Halving { a: right });
        }
        // Check for a * 2
        if egraph.contains_const(right, 2.0) {
            return Some(RewriteAction::Halving { a: left });
        }

        None
    }

    fn lhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Mul, (cst 2.0), (var 0)))
    }

    fn rhs_template(&self, __a: &mut ExprArena) -> Option<ExprId> {
        Some(arena_pat!(__a, bin OpKind::Add, (var 0), (var 0)))
    }
}

// ============================================================================
// Constant Folding
// ============================================================================

/// The most arguments any operation takes: the widest [`OpKind::arity`]
/// (`MulAdd`, `If`, `Gather`), and the length of the buffer [`ConstantFold`]
/// gathers them into. `every_operation_fits_the_folders_argument_buffer`
/// holds it to that.
const MAX_FOLD_ARGUMENTS: usize = 3;

/// Evaluate literal operations and exact integer coefficients at compile
/// time. A direct reciprocal estimate remains target dependent.
pub struct ConstantFold;

impl ConstantFold {
    /// A sum of the bound index is an arithmetic progression. All terms
    /// are nonnegative, so the total also bounds every partial sum. Each
    /// bound and the trip count are at most 2^24. Twice the sum fits u64.
    fn index_sum(graph: &EGraph, node: &ENode) -> Option<RewriteAction> {
        let (fold, _, _, init, step) = node.as_fold()?;
        let range = node.known_range()?;
        if range.is_empty() {
            return None;
        }
        let (monoid, _, body) =
            crate::search::egraph::fold_rules::monoid_step(graph, fold.acc(), [init, step])?;
        if monoid != crate::ir::Monoid::SUM {
            return None;
        }
        let bounds = range.range();
        let last = bounds.end - range.stride();
        let total = range.len() * (bounds.start + last) / 2;
        if total > crate::ir::Fold::EXACT_BOUND {
            return None;
        }
        let index = ENode::Var(fold.binder().var());
        graph
            .nodes(body)
            .any(|n| *n == index)
            .then(|| RewriteAction::Create(ENode::constant(total as f32)))
    }

    /// FactorFold can expose (x * n) / d with integral weights. Offer
    /// x * (n / d) only for an exact integer quotient. Keep both the source
    /// division and the ordinary canonicalization, including its estimate.
    fn integer_ratio(
        graph: &EGraph,
        product: EClassId,
        divisor: EClassId,
    ) -> Option<RewriteAction> {
        use crate::search::egraph::fold_rules::{HeadRef, PlanBuilder};
        let integer = |class| {
            let v = constant_of(graph, class)?.real()?;
            let i = v as i32;
            (i != 0 && i.unsigned_abs() as u64 <= crate::ir::Fold::EXACT_BOUND && i as f32 == v)
                .then_some(i)
        };
        let d = integer(divisor)?;
        if !graph.may_hold(product, OpKind::Mul) {
            return None;
        }
        let (x, q) = graph.nodes(product).find_map(|node| {
            if node.op() != Some(OpKind::Mul) {
                return None;
            }
            let (a, b) = node.binary_operands()?;
            [(a, b), (b, a)].into_iter().find_map(|(x, coefficient)| {
                let n = integer(coefficient)?;
                (n % d == 0).then(|| (x, n / d))
            })
        })?;
        let mut plan = PlanBuilder::default();
        let coefficient = plan.constant(q as f32);
        let root = plan.op(OpKind::Mul, vec![HeadRef::Class(x), coefficient]);
        Some(RewriteAction::Plan(plan.finish(root)))
    }

    /// Propagate fixed inputs through a DAG before it consumes any e-graph
    /// budget. Use the rule's literal semantics. Only a proven mask can
    /// discard an arm, including when the surviving arm is still symbolic.
    #[must_use]
    pub fn specialize(arena: &mut ExprArena, root: ExprId) -> ExprId {
        use crate::ir::ExprData;
        crate::ir::passes::rebuild_arena(arena, root, |a, data, kids| {
            let ExprData::Op(op) = *data else { return None };
            if let (OpKind::If, &[mask, yes, no]) = (op, kids)
                && let ExprData::Const(Lit::Mask(take)) = *a.at(mask)
            {
                return Some(if take { yes } else { no });
            }
            let mut buffer = [Lit::Real(0.); MAX_FOLD_ARGUMENTS];
            let args = buffer.get_mut(..kids.len())?;
            for (arg, &kid) in args.iter_mut().zip(kids) {
                let ExprData::Const(v) = *a.at(kid) else {
                    return None;
                };
                *arg = v;
            }
            Self::evaluate(op, args).map(|v| a.push_lit(v))
        })
    }

    fn evaluate(op: OpKind, args: &[Lit]) -> Option<Lit> {
        // Refuse to fold anything whose answer is platform-specific. This
        // matters more than a same-machine consistency nicety: the folder runs
        // on the BUILD host at macro-expansion time, while the folded constant
        // executes on the TARGET, so folding here bakes the build machine's
        // arithmetic into code that may run somewhere that computes
        // differently. `fold_is_platform_specific` owns the classification (NaN
        // and signed-zero Min/Max, NaN Gt/Ge, the reciprocal
        // estimates, invalid TruncToInt) so it lives in one place next to the
        // semantics rather than as conditions here. `MulAdd` is deliberately
        // not on the list: one rounding versus two is precision, which the
        // language puts on the table, not a different value.
        //
        // Complete for `Recip`/`Rsqrt`/`TruncToInt` (unary — no rewrite
        // can reintroduce the fold). Partial for `Min`/`Max`: the e-graph
        // installs commutativity for them, so a commuted form can still be
        // folded. That is permitted, since the result is unspecified, but this
        // removes the direct path.
        //
        // The rows are about real values; a mask or a word operand has one
        // answer on every target, so an argument list with one in it is never
        // refused here. `eval_*` decides what the op makes of it, and refuses
        // the one such list that has no portable answer: a shift by a count
        // that is not a `ShiftCount`.
        let mut reals = [0.0f32; MAX_FOLD_ARGUMENTS];
        if let Some(reals) = reals_of(args, &mut reals)
            && op.fold_is_platform_specific(reals)
        {
            return None;
        }

        // Evaluate based on arity
        let result = match *args {
            [x] => op.eval_unary(x)?,
            [x, y] => op.eval_binary(x, y)?,
            [x, y, z] => op.eval_ternary(x, y, z)?,
            _ => return None,
        };

        // Don't bake in a non-finite result of ARITHMETIC: `1e38 * 1e38` folding
        // to `inf` freezes an overflow no source constant asked for. A mask is
        // not a float and neither is a word, so the guard sees neither. The one
        // exempt op with a real answer that can be non-finite is `If`, which
        // hands an arm through and computes nothing. `Float` is not exempt: a
        // word that reads as an infinity or a NaN stays the word it is, and
        // the target reinterprets it.
        if let Lit::Real(real) = result
            && !real.is_finite()
            && op != OpKind::If
        {
            return None;
        }

        Some(result)
    }

    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self)
    }
}

impl Rewrite for ConstantFold {
    fn name(&self) -> &str {
        "constant-fold"
    }

    fn root_shapes(&self) -> RootShapes {
        RootShapes::every_op()
    }

    fn apply(&self, egraph: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        // The operation and its arguments, each a constant. A shift's count
        // is read off the node, where it is already a valid count, and is
        // an argument all the same: the folder asks the one question of
        // `[x, count]` that it asks of every operation. The arguments are a
        // prefix of an inline array, as a node's operands are: no operation
        // takes more than `MAX_FOLD_ARGUMENTS`, so the prefix always fits.
        let mut buffer = [Lit::Real(0.0); MAX_FOLD_ARGUMENTS];
        let (op, arity) = match node {
            ENode::Fold { .. } => return Self::index_sum(egraph, node),
            ENode::Op {
                op: OpKind::Div,
                children,
            } if constant_of(egraph, children[0]).is_none() => {
                return Self::integer_ratio(egraph, children[0], children[1]);
            }
            ENode::Op { op, children } => {
                for (slot, &child_id) in buffer.iter_mut().zip(children.iter()) {
                    *slot = constant_of(egraph, child_id)?;
                }
                (*op, children.len())
            }
            ENode::Shift {
                direction,
                count,
                operand,
            } => {
                buffer[0] = constant_of(egraph, *operand)?;
                buffer[1] = Lit::Real(count.literal());
                let op = direction.op();
                (op, op.arity())
            }
            _ => return None,
        };
        let result = Self::evaluate(op, &buffer[..arity])?;
        Some(RewriteAction::Create(ENode::Const(result)))
    }
}

/// The first literal in `class`, if it holds one.
fn constant_of(egraph: &EGraph, class: EClassId) -> Option<Lit> {
    egraph.nodes(class).find_map(ENode::literal)
}

/// `args` as reals, into `out`, when every one of them is a real.
fn reals_of<'a>(args: &[Lit], out: &'a mut [f32; MAX_FOLD_ARGUMENTS]) -> Option<&'a [f32]> {
    for (slot, lit) in out.iter_mut().zip(args) {
        *slot = lit.real()?;
    }
    Some(&out[..args.len()])
}

// ============================================================================
// Rule Collection
// ============================================================================

/// All algebraic rules derived from InversePair trait.
#[must_use]
pub fn inverse_pair_rules() -> Vec<Box<dyn Rewrite>> {
    vec![
        // AddNeg: a - b → a + neg(b), neg(neg(x)) → x, etc.
        Canonicalize::<AddNeg>::new(),
        Involution::<AddNeg>::new(),
        Cancellation::<AddNeg>::new(),
        InverseAnnihilation::<AddNeg>::new(),
        // MulRecip: a / b → a * recip(b), recip(recip(x)) → x, etc.
        Canonicalize::<MulRecip>::new(),
        Involution::<MulRecip>::new(),
        Cancellation::<MulRecip>::new(),
        InverseAnnihilation::<MulRecip>::new(),
    ]
}

/// Basic algebraic rules (commutativity, identity, annihilator, etc.).
#[must_use]
pub fn basic_algebra_rules() -> Vec<Box<dyn Rewrite>> {
    vec![
        // Constant folding: op(const, ...) → const
        // MUST come first to enable other rules to work fully
        ConstantFold::new(),
        // Commutativity
        Commutative::new(OpKind::Add),
        Commutative::new(OpKind::Mul),
        Commutative::new(OpKind::Min),
        Commutative::new(OpKind::Max),
        // Identity elements: x + 0 → x, x * 1 → x
        Identity::new(OpKind::Add),
        Identity::new(OpKind::Mul),
        // Annihilators: x * 0 → 0
        Annihilator::new(OpKind::Mul),
        // Idempotent: min(x,x) → x, max(x,x) → x
        Idempotent::new(OpKind::Min),
        Idempotent::new(OpKind::Max),
        // Distributivity: a * (b + c) → a*b + a*c
        Distributive::new(OpKind::Mul, OpKind::Add),
        // Factoring: a*b + a*c → a * (b + c)
        Factor::new(OpKind::Add, OpKind::Mul),
        // Doubling/Halving: a + a ↔ 2 * a
        Doubling::new(),
        Halving::new(),
        // Associativity (L→R): (a op b) op c → a op (b op c)
        Associative::new(OpKind::Add),
        Associative::new(OpKind::Mul),
        Associative::new(OpKind::Min),
        Associative::new(OpKind::Max),
        // Reverse associativity (R→L): a op (b op c) → (a op b) op c
        ReverseAssociative::new(OpKind::Add),
        ReverseAssociative::new(OpKind::Mul),
        ReverseAssociative::new(OpKind::Min),
        ReverseAssociative::new(OpKind::Max),
    ]
}

/// All algebra rules combined.
#[must_use]
pub fn algebra_rules() -> Vec<Box<dyn Rewrite>> {
    let mut rules = inverse_pair_rules();
    rules.extend(basic_algebra_rules());
    rules
}

#[cfg(test)]
mod platform_specific_fold_tests {
    use super::*;
    use crate::search::egraph::rewrite::{Rewrite, RewriteAction};
    use crate::search::egraph::{EGraph, ENode};

    #[test]
    fn exact_index_sums_respect_bounds_stride_and_binder() {
        use crate::ir::{Binder, Bound, Fold};
        let mut g = EGraph::new();
        let binder = Binder::from_slot(0).unwrap();
        let acc = Binder::from_slot(1).unwrap();
        let i = g.add(ENode::Var(binder.var()));
        let acc_c = g.add(ENode::Var(acc.var()));
        let x = g.add(ENode::Var(0));
        let negative = g.add(ENode::constant(-3.0));
        let zero = g.add(ENode::constant(0.0));
        let one = g.add(ENode::constant(1.0));
        let sum_i = g.add(ENode::apply(OpKind::Add, &[acc_c, i]));
        let sum_x = g.add(ENode::apply(OpKind::Add, &[acc_c, x]));
        let prod_i = g.add(ENode::apply(OpKind::Mul, &[acc_c, i]));
        let sum = |lo, hi, step, body| {
            let step_c = if body == i { sum_i } else { sum_x };
            let node = ENode::fold(Fold::strided(binder, acc, step), [lo, hi], [zero, step_c]);
            assert!(ConstantFold.root_shapes().admits(&node));
            match ConstantFold.apply(&g, i, &node) {
                None => None,
                Some(RewriteAction::Create(ENode::Const(Lit::Real(n)))) => Some(n),
                other => panic!("unexpected sum rewrite {other:?}"),
            }
        };
        use Bound::{Lit as Fixed, Value};
        for step in [1, 2, 3, 7] {
            for lo in [0, 1, 17] {
                let hi = lo + 9 * step;
                let want: u64 = (lo..hi).step_by(step as usize).sum();
                assert_eq!(sum(Fixed(lo), Fixed(hi), step, i), Some(want as f32));
            }
        }
        let m = Fold::EXACT_BOUND / 2;
        assert_eq!(
            sum(Fixed(m - 1), Fixed(m + 3), 2, i),
            Some(Fold::EXACT_BOUND as f32)
        );
        assert_eq!(sum(Fixed(m), Fixed(m + 2), 1, i), None);
        assert_eq!(sum(Fixed(0), Fixed(Fold::EXACT_BOUND), 1, i), None);
        assert_eq!(sum(Fixed(6), Fixed(6), 1, i), None);
        assert_eq!(sum(Value(negative), Fixed(6), 1, i), None);
        assert_eq!(sum(Fixed(1), Value(x), 1, i), None);
        assert_eq!(sum(Fixed(1), Fixed(6), 1, x), None);
        let product = ENode::fold(Fold::new(binder, acc), [Fixed(1), Fixed(5)], [one, prod_i]);
        assert!(ConstantFold.apply(&g, i, &product).is_none());
    }

    #[test]
    fn exact_coefficient_division_preserves_other_readers() {
        use crate::search::egraph::{Budget, Optimizer, RuleSet};
        let limit = crate::ir::Fold::EXACT_BOUND as f32;
        for (n, d, q) in [
            (42., 7., 6.),
            (-42., 7., -6.),
            (limit, -2., -limit / 2.),
            (-limit, -limit, 1.),
        ] {
            for swap in [false, true] {
                let mut opt = Optimizer::production()
                    .rules(RuleSet::new(vec![ConstantFold::new()]))
                    .budget(Budget::Applications(1));
                let mut g = opt.egraph();
                let x = g.add(ENode::Var(0));
                let a = g.add(ENode::constant(n));
                let b = g.add(ENode::constant(d));
                let factors = if swap { [a, x] } else { [x, a] };
                let product = g.add(ENode::apply(OpKind::Mul, &factors));
                let quotient = g.add(ENode::apply(OpKind::Div, &[product, b]));
                let reader = g.add(ENode::apply(OpKind::Add, &[product, quotient]));
                assert_eq!(opt.saturate_term(&mut g).applications, 1);
                let k = g.add(ENode::constant(q));
                let reduced = g.add(ENode::apply(OpKind::Mul, &[x, k]));
                assert_eq!(g.find(quotient), g.find(reduced));
                assert_ne!(g.find(product), g.find(reduced));
                assert!(
                    g.nodes(product)
                        .any(|n| *n == ENode::apply(OpKind::Mul, &factors))
                );
                assert!(g.nodes(reader).any(|n| n.binary_operands().is_some_and(
                    |(p, r)| g.find(p) == g.find(product) && g.find(r) == g.find(reduced)
                )));
            }
        }
    }

    #[test]
    fn inexact_or_undefined_coefficients_stay_in_the_graph() {
        let limit = crate::ir::Fold::EXACT_BOUND as f32;
        for (n, d) in [
            (13., 3.),
            (0., 3.),
            (3., 0.),
            (3., -0.),
            (1.5, 0.5),
            (limit + 2., 2.),
            (-limit - 2., 2.),
            (f32::INFINITY, 1.),
        ] {
            let mut g = EGraph::new();
            let x = g.add(ENode::Var(0));
            let a = g.add(ENode::constant(n));
            let b = g.add(ENode::constant(d));
            let product = g.add(ENode::apply(OpKind::Mul, &[x, a]));
            let op = ENode::apply(OpKind::Div, &[product, b]);
            let id = g.add(op);
            assert!(ConstantFold.apply(&g, id, &op).is_none(), "{n} / {d}");
        }
    }

    #[test]
    fn fixed_predicates_keep_only_the_reachable_symbolic_arm() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let zero = a.push_const(0.);
        let one = a.push_const(1.);
        let positive = a.push_binary(OpKind::Lt, zero, one);
        let negative = a.push_binary(OpKind::Lt, one, zero);
        let both = a.push_binary(OpKind::BitAnd, positive, negative);
        let inner = a.push_ternary(OpKind::If, both, x, y);
        let outer = a.push_ternary(OpKind::If, positive, inner, x);
        assert_eq!(ConstantFold::specialize(&mut a, outer), y);

        let boundary = a.push_const(f32::NAN);
        let unordered = a.push_binary(OpKind::Gt, boundary, zero);
        let unknown = a.push_ternary(OpKind::If, unordered, x, y);
        assert_eq!(ConstantFold::specialize(&mut a, unknown), unknown);
        let estimate = a.push_unary(OpKind::Recip, one);
        assert_eq!(ConstantFold::specialize(&mut a, estimate), estimate);
        let dynamic = a.push_binary(OpKind::Lt, x, zero);
        let select = a.push_ternary(OpKind::If, dynamic, x, y);
        assert_eq!(ConstantFold::specialize(&mut a, select), select);
    }

    /// Drive `ConstantFold::apply` directly on `op(lits...)` and report the
    /// literal it folded to, if any.
    fn folds_lit(op: OpKind, args: &[Lit]) -> Option<Lit> {
        let mut eg = EGraph::new();
        let children: Vec<_> = args.iter().map(|&v| eg.add(ENode::Const(v))).collect();
        let node = ENode::apply(op, &children);
        let id = eg.add(node);
        match ConstantFold.apply(&eg, id, &node) {
            Some(RewriteAction::Create(ENode::Const(lit))) => Some(lit),
            _ => None,
        }
    }

    /// `folds_lit` over reals, for the arithmetic rows.
    fn folds(op: OpKind, args: &[f32]) -> Option<f32> {
        let args: Vec<Lit> = args.iter().map(|&v| Lit::Real(v)).collect();
        folds_lit(op, &args).and_then(Lit::real)
    }

    /// A word read back as a real folds when the real is finite and is left
    /// alone when it is not: `Float` is not exempt from the folder's guard.
    #[test]
    fn a_word_read_as_a_non_finite_real_is_not_folded() {
        let float = |word: u32| folds_lit(OpKind::Float, &[Lit::Int(word as i32)]);
        assert_eq!(float(0x3f80_0000), Some(Lit::Real(1.0)));
        for word in [0x7f80_0000, 0xff80_0000, 0x7fc0_0001] {
            assert_eq!(float(word), None, "{word:#010x}");
        }
    }

    /// The folder gathers an operation's arguments into a buffer of
    /// `MAX_FOLD_ARGUMENTS`; a wider operation would have nowhere to go, so
    /// the day one exists this fails instead of the folder.
    #[test]
    fn every_operation_fits_the_folders_argument_buffer() {
        for kind in OpKind::all() {
            assert!(
                kind.arity() <= MAX_FOLD_ARGUMENTS,
                "{kind:?} takes {} arguments, past the folder's {MAX_FOLD_ARGUMENTS}",
                kind.arity()
            );
        }
    }

    /// A shift folds over a constant operand by the count it carries, to the
    /// value the op evaluates to, in every direction; an operand that is not
    /// a constant leaves nothing to fold.
    #[test]
    fn a_shift_folds_by_the_count_its_node_carries() {
        use crate::ir::ShiftCount;
        use crate::search::egraph::ShiftDirection;

        let operand = Lit::Int(i32::MIN | 0x3fc0_0001);
        for direction in ShiftDirection::ALL {
            for bits in 0..ShiftCount::WORD_BITS {
                let count = ShiftCount::from_literal(bits as f32).expect("in range");
                let mut eg = EGraph::new();
                let constant = eg.add(ENode::Const(operand));
                let node = ENode::Shift {
                    direction,
                    count,
                    operand: constant,
                };
                let id = eg.add(node);
                let folded = match ConstantFold.apply(&eg, id, &node) {
                    Some(RewriteAction::Create(ENode::Const(lit))) => Some(lit),
                    _ => None,
                };
                let expected = direction
                    .op()
                    .eval_binary(operand, Lit::Real(count.literal()));
                assert!(expected.is_some(), "{direction:?} by {bits}");
                assert_eq!(folded, expected, "{direction:?} by {bits}");
            }
        }

        let mut eg = EGraph::new();
        let x = eg.add(ENode::Var(0));
        let w = eg.add(ENode::apply(OpKind::Bits, &[x]));
        let node = ENode::Shift {
            direction: ShiftDirection::Left,
            count: ShiftCount::from_literal(3.0).expect("in range"),
            operand: w,
        };
        let id = eg.add(node);
        assert!(ConstantFold.apply(&eg, id, &node).is_none());
    }

    /// The word arithmetic folds two integers to the integer it wraps to, and
    /// declines a real operand: its bits are a word only through `Bits`.
    #[test]
    fn a_word_op_folds_integers_and_only_integers() {
        const MIN: i32 = i32::MIN;
        for (op, a, b, want) in [
            (OpKind::BitXor, -1, MIN, i32::MAX),
            (OpKind::ISub, MIN, 1, i32::MAX),
            (OpKind::IMul, MIN, -1, MIN),
            (OpKind::IMin, MIN, 0, MIN),
            (OpKind::IMax, -1, 0, 0),
            (OpKind::UMin, -1, 0, 0),
            (OpKind::UAddSat, MIN, MIN, -1),
        ] {
            assert_eq!(
                folds_lit(op, &[Lit::Int(a), Lit::Int(b)]),
                Some(Lit::Int(want)),
                "{op:?}({a}, {b})"
            );
            assert_eq!(op.eval_binary(Lit::Real(1.0), Lit::Real(2.0)), None);
            assert_eq!(op.eval_binary(Lit::Int(a), Lit::Real(2.0)), None);
        }
        // Column 0 is 3 and column 1 is 6; every byte of 0x0302_0103 picks.
        let [m0, m1, x] = [0x0603, 0, 0x0302_0103].map(Lit::Int);
        for (op, want) in [
            (OpKind::BitMatXor, 0x0506_0305),
            (OpKind::BitMatOr, 0x0706_0307),
        ] {
            assert_eq!(folds_lit(op, &[m0, m1, x]), Some(Lit::Int(want)), "{op:?}");
            assert_eq!(op.eval_ternary(m0, m1, Lit::Real(1.0)), None, "{op:?}");
        }
    }

    /// The folder runs on the BUILD host; the constant it bakes in executes on
    /// the TARGET. For ops whose answer differs between targets it must decline,
    /// or a cross-compile silently ships the build machine's arithmetic.
    #[test]
    fn folds_rounding_ties_to_even() {
        // Every target rounds a tie to even (`vroundps` imm 0x00, `FRINTN`),
        // so the build host's answer is the target's.
        assert_eq!(folds(OpKind::Round, &[2.5]), Some(2.0));
        assert_eq!(folds(OpKind::Round, &[-1.5]), Some(-2.0));
        assert_eq!(folds(OpKind::Round, &[0.5]), Some(0.0));
        assert_eq!(folds(OpKind::Round, &[2.4]), Some(2.0));
        assert_eq!(folds(OpKind::Round, &[2.6]), Some(3.0));
    }

    /// Inputs in `[-0.5, -0.0]` round to `-0.0` on every target, so the fold
    /// keeps the sign: `1.0 / x` would make a lost one `+inf` for `-inf`.
    #[test]
    fn round_folds_keep_the_sign_of_zero() {
        let negative_zero = Some((-0.0f32).to_bits());
        for x in [-0.2f32, -0.4, -0.0, -0.5] {
            assert_eq!(
                folds(OpKind::Round, &[x]).map(f32::to_bits),
                negative_zero,
                "round({x})"
            );
        }
        assert_eq!(folds(OpKind::Round, &[-0.6]), Some(-1.0));
        assert_eq!(
            folds(OpKind::Round, &[0.2]).map(f32::to_bits),
            Some(0.0f32.to_bits())
        );
    }

    #[test]
    fn declines_platform_specific_nan_min_max() {
        let nan = f32::NAN;
        // x86 yields the second operand, aarch64 propagates the NaN.
        assert_eq!(folds(OpKind::Min, &[nan, 1.0]), None);
        assert_eq!(folds(OpKind::Min, &[1.0, nan]), None);
        assert_eq!(folds(OpKind::Max, &[nan, 1.0]), None);
        // Without a NaN the targets agree and folding proceeds.
        assert_eq!(folds(OpKind::Min, &[1.0, 2.0]), Some(1.0));
        assert_eq!(folds(OpKind::Max, &[1.0, 2.0]), Some(2.0));
    }

    /// Opposite-signed zeros are the non-NaN case where Min/Max still diverge:
    /// x86 picks by operand order (`-0.0 < 0.0` is false, so the second wins),
    /// aarch64 `FMIN` picks `-0.0` and `FMAX` picks `+0.0`. `==` cannot tell
    /// them apart, but `1.0 / x` makes it `+inf` versus `-inf`.
    #[test]
    fn declines_signed_zero_min_max() {
        assert_eq!(folds(OpKind::Min, &[-0.0, 0.0]), None);
        assert_eq!(folds(OpKind::Min, &[0.0, -0.0]), None);
        assert_eq!(folds(OpKind::Max, &[-0.0, 0.0]), None);
        // Same-signed zeros are indistinguishable, so folding is fine.
        assert_eq!(
            folds(OpKind::Min, &[0.0, 0.0]).map(f32::to_bits),
            Some(0.0f32.to_bits())
        );
    }

    /// A build on x86 can still be targeting NEON. Refuse every
    /// argument, including powers of two that x86 divides exactly.
    #[test]
    fn never_folds_reciprocal_estimates() {
        for x in [3.0f32, 2.0, 1.0, 0.5, 16.0] {
            assert_eq!(
                folds(OpKind::Recip, &[x]),
                None,
                "recip({x}) is an estimate"
            );
            assert_eq!(
                folds(OpKind::Rsqrt, &[x]),
                None,
                "rsqrt({x}) is an estimate"
            );
        }
    }

    /// `MulAdd` always folds, and the fold rounds once. One rounding (an FMA
    /// instruction) versus two (`mulps` then `addps`, or a decomposition under
    /// register pressure) is precision inside the language's contract, never a
    /// different value, so no argument is refused.
    #[test]
    fn folds_muladd_unconditionally_with_one_rounding() {
        // One rounding gives 8194.001, two give 8194.0: the fold is the former.
        assert_eq!(
            folds(OpKind::MulAdd, &[1.000_000_1, 4097.0, 4097.0]).map(f32::to_bits),
            Some(libm::fmaf(1.000_000_1, 4097.0, 4097.0).to_bits())
        );
        assert_eq!(folds(OpKind::MulAdd, &[2.0, 3.0, 4.0]), Some(10.0));
    }

    /// A folded comparison is a mask, the literal every backend tabulates as
    /// the all-ones or all-zero lane an executed comparison writes — never a
    /// float, so a folded `1.0` can no longer blend `7.0` against `9.0` into
    /// `4.5`.
    #[test]
    fn comparison_folds_produce_masks() {
        let (t, f) = (Lit::Mask(true), Lit::Mask(false));
        let real = |v: f32| Lit::Real(v);
        assert_eq!(folds_lit(OpKind::Lt, &[real(1.0), real(2.0)]), Some(t));
        assert_eq!(folds_lit(OpKind::Lt, &[real(2.0), real(1.0)]), Some(f));
        assert_eq!(folds_lit(OpKind::Eq, &[real(2.0), real(2.0)]), Some(t));
        assert_eq!(folds_lit(OpKind::Ne, &[real(2.0), real(2.0)]), Some(f));
        // And such a mask selects an arm whole. (`If` is the consumer this
        // test folds; the end-to-end path through a real `and` is covered by
        // `pixelflow-codegen/src/pipeline/tests/transcendental_jit.rs`.)
        assert_eq!(
            folds_lit(OpKind::If, &[t, real(7.0), real(9.0)]),
            Some(real(7.0))
        );
        assert_eq!(
            folds_lit(OpKind::If, &[f, real(7.0), real(9.0)]),
            Some(real(9.0))
        );
        // The two quantifiers' identities are masks, and conjoin as truths.
        assert_eq!(folds_lit(OpKind::BitAnd, &[t, f]), Some(f));
        assert_eq!(folds_lit(OpKind::BitOr, &[t, f]), Some(t));
    }

    /// The NaN whose lane a true mask shares is a different literal: it is
    /// not a condition `If` will select by, and it does not fold as one.
    #[test]
    fn a_nan_is_not_a_mask_to_the_folder() {
        let nan = Lit::Real(f32::from_bits(u32::MAX));
        assert_eq!(
            OpKind::If.eval_ternary(nan, Lit::Real(7.0), Lit::Real(9.0)),
            None
        );
    }
}

#[cfg(test)]
mod port_tests {
    use super::{common_ports, factor_inputs};
    #[test]
    fn factor_visits_products_after_a_leaf_on_either_side() {
        use super::{EGraph, ENode, Factor, OpKind, Rewrite, RewriteAction};
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let one = g.add(ENode::constant(1.0));
        let x1 = g.add(ENode::apply(OpKind::Mul, &[x, one]));
        let xy = g.add(ENode::apply(OpKind::Mul, &[x, y]));
        assert_eq!(g.union(x, x1), x);
        g.rebuild();
        assert_eq!(g.nodes(x).next(), Some(&ENode::Var(0)));
        let factor = Factor::new(OpKind::Add, OpKind::Mul);
        for (left, right, u, v) in [(x, xy, one, y), (xy, x, y, one)] {
            let node = ENode::apply(OpKind::Add, &[left, right]);
            let site = g.add(node);
            let Some(RewriteAction::Factor {
                common,
                unique_l,
                unique_r,
                ..
            }) = factor.apply(&g, site, &node)
            else {
                panic!("failed to see x*1 beside x")
            };
            assert_eq!([common, unique_l, unique_r], [x, u, v]);
        }
    }

    #[test]
    fn sparse_contraction_agrees_with_one_hot_and_original_order() {
        for assignment in 0u16..256 {
            let [a, b, c, d] = std::array::from_fn(|i| (assignment >> (2 * i)) & 3);
            let l = [a, b];
            let r = [c, d];
            let mut expected = 0u8;
            for (i, &left) in l.iter().enumerate() {
                for (j, &right) in r.iter().enumerate() {
                    let dot = (0..4).fold(false, |p, k| p ^ ((left == k) & (right == k)));
                    expected |= u8::from(dot) << (2 * i + j);
                }
            }
            let mask = common_ports(l, r);
            assert_eq!(mask, expected);
            // Distinct site labels expose wrong tie-breaking even when
            // every operand already belongs to the same class.
            let old = if a == c {
                Some([0, 1, 3])
            } else if a == d {
                Some([0, 1, 2])
            } else if b == c {
                Some([1, 0, 3])
            } else if b == d {
                Some([1, 0, 2])
            } else {
                None
            };
            let mut bindings = factor_inputs(mask, [0, 1], [2, 3]);
            let first = bindings.next().map(|(_, inputs)| inputs);
            assert_eq!(first, old);
            assert_eq!(
                usize::from(first.is_some()) + bindings.count(),
                mask.count_ones() as usize
            );
        }
    }
}
