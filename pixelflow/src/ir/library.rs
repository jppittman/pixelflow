//! What the language builds from its primitives: one definition each.
//!
//! `fract`, `hypot` and `clamp` are library, not primitives: no instruction
//! computes any of them, so an IR node for one bought nothing but a
//! decomposition every backend and the e-graph wrote for itself (and
//! `Clamp`'s copies disagreed on `lo > hi`). A derivative is a primitive,
//! `Dwrt`, whose axis rides as a `Const` operand — the encoding the
//! e-graph's `ChainRule` and `passes::lower_dwrt` read back.
//!
//! Each is written once, here, over [`Terms`]: wherever a term is built
//! node by node. Both front ends build through the same definition —
//! `kernel!`'s lowering over an [`ExprArena`], and [`Kernel`]'s methods over
//! kernel values — so `X.fract()` in the syntax and `Kernel::x().fract()`
//! are one program (pinned by canonical key in
//! `pixelflow-compiler/tests/the_library_is_the_builders.rs`), and a change
//! to a definition reaches both.
//!
//! Why generic, and not an arena function a `Kernel` round-trips through:
//! a `Kernel` is built one operation at a time, holding its operands, and is
//! laid out once from that term. Building the definition in an arena and
//! adopting it would make it one opaque piece, laid out in the arena's order
//! rather than the term's. Over [`Terms`] each representation builds the
//! definition its own way: an arena node by node, a `Kernel` operation by
//! operation.
//!
//! [`Kernel`]: crate::ir::Kernel

use crate::ir::arena::{Axis, ExprArena, ExprId};
use crate::ir::kind::OpKind;

/// Keeps [`Terms`] the IR's: a composite is defined here, over the
/// representations the IR has, and a third is added here too.
pub(crate) mod sealed {
    /// Implemented by each representation [`Terms`](super::Terms) builds.
    pub trait Sealed {}
}

/// Somewhere a term is built node by node: an [`ExprArena`], naming a term
/// by its [`ExprId`], or kernel values, naming one by the `Kernel` it is.
///
/// Sealed: the definitions in this module are written against it so that
/// each has one body, not so that a caller can build them somewhere new.
pub trait Terms: sealed::Sealed {
    /// How a term built here is named.
    type Term: Clone;

    /// The literal `value`.
    fn constant(&mut self, value: f32) -> Self::Term;

    /// `op(operand)`.
    fn unary(&mut self, op: OpKind, operand: Self::Term) -> Self::Term;

    /// `op(a, b)`, for `[a, b]`.
    fn binary(&mut self, op: OpKind, operands: [Self::Term; 2]) -> Self::Term;

    /// `op(a, b, c)`, for `[a, b, c]`.
    fn ternary(&mut self, op: OpKind, operands: [Self::Term; 3]) -> Self::Term;

    /// `a + b`.
    fn add(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Add, [a, b])
    }

    /// `a − b`.
    fn sub(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Sub, [a, b])
    }

    /// `a · b`.
    fn mul(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Mul, [a, b])
    }

    /// `a / b`, an exact quotient.
    fn div(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Div, [a, b])
    }

    /// `max(a, b)`.
    fn max(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Max, [a, b])
    }

    /// `a > b`, as a mask.
    fn gt(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Gt, [a, b])
    }

    /// Greater than or equal, as a mask.
    fn ge(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Ge, [a, b])
    }

    /// Natural logarithm.
    fn ln(&mut self, a: Self::Term) -> Self::Term {
        self.unary(OpKind::Ln, a)
    }

    /// Base-two logarithm.
    fn log2(&mut self, a: Self::Term) -> Self::Term {
        self.unary(OpKind::Log2, a)
    }

    /// `a < b`, as a mask.
    fn lt(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::Lt, [a, b])
    }

    /// The bitwise and of two masks.
    fn and(&mut self, a: Self::Term, b: Self::Term) -> Self::Term {
        self.binary(OpKind::BitAnd, [a, b])
    }

    /// `√a`.
    fn sqrt(&mut self, a: Self::Term) -> Self::Term {
        self.unary(OpKind::Sqrt, a)
    }

    /// `mask ? if_true : if_false`.
    fn select(
        &mut self,
        mask: Self::Term,
        if_true: Self::Term,
        if_false: Self::Term,
    ) -> Self::Term {
        self.ternary(OpKind::If, [mask, if_true, if_false])
    }
}

impl sealed::Sealed for ExprArena {}

impl Terms for ExprArena {
    type Term = ExprId;

    fn constant(&mut self, value: f32) -> ExprId {
        self.push_const(value)
    }

    fn unary(&mut self, op: OpKind, operand: ExprId) -> ExprId {
        self.push_unary(op, operand)
    }

    fn binary(&mut self, op: OpKind, [a, b]: [ExprId; 2]) -> ExprId {
        self.push_binary(op, a, b)
    }

    fn ternary(&mut self, op: OpKind, [a, b, c]: [ExprId; 3]) -> ExprId {
        self.push_ternary(op, a, b, c)
    }
}

/// `x − ⌊x⌋`: the fractional part, in `[0, 1)` for a finite `x`.
pub fn fract<T: Terms>(terms: &mut T, x: T::Term) -> T::Term {
    let floor = terms.unary(OpKind::Floor, x.clone());
    terms.binary(OpKind::Sub, [x, floor])
}

/// `√(x² + y²)`: the length of `(x, y)`.
pub fn hypot<T: Terms>(terms: &mut T, [x, y]: [T::Term; 2]) -> T::Term {
    let xx = terms.binary(OpKind::Mul, [x.clone(), x]);
    let yy = terms.binary(OpKind::Mul, [y.clone(), y]);
    let sum = terms.binary(OpKind::Add, [xx, yy]);
    terms.unary(OpKind::Sqrt, sum)
}

/// `min(max(x, lo), hi)`: `x` held to `[lo, hi]`. Bounds with `lo > hi`
/// give `hi`, as the composition says.
pub fn clamp<T: Terms>(terms: &mut T, x: T::Term, [lo, hi]: [T::Term; 2]) -> T::Term {
    let floored = terms.binary(OpKind::Max, [x, lo]);
    terms.binary(OpKind::Min, [floored, hi])
}

/// `∂e/∂axis`, resolved symbolically when the kernel is baked: `Dwrt(e,
/// axis)`, the axis's `Var` index as a `Const` operand.
///
/// Left unresolved on purpose: a warp applied afterwards substitutes into
/// `e`'s coordinates, and the chain rule then differentiates the warped
/// function (`pixelflow-compiler/tests/derivative_under_warp.rs`).
pub fn derivative<T: Terms>(terms: &mut T, e: T::Term, axis: Axis) -> T::Term {
    let axis = terms.constant(f32::from(axis.var()));
    terms.binary(OpKind::Dwrt, [e, axis])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::expr::ExprData;
    use crate::ir::lit::Lit;
    use alloc::vec::Vec;

    /// The children of the node at `id`, which must apply `op` to exactly
    /// `N` of them.
    fn operands<const N: usize>(a: &ExprArena, id: ExprId, op: OpKind) -> [ExprId; N] {
        let n = a.at(id);
        assert_eq!(*n, ExprData::Op(op), "{op:?}, got {}", a.display(id));
        let kids: Vec<ExprId> = n.children().map(|c| a.id_of(c)).collect();
        kids.try_into()
            .unwrap_or_else(|kids: Vec<ExprId>| panic!("{op:?} over {} operands", kids.len()))
    }

    /// Each composite is the nodes its doc says, over an arena.
    #[test]
    fn each_composite_is_the_term_it_denotes() {
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(Axis::X.var()), a.push_var(Axis::Y.var()));

        let f = fract(&mut a, x);
        let [minuend, floor] = operands(&a, f, OpKind::Sub);
        assert_eq!(minuend, x);
        assert_eq!(operands(&a, floor, OpKind::Floor), [x]);

        let h = hypot(&mut a, [x, y]);
        let [sum] = operands(&a, h, OpKind::Sqrt);
        let [xx, yy] = operands(&a, sum, OpKind::Add);
        assert_eq!(operands(&a, xx, OpKind::Mul), [x, x]);
        assert_eq!(operands(&a, yy, OpKind::Mul), [y, y]);

        let (lo, hi) = (a.push_const(0.0), a.push_const(1.0));
        let c = clamp(&mut a, x, [lo, hi]);
        let [floored, upper] = operands(&a, c, OpKind::Min);
        assert_eq!(upper, hi);
        assert_eq!(operands(&a, floored, OpKind::Max), [x, lo]);
    }

    /// A derivative's axis is its `Var` index as a `Const`, the encoding
    /// `passes::lower_dwrt` reads back: it differentiates `x·y` by `y`.
    #[test]
    fn a_derivative_names_its_axis_as_lower_dwrt_reads_it() {
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(Axis::X.var()), a.push_var(Axis::Y.var()));
        let xy = a.push_binary(OpKind::Mul, x, y);
        let d = derivative(&mut a, xy, Axis::Y);
        let [e, axis] = operands(&a, d, OpKind::Dwrt);
        assert_eq!(e, xy);
        assert_eq!(*a.at(axis), ExprData::Const(Lit::Real(1.0)));
        let lowered = crate::ir::passes::lower_dwrt(&mut a, d).expect("lowers");
        let mut stack = alloc::vec![a.at(lowered)];
        while let Some(n) = stack.pop() {
            assert_ne!(n.kind(), OpKind::Dwrt, "{}", a.display(lowered));
            stack.extend(n.children());
        }
    }
}
