//! Fixture builders for `pixelflow-ir`'s own bench/integration-test binaries,
//! and for the one `pixelflow-search` unit test that needs a `Dag<ExprData>`
//! built directly rather than round-tripped through `ExprArena`.
//!
//! `benches/` and `tests/` are separate Cargo targets that link against this
//! crate the same way an external crate would — they see only `pub` items,
//! never `pub(crate)` ones — so they cannot call `dag::Builder`/`dag::Id`
//! directly now that those are sealed to this crate. This module is the one
//! place that still can: it is `pub` (a bench/test binary has no other way
//! in), `#[doc(hidden)]` (it is not API — nothing here is meant to be
//! discovered, only called by the three fixed call sites above), and its
//! functions return only the consumption vocabulary (`Rooted<T>`), never an
//! `Id` or a `Builder`. Calling one of these teaches a caller nothing about
//! how a `Dag` is built.

use crate::ir::dag::{Builder, Id, Rooted};

use crate::ir::kind::OpKind;

/// The shared node payload for the two generic-`Dag` fixtures below. Its
/// shape is arbitrary — nothing reads it as anything but an opaque `T`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Payload {
    Var(u8),
    Const(u32),
    Op(OpKind),
}

impl crate::ir::dag::Intern for Payload {
    type Identity = Self;

    fn identity(&self) -> Self {
        self.clone()
    }
}

/// How a fixture adds a node.
#[derive(Clone, Copy)]
pub enum Consing {
    /// `Builder::intern`: an equal node is the same node.
    Interned,
    /// `Builder::push_unique`: every push is a new node.
    Unique,
}

impl Consing {
    fn push(self, b: &mut Builder<Payload>, value: Payload, kids: &[Id]) -> Id {
        match self {
            Self::Interned => b.intern(value, kids),
            Self::Unique => b.push_unique(value, kids),
        }
    }
}

/// `benches/dag_vs_arena.rs`'s `build/no_sharing` case: `((x*s0 + y*s0) +
/// (x*s1 + y*s1) + ...)`, N terms, no two subtrees equal — the worst case
/// for consing. `consing` is what the bench compares.
#[must_use]
pub fn dag_no_sharing(n: u32, consing: Consing) -> Rooted<Payload> {
    let mut b: Builder<Payload> = Builder::with_capacity(6 * n as usize + 4, 0);
    let x = consing.push(&mut b, Payload::Var(0), &[]);
    let y = consing.push(&mut b, Payload::Var(1), &[]);
    let mut acc = consing.push(&mut b, Payload::Const(0.0f32.to_bits()), &[]);
    for i in 0..n {
        let s = consing.push(&mut b, Payload::Const((i as f32 + 1.0).to_bits()), &[]);
        let xs = consing.push(&mut b, Payload::Op(OpKind::Mul), &[x, s]);
        let ys = consing.push(&mut b, Payload::Op(OpKind::Mul), &[y, s]);
        let term = consing.push(&mut b, Payload::Op(OpKind::Add), &[xs, ys]);
        acc = consing.push(&mut b, Payload::Op(OpKind::Add), &[acc, term]);
    }
    b.finish(&[acc])
}

/// `benches/dag_vs_arena.rs`'s `build/naive_sharing` and `traverse` cases:
/// `d0 + d1 + ... + d(N-1)`, each `di` a freshly re-pushed copy of the same
/// 4-node subtree `(x*c + y*c)` — the caller-doesn't-track-sharing case
/// `intern` exists to collapse.
#[must_use]
pub fn dag_naive_sharing(n: u32, consing: Consing) -> Rooted<Payload> {
    let mut b: Builder<Payload> = Builder::new();
    let mut acc = consing.push(&mut b, Payload::Const(0.0f32.to_bits()), &[]);
    for _ in 0..n {
        let x = consing.push(&mut b, Payload::Var(0), &[]);
        let y = consing.push(&mut b, Payload::Var(1), &[]);
        let c = consing.push(&mut b, Payload::Const(1.5f32.to_bits()), &[]);
        let xs = consing.push(&mut b, Payload::Op(OpKind::Mul), &[x, c]);
        let ys = consing.push(&mut b, Payload::Op(OpKind::Mul), &[y, c]);
        let d = consing.push(&mut b, Payload::Op(OpKind::Add), &[xs, ys]);
        acc = consing.push(&mut b, Payload::Op(OpKind::Add), &[acc, d]);
    }
    b.finish(&[acc])
}

/// `tests/dag_scratch_allocation.rs`'s fixed 4-node graph: `x`, `y`,
/// `add = x + y`, `root = add * x`.
#[must_use]
pub fn scratch_allocation_fixture() -> Rooted<Payload> {
    let mut b: Builder<Payload> = Builder::new();
    let x = b.intern(Payload::Var(0), &[]);
    let y = b.intern(Payload::Var(1), &[]);
    let add = b.intern(Payload::Op(OpKind::Add), &[x, y]);
    let root = b.intern(Payload::Op(OpKind::Mul), &[add, x]);
    b.finish(&[root])
}
