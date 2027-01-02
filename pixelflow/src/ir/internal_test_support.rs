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

use crate::ir::dag::{Builder, Rooted};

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
