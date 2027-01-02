//! # PixelFlow IR
//!
//! The shared Intermediate Representation (IR).
//!
//! A SIMD backend abstraction (`Backend`/`SimdOps`) lived here, then moved to
//! `pixelflow-core` on 2026-08-02 (it was not IR and not codegen — it lived
//! beside `Field`, which it backed). It backed a per-batch "combinator"
//! evaluation tier that the JIT superseded; both the tier and the abstraction
//! are gone (docs/archive/plans/2026-09-06-kernel-with-a-lattice.md). `Field` now
//! reaches its two remaining constructors as inherent methods on
//! `pixelflow-core`'s own `pub(crate)` lane types, with no trait at all.

// This module is not `no_std`. It was, as the crate `pixelflow-ir`, with a
// blocking CI build that held it to `core` + `alloc`; merging it into the
// `pixelflow` crate (#1760) dropped the `std` feature and that build, and
// `store.rs`, `kernel.rs` and `arena.rs` now name `std` unconditionally.
// Whether to restore the guarantee is an open decision; see the
// `no-default-features` job in `.github/workflows/rust.yaml`.
/// Largest index representable exactly in `f32` (`2^24`).
pub const EXACT_F32_INDEX: usize = 1 << f32::MANTISSA_DIGITS;

/// Exact dyadic rationals — the constant domain the e-graph folds in, so
/// that folding cannot contradict the algebraic rewrites. See the module docs.
pub mod dyadic;

/// What a bounded reduction *is*: the algebra it folds under, the index it
/// binds, and the domain that index runs over. See the module docs for why
/// those are a type rather than three `Const` children.
pub mod fold;
pub use fold::{Binder, Bound, Fold, FoldHeader, KnownRange, Monoid, Placeholder};

pub mod contraction;
pub use contraction::Contraction;
pub mod cost;
pub use cost::{PLATFORM_COST_LEN, PlatformCostVector};
pub mod kind;
pub mod library;

/// A constant is a typed literal: a number or a mask, never a lane whose
/// bits mean one or the other by convention.
pub mod lit;
pub use lit::Lit;

pub mod operations;
pub mod variance;

pub use variance::{bounds, Traversal, Variance};

pub mod arena;
pub mod requirement;

pub mod bindings;
pub use bindings::{Bindings, Inadmissible, OpenArguments};

/// What it means for two kernels to be the same kernel: the canonical form of
/// a reachable subgraph, and the fixed-size [`KernelKey`] that digests it.
pub mod key;
// Only the key is re-exported at the root: it is a *name* other crates hold
// (a `Ref` leaf, an e-graph refusal), where `Canonical`/`canonical` are the
// machinery behind it and one consumer — the compile cache — spells the
// module out.
pub use key::KernelKey;

/// The process-global, content-addressed store a `Ref` names into.
///
/// `std` only: a global map needs a lock. Without it nothing can mint a
/// `Ref`, so nothing can need to resolve one — see the module's own docs.
pub mod store;
pub use store::{KernelRef, KernelStore, StoreStats};

/// A generic arena-backed DAG whose consumers never see the arena: nodes
/// are named by a borrowed [`dag::Node`] handle, never a raw index.
///
/// Both phases of a term are built on it: an `ExprArena`, the open phase, is
/// a `Builder` plus its declarations, and a kernel's layout, the finished
/// phase, is a `Rooted` (docs/compiler/2026-12-14-one-term-two-phases.md).
///
/// Only the consumption vocabulary — `Dag`, `Node`, `Rooted`, `Scratch`,
/// `SideTable` — is public at all. `Id`, `Key`, and `Builder` (which builds
/// a `Dag`) are `pub(crate)`: invisible outside this crate, not merely
/// unexported at the root. Memory management is a `Dag`'s own business —
/// `kernel.rs`, `expr.rs` and `arena.rs` build DAGs because they *are* this
/// crate's construction machinery; nothing further out ever needs to. A
/// caller that only ever reads a `Dag` someone handed it never notices the
/// difference.
///
/// A *new* graph should reach for this rather than hand-roll another `Vec`
/// plus index-newtype.
pub mod dag;
pub use dag::{Dag, Node, Rooted, Scratch, SideTable};

pub mod expr;
pub use expr::{
    Environment, ExprData, compute_dag_depth, depth, has_degenerate, has_var, node_count_subtree,
    retired_axis, subtree_eq,
};

/// IR-to-IR transforms: each takes an expression graph and returns another.
/// Target-blind by construction — nothing here knows which ISA it is feeding.
pub mod passes;
pub use arena::{ExprArena, ExprId};

/// One rooted term, read the same way in either phase: a node and the
/// declarations its leaves name.
pub mod term;
pub use term::Term;

/// Optimization as an endomorphism on the IR — including the identity, which
/// is what `kernel_raw!` means and what a measurement's control arm needs.
pub mod optimize;
pub use optimize::{Identity, Optimize, Rewritten, Then};

pub(crate) mod discrete;
pub mod kernel;
pub mod record;
pub use arena::BindingStage;
pub(crate) use kernel::Uniform;
pub use kernel::{
    BitMatrix, Cost, Int, Kernel, Real, Refinement, ScheduleBound, ScheduleParam, ScheduleRange,
    Word,
};

pub use kind::OpKind;
pub use kind::known_method_names;

mod shift;
pub use shift::ShiftCount;

/// Fixture builders for this crate's own `benches/`/`tests/` binaries and
/// one `pixelflow-search` unit test — the only callers still allowed to
/// know a `Dag` is built at all. `pub` only because Cargo compiles a
/// `benches/`/`tests/` target as if it were an external crate, so there is
/// no visibility short of `pub` that reaches it; `#[doc(hidden)]` keeps it
/// out of rendered docs and out of the API this crate actually advertises.
/// Not for anything else. See the module doc for why.
#[doc(hidden)]
pub mod internal_test_support;

pub(crate) mod internal {
    use super::{ExprArena, ExprId, Monoid, OpKind, arena, dag};

    pub const AXIS_ALL: [arena::Axis; arena::COORD_AXES] = arena::Axis::ALL;

    pub fn monoid_op(m: Monoid) -> OpKind {
        m.op()
    }

    pub fn monoid_of(op: OpKind) -> Option<Monoid> {
        Monoid::of(op)
    }

    pub fn node_index<T>(node: dag::Node<'_, T>) -> u32 {
        node.index()
    }

    pub fn push_placeholder(arena: &mut ExprArena, identity: u64) -> ExprId {
        arena.push_placeholder(identity)
    }
}
