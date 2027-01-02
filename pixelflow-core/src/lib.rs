//! # PixelFlow Core: kernels, lattices, and the one verb between them
//!
//! Three objects and one verb, and nothing else is an evaluation API:
//!
//! ```text
//! Kernel ──Manifold::compile(extent)──▶ Manifold
//!        ──Lattice::collapse──▶ DiscreteManifold
//! ```
//!
//! - A **[`Kernel`]** is the description: an arena with a root, built with the
//!   language's vocabulary — `Kernel::x()`, arithmetic, `.at`, `.select`,
//!   `.sqrt`, `over`, `dx`/`dy` — or by the `kernel!` macro, which is the same
//!   value with closure syntax. It carries no code and no shape.
//! - A **[`Manifold`]** is a kernel *compiled at a lattice's shape*: the thing
//!   that can be sampled over a domain, specialized on the extents it was
//!   compiled for, held behind the global compile cache. It has no `eval` and
//!   is not batch-shaped.
//! - A **[`Lattice`]** is the domain: an extent, and nothing else. The shape
//!   is data, not a type — a frame and an index range are one `Lattice` with
//!   different extents. A coordinate frame is never part of it; where one is
//!   needed it is a contramap on the kernel instead.
//! - **[`Lattice::collapse`]** is the verb: tabulate a bound manifold over a
//!   lattice into a [`DiscreteManifold`], the buffer that *is* a manifold by
//!   the representable-functor law `index(collapse(f)) = f`.
//!   [`Lattice::bake`] is that line for a kernel that reads no memory.
//!
//! The loop nest, the invariant hoisting, the pack and the register
//! allocation all live *inside* the emitted code, so a collapse is one call
//! per plane rather than one call per row or per SIMD batch. There is no
//! per-batch entry, and there is no interpreter: a kernel becomes numbers by
//! being compiled at a shape and collapsed, or not at all.
//!
//! ## What is not here
//!
//! **No colour.** This crate knows fields, lattices and integer/bit ops — not
//! RGBA, byte lanes or pixel formats. A colour output is four channel kernels
//! in `[0, 1]` packed by integer IR ops that `pixelflow-graphics` composes.
//!
//! **No SIMD at all.** This crate holds no vector type and no width: the
//! batch a collapse executes by is the JIT's, decided at startup by the CPU
//! (`pixelflow::codegen::isa`), and a buffer here is `f32`s at a pitch.
//! Nothing public names a lane or a vector, and nothing private does either.
//!
//! **No expression templates.** Manifolds were once zero-sized types that
//! monomorphized into a fused kernel and evaluated one SIMD batch at a time.
//! That tier is gone (docs/archive/plans/2026-09-06-kernel-with-a-lattice.md): the
//! compiler already beat it, and the per-batch call boundary was most of why.
//!
//! ## Key modules
//!
//! - **[`lattice`]** — the lattice, the compiled manifold, the collapsed
//!   buffer, and the cell grid the terminal renders through
//!
//! ## Execution notes
//!
//! - **Targets**: the JIT supports x86-64, aarch64 and WASI SIMD128.
//!   Metal is optional on macOS.
//! - **Zero per-frame allocation**: a bound manifold binds buffers by
//!   identity and a band collapse allocates nothing.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

extern crate alloc;

// Tests use std (println, env, fs) for harnesses; shipped code stays no_std.
#[cfg(test)]
extern crate std;

// ============================================================================
// Modules
// ============================================================================

#[cfg(test)]
mod composition;
pub mod harmonics;
pub mod quadrature;

// ============================================================================
// Re-exports (The "Prelude")
// ============================================================================

pub use pixelflow::contraction::{self, Algebra, inner_product};
pub use pixelflow::lattice;
pub use pixelflow::{
    BindingStage, BitMatrix, Cost, Int, Kernel, Real, Refinement, ScheduleBound, ScheduleParam,
    ScheduleRange, Word,
};

// Lattice types: the compiled object, what binding it produces, the domain,
// and the buffer a collapse fills.
pub use pixelflow::BilinearSampler;
pub use pixelflow::lattice::exports::*;
pub use pixelflow::{
    Collapse, Cpu, DiscreteManifold, Lattice, LatticeBackend, LatticeKernel, Record, RecordField,
    RecordKernel, RecordTable,
};

// Macro plumbing, serde-`__private`-style: a `kernel!` expansion runs in the
// *consumer's* crate, whose extern prelude is only guaranteed to contain the
// documented two-crate surface (pixelflow-core + pixelflow-compiler).
// Generated code therefore reaches pixelflow-ir through this module — a bare
// `::pixelflow_ir` path would fail to resolve for any consumer that does not
// also declare that crate as a direct dependency. Nothing reaches
// pixelflow-codegen: an expansion builds an arena, and only a compile at a
// lattice's shape emits code.
//
// This does NOT relax the "pixelflow-core shouldn't re-export the IR" ruling:
// that ruling is about the public API surface, and this module exists solely
// so macro expansions resolve from the two-crate dependency surface. It is
// not public API — do not use it directly.
#[doc(hidden)]
pub mod __macro {
    pub mod ir {
        pub use pixelflow::__private::ir::{Bound, Fold, Lit, Monoid, OpKind};
        pub mod arena {
            pub use pixelflow::__private::ir::arena::{
                Admits, Axis, BindingStage, ExprArena, FoldTerms, Parameter, UniformDecl,
                UniformIdentity,
            };
        }
        pub mod fold {
            pub use pixelflow::__private::ir::fold::FoldHeader;
        }
        pub mod library {
            pub use pixelflow::__private::ir::library::{clamp, derivative, fract, hypot};
        }
        pub mod requirement {
            pub use pixelflow::__private::ir::requirement::{Interval, Precision};
        }
    }

    /// The `f32` an argument holds, whichever type of number it is.
    #[inline]
    pub fn number(value: impl Into<f32>) -> f32 {
        value.into()
    }
}
