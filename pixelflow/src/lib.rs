//! PixelFlow: kernels, lattices, and manifolds.
//!
//! All compiler internals (`ir`, `search`, `codegen`, `frontend`) are private
//! to this crate. Downstream crates compose [`Kernel`] values, compile them
//! into [`Manifold`]s, and evaluate them over [`Lattice`]s.

#![expect(
    dead_code,
    unused_imports,
    reason = "unreached internals, listed in docs/results/2027-01-01-pipeline-visibility-audit.md"
)]

extern crate alloc;

pub(crate) mod codegen;

pub(crate) mod fastmath;

pub(crate) mod frontend;

pub(crate) mod ir;

pub mod lattice;

#[cfg(feature = "pipeline")]
pub(crate) mod pipeline;

pub(crate) mod search;

#[cfg(test)]
mod samples;
#[cfg(test)]
mod tests;

pub(crate) use fastmath::FastMathGuard;
pub use ir::arena::{BindingStage, UniformDecl};
pub use ir::contraction::{self, Algebra, inner_product};
pub use ir::{
    BitMatrix, Bits, Cost, Int, Kernel, Monoid, ScheduleBound, ScheduleParam, ScheduleRange,
    Uniform,
};

pub use lattice::BilinearSampler;
pub use lattice::exports::*;
pub(crate) use lattice::manifold::PlaneRegion;
pub use lattice::{
    Collapse, Cpu, DiscreteManifold, Lattice, LatticeBackend, LatticeKernel, Record, RecordField,
    RecordKernel, RecordTable,
};

/// Internal plumbing for `pixelflow-compiler`, `pixelflow-svg`, `pixelflow-graphics`, `pfc`
/// and the `pipeline` binary.
/// Not part of the public API.
#[doc(hidden)]
pub mod __private {
    pub use crate::codegen::__private_emit as emit;
    pub use crate::codegen::aot;
    pub use crate::codegen::linker;
    pub use crate::lattice::manifold::producer_shapes;
    pub use crate::lattice::materialize::producer;
    #[cfg(feature = "profiling")]
    pub use crate::pipeline::alloc_probe::CountingAlloc;
    #[cfg(feature = "pipeline")]
    pub use crate::pipeline::tools::run as run_pipeline_tool;
    pub mod frontend {
        pub use crate::frontend::{
            CompiledEntry, CompiledModule, EntryOutput, UniformKind, compile_pf_source,
            expand_kernel, expand_kernel_raw, macro_tier,
        };
    }
    pub mod ir {
        pub use crate::ir::{
            Bound, ExprArena, ExprId, Fold, Kernel, LatticeShape, Lit, Monoid, OpKind, arena, fold,
            library, requirement, variance,
        };
    }
}
