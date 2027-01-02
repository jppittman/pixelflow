//! PixelFlow: kernels, lattices, and manifolds.
//!
//! All compiler internals (`ir`, `search`, `codegen`, `frontend`) are private
//! to this crate. Downstream crates compose [`Kernel`] values, compile them
//! into [`Manifold`]s, and evaluate them over [`Lattice`]s.

#![cfg_attr(
    not(feature = "pipeline"),
    allow(
        dead_code,
        unused_imports,
        reason = "compiler internals consumed by the opt-in pipeline feature and internal tests"
    )
)]

extern crate alloc;

#[cfg(test)]
mod link_fixture;

#[cfg(not(feature = "pipeline"))]
pub(crate) mod codegen;
#[cfg(feature = "pipeline")]
#[doc(hidden)]
pub mod codegen;

pub(crate) mod fastmath;

pub(crate) mod frontend;

#[cfg(not(feature = "pipeline"))]
pub(crate) mod ir;
#[cfg(feature = "pipeline")]
#[doc(hidden)]
pub mod ir;

pub mod lattice;

#[cfg(feature = "pipeline")]
#[doc(hidden)]
pub mod pipeline;

#[cfg(not(feature = "pipeline"))]
pub(crate) mod search;
#[cfg(feature = "pipeline")]
#[doc(hidden)]
pub mod search;

#[cfg(test)]
mod tests;

pub(crate) use fastmath::FastMathGuard;
pub use ir::arena::{BindingStage, UniformDecl};
pub use ir::contraction::{self, Algebra, inner_product};
pub use ir::{
    BitMatrix, Cost, Int, Kernel, Real, Refinement, ScheduleBound, ScheduleParam, ScheduleRange,
    Word,
};
pub(crate) use ir::{Monoid, Uniform};

pub use lattice::BilinearSampler;
pub use lattice::exports::*;
pub(crate) use lattice::manifold::PlaneRegion;
pub use lattice::{
    Collapse, Cpu, DiscreteManifold, Lattice, LatticeBackend, Record, RecordField,
    RecordKernel, RecordTable,
};

/// Internal plumbing for `pixelflow-compiler`, `pixelflow-svg`, `pixelflow-graphics`, and `pfc`.
/// Not part of the public API.
#[doc(hidden)]
pub mod __private {
    pub use crate::__static_tiers as static_tiers;
    pub use crate::codegen::__private_emit as emit;
    pub use crate::codegen::aot;
    pub use crate::ir::kernel::ScalarSource;
    pub use crate::codegen::linker;
    pub use crate::codegen::linker::StaticUnitDesc;
    pub use crate::lattice::manifold::producer_shapes;
    pub use crate::lattice::materialize::producer;
    pub mod frontend {
        pub use crate::frontend::{
            CompiledEntry, CompiledModule, EntryOutput, UniformKind, compile_pf_source,
            expand_kernel, expand_kernel_raw, macro_tier,
        };
    }
    pub mod ir {
        pub use crate::ir::{
            Bound, ExprArena, ExprId, Fold, Kernel, bounds, Lit, Monoid, OpKind, arena, fold,
            library, requirement, variance,
        };
    }
}

/// Define a host author for linked kernel definitions. The destination is
/// supplied by the consuming crate through `platform_kernel!`.
#[macro_export]
macro_rules! kernel_author {
    ($name:ident, $grid:expr => $kernel:expr) => {
        #[proc_macro]
        pub fn $name(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
            $crate::__private::aot::with_linker!(input, |platform, args| {
                assert!(args.is_empty(), "unexpected kernel arguments");
                ($grid).on(platform).compile(&$kernel)
                    .unwrap_or_else(|e| panic!("compiling {}: {e}", stringify!($name)))
                    .static_kernel()
                    .into()
            })
        }
    };
    ($name:ident, |$lattice:ident| $body:block) => {
        #[proc_macro]
        pub fn $name(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
            $crate::__private::aot::with_linker!(input, |platform, args| {
                assert!(args.is_empty(), "unexpected kernel arguments");
                let $lattice = |grid: $crate::Lattice| grid.on(platform);
                let fields = $body;
                $crate::__private::aot::Artifact::static_units(&fields).into()
            })
        }
    };
}

/// Process-wide compiler activity. Compare snapshots around a linked draw
/// to detect even cache hits that would hide a request for compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompilerActivity {
    pub saturation_hits: u64,
    pub saturation_misses: u64,
    pub jit_hits: u64,
    pub jit_misses: u64,
    pub emissions: usize,
}

impl CompilerActivity {
    #[must_use]
    pub fn snapshot() -> Self {
        let saturation = search::runtime::saturation_cache_stats();
        let jit = codegen::jit_cache::stats();
        Self {
            saturation_hits: saturation.hits,
            saturation_misses: saturation.misses as u64,
            jit_hits: jit.hits,
            jit_misses: jit.misses as u64,
            emissions: codegen::emit::emission_count(),
        }
    }
}
