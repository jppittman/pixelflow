//! Ahead-of-time kernels: a closed [`Kernel`]'s compile, done at build time
//! for every tier, linked into the binary, and made the compile of that
//! kernel again in the process that runs it.
//!
//! **What linked code means.** Nothing new. [`compile`] runs the JIT's own
//! pipeline (`pipeline::rows_machine`) with the tier named rather
//! than detected, so on the tier [`crate::isa::detect`] chooses the bytes are
//! the JIT's row entry for the same kernel and shape, byte for byte. [`link`]
//! puts them in the compile cache under that kernel's key. The bytes are the
//! kernel's compile, and the kernel is still the only thing anyone reads:
//! its tables and uniforms are bound by the `Manifold` that runs the code,
//! exactly as for code emitted in-process. There is no second way to run a
//! kernel, and nothing reads the bytes but the CPU.
//!
//! **Why every tier.** The tier is decided at startup by CPUID
//! (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md), so build time
//! cannot choose one. It emits all of them, and the target's seam
//! (`__static_tiers!`) links the ones its architecture can run.

use std::fmt;

use pixelflow_ir::{Kernel, LatticeShape};

use crate::error::CompileError;
use crate::isa::Isa;

/// A tier of linked code: which tier, and its bytes in the binary's text.
/// What `__static_tiers!` yields for each tier the target links.
pub type LinkedTier = (Isa, crate::emit::StaticKernel);

/// A kernel's row entry at one shape, compiled at build time for every tier.
#[derive(Debug)]
pub struct Artifact {
    /// The lattice extent the code's loops run over, `[x, y]`.
    pub extent: [u32; 2],
    /// The compile cache's key for this kernel and shape
    /// ([`key_digest`](crate::jit_cache::key_digest)): what [`link`] checks.
    pub digest: u64,
    /// One `KernelFn` per tier, as position-independent bytes that must be
    /// placed on a 4 KiB boundary.
    pub tiers: Vec<(Isa, Vec<u8>)>,
}

/// Why a kernel has no ahead-of-time form.
#[derive(Debug)]
pub struct AotError {
    /// The tier whose pipeline refused it.
    pub isa: Isa,
    /// What it reported.
    pub error: CompileError,
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "compiling for {} failed: {:?}",
            self.isa.name(),
            self.error
        )
    }
}

impl std::error::Error for AotError {}

/// Compile `kernel`'s row entry at `extent` for every tier.
///
/// The code reads what any compile of `kernel` reads — its tables and
/// uniforms, bound by the `Manifold` that runs it — so nothing but the code
/// and the key it belongs to leaves the build.
///
/// # Errors
///
/// Whatever a tier's pipeline refuses.
///
/// # Panics
///
/// On a zero extent, which has no sample to compute.
pub fn compile(kernel: &Kernel, extent: [u32; 2]) -> Result<Artifact, AotError> {
    let shape = LatticeShape::new(extent);
    let plan = crate::jit_cache::plan(kernel, shape);
    let mut search = pixelflow_search::runtime::RowSearch::new(kernel.term(), shape);
    let tiers = Isa::ALL
        .into_iter()
        .map(|isa| {
            let (machine, tables) =
                crate::pipeline::rows_machine(isa, &mut search, &plan.buffers, &plan.uniforms)
                    .map_err(|error| AotError { isa, error })?;
            assert_eq!(
                tables,
                plan.buffers.len(),
                "the row entry reads the tables its link declares"
            );
            Ok((isa, machine.code))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Artifact {
        extent,
        digest: crate::jit_cache::key_digest(kernel, shape),
        tiers,
    })
}

/// **Make build-time code the compile of `kernel` at `shape`.**
///
/// `tiers` is that compile's row entry, emitted by [`compile`] for every tier
/// and linked into the binary's text; `digest` is the
/// [`key_digest`](crate::jit_cache::key_digest) the build computed for it.
/// From here on, every request the compile cache answers for `kernel` at
/// `shape` — a `Manifold`, a plane cache's producer, a rasterizer's band —
/// gets the linked code for the tier [`crate::isa::detect`] chose, instead of
/// an emission. That is the whole mechanism: linked bytes are a compiled
/// kernel, reached the one way any compiled kernel is reached.
///
/// Code the cache already emitted for this key is left in place: by the law
/// above the two are the same bytes.
///
/// # Panics
///
/// When `digest` is not this kernel's at this shape — the code was compiled
/// for a different kernel, so linking it would run the wrong program — and
/// when the binary carries no code for the running tier.
pub fn link(kernel: &Kernel, shape: LatticeShape, digest: u64, tiers: &'static [LinkedTier]) {
    let isa = crate::isa::detect();
    let code = tiers
        .iter()
        .find_map(|&(tier, code)| (tier == isa).then_some(code))
        .unwrap_or_else(|| {
            panic!(
                "aot::link: the binary links no code for `{}`, the tier this process runs",
                isa.name()
            )
        });
    crate::jit_cache::linked::install(kernel, shape, digest, |tables| code.compiled(tables));
}
