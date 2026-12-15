//! Expression graphs to machine code.
//!
//! Everything here is downstream of the language: `pixelflow-ir` defines what
//! an expression *is*, `pixelflow-search` decides what it *should be*, and this
//! crate turns the result into instructions.
//!
//! That ordering is the point. The compile entries in [`jit_cache`] run the
//! optimizer themselves, so there is no way to ask for a compiled kernel and
//! accidentally get an unoptimized one.
//!
//! This is also where every OS dependency lives. Executable memory needs
//! `mmap`/`mprotect`; the language does not link `libc`.

extern crate alloc;

// The whole public surface: the cached, linked compile a lattice runs
// (`jit_cache`), the emitter a measurement harness drives directly (`emit`),
// the tier this process emits for (`isa`) and the vector width it gives, why
// a compile fails, and the digest the pipeline's identities and the byte
// probes share.
pub mod emit;
pub mod isa;
// x86-64 and aarch64 are the architectures with emitters.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod jit_cache;
pub use error::CompileError;
pub use pipeline::legalize;
/// The digest the byte probes print and `pixelflow-pipeline`'s content identities are built from; the definition lives in `pixelflow-ir`.
pub use pixelflow_ir::key::fnv1a64;

/// Byte width of the vector the JIT emits for on this host: 64 (AVX-512), 32
/// (AVX2) or 16 (NEON). The register width of the backend [`isa::detect`]
/// selects, and the one width in the workspace — `pixelflow-core` asks for it
/// here rather than carrying a vector type of its own to assert against.
#[must_use]
pub fn jit_vector_bytes() -> usize {
    emit::vector_bytes(isa::detect())
}

mod error;
mod pass;
mod pipeline;
mod program;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

/// Device comparison entry point for the opt-in schedule benchmarks.
#[cfg(all(feature = "metal", feature = "schedule-experiment"))]
pub mod metal_bench {
    #[cfg(target_os = "macos")] // cfg-encapsulation: native benchmark entry
    pub use crate::metal::compare_pixels;

    /// Report missing device support when a benchmark explicitly requests Metal.
    #[cfg(not(target_os = "macos"))] // cfg-encapsulation: unsupported benchmark target
    pub fn compare_pixels(
        _name: &str,
        _kernel: &pixelflow_ir::Kernel,
        _shape: pixelflow_ir::LatticeShape,
    ) -> Result<(), Box<dyn std::error::Error>> {
        Err("the Metal schedule benchmark requires macOS".into())
    }
}
pub mod web;
mod wgsl;
