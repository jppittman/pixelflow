//! Expression graphs to machine code.
//!
//! Everything here is downstream of the language: `pixelflow-ir` defines what
//! an expression *is*, `pixelflow-search` decides what it *should be*, and this
//! crate turns the result into instructions.
//!
//! That ordering is the point. The compile entries share the
//! optimizer, so there is no way to ask for a compiled kernel and
//! accidentally get an unoptimized one.
//!
//! This is also where every OS dependency lives. Executable memory needs
//! `mmap`/`mprotect`; the language does not link `libc`.

extern crate alloc;

use pixelflow_search::contraction::rows::LatencyModel;

// Build-time emission for every tier needs the native emitters.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod aot;
#[cfg(target_arch = "wasm32")]
#[path = "web/aot.rs"]
pub mod aot;
mod backend;
mod error;
// Select native host services separately from the portable browser compiler.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod emit;
#[cfg(target_arch = "wasm32")]
#[path = "web/executable.rs"]
pub mod emit;
mod guards;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod isa;
pub mod jit_cache;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::Target;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::jit_vector_bytes;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::platform_cost_model;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::platform_cost_vector;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::platform_search_model;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use pipeline::legalize;
#[cfg(target_arch = "wasm32")]
pub use web::cost_model as platform_cost_model;
#[cfg(target_arch = "wasm32")]
pub use web::cost_vector as platform_cost_vector;
#[cfg(target_arch = "wasm32")]
pub use web::search_model as platform_search_model;
#[cfg(target_arch = "wasm32")]
pub use web::simd_bytes as jit_vector_bytes;

/// Lazily resolved cost model for the active compilation platform.
pub static PLATFORM_COST_MODEL: std::sync::LazyLock<&'static pixelflow_search::egraph::CostModel> =
    std::sync::LazyLock::new(platform_cost_model);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
mod metal_cost;
// AArch64 has a single emission tier, NEON.
#[cfg(target_arch = "aarch64")]
mod neon_rows;
#[cfg(target_arch = "aarch64")]
const ROW_MODEL: Option<&LatencyModel> = Some(&neon_rows::MODEL);
#[cfg(not(target_arch = "aarch64"))]
const ROW_MODEL: Option<&LatencyModel> = None;

pub mod packed;
mod pass;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pipeline;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod prices;
mod program;
mod schedule;
mod selection;
mod shader;
#[cfg(target_arch = "wasm32")]
pub mod webgpu;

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
#[cfg(any(test, target_arch = "wasm32"))]
mod wgsl_compute;
pub use error::CompileError;
pub use pixelflow_ir::key::fnv1a64;

#[cfg(test)]
mod allocation_tests;
#[cfg(test)]
mod guard_tests;
