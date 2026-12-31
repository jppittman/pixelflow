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
//! Direct machine emission is internal. External arena clients compile a lattice.
//!
//! ```compile_fail
//! use crate::codegen::emit::{compile, compile_term, compile_term_with_schedule};
//! ```
//!
//! This is also where every OS dependency lives. Executable memory needs
//! `mmap`/`mprotect`; the language does not link `libc`.

use crate::search::contraction::rows::LatencyModel;

// Build-time emission for every tier needs the native emitters.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod aot;
#[cfg(target_arch = "wasm32")]
#[path = "web/aot.rs"]
pub mod aot;
mod backend;
#[cfg(feature = "dag-policy")]
pub mod dag_attention;
#[cfg(feature = "dag-policy")]
pub mod dag_query;

/// Optional policy for the authored CPU scene. Read once per process and
/// project once per root, before placement. Never reload at frame binding.
///
/// # Panics
/// An explicitly requested, unavailable or incompatible model is an error.
#[must_use]
pub fn configured_frame_model(
    field: crate::ir::Term<'_>,
) -> Option<crate::search::egraph::decision::SearchModel> {
    #[cfg(feature = "dag-policy")]
    {
        enum Installed {
            Global(dag_attention::Policy),
            Local(Box<crate::search::egraph::decision::SearchModel>),
        }
        static POLICY: std::sync::LazyLock<Option<Installed>> = std::sync::LazyLock::new(|| {
            std::env::var_os("PF_FRAME_POLICY").map(|path| {
                let raw = std::fs::read(path).expect("read frame policy");
                let value: serde_json::Value =
                    serde_json::from_slice(&raw).expect("frame checkpoint");
                if value.get("local_revision").is_some() {
                    let local: dag_attention::local::Local =
                        serde_json::from_slice(&raw).expect("local checkpoint");
                    return Installed::Local(Box::new(local.model()));
                }
                let head: dag_attention::Policy =
                    serde_json::from_slice(&raw).expect("global checkpoint");
                head.validate();
                assert!(
                    head.fixed_caps,
                    "PF_FRAME_POLICY must preserve search limits"
                );
                Installed::Global(head)
            })
        });
        POLICY.as_ref().map(|head| match head {
            Installed::Global(head) => head.frame_model(field),
            Installed::Local(model) => model.as_ref().clone(),
        })
    }
    #[cfg(not(feature = "dag-policy"))]
    {
        let _ = field;
        assert!(
            std::env::var_os("PF_FRAME_POLICY").is_none(),
            "PF_FRAME_POLICY requires pixelflow-codegen/dag-policy"
        );
        None
    }
}
mod error;
// Select native host services separately from the portable browser compiler.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod emit;
#[cfg(target_arch = "wasm32")]
#[path = "web/executable.rs"]
pub mod emit;
mod guards;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod isa;
pub mod jit_cache;
pub mod linker;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::platform_cost_model;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use isa::platform_cost_vector;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod host_policy {
    pub(crate) use super::isa::named_rows::checkpoint;
    pub use super::isa::{platform_frame_model, platform_search_model};
    pub(crate) use super::pipeline::compile;

    // Native build hosts cross-compile portable Wasm SIMD128 artifacts rather
    // than probing a browser engine for Relaxed SIMD.
    pub(crate) const fn wasm_relaxed_simd_flag() -> u32 {
        0
    }

    /// Whether any entry in `impls` can execute on the running host CPU.
    pub(crate) fn has_runnable_impl(impls: &[super::linker::NativeImpl]) -> bool {
        use super::linker::IsaTag;
        let host = IsaTag::from(super::isa::target().isa());
        impls
            .iter()
            .any(|n| n.isa == host || matches!((host, n.isa), (IsaTag::Avx512, IsaTag::Avx2)))
    }

    /// Select runnable `Collapse` entrypoints for the running host CPU (exact
    /// matches first, falling back to narrower runnable tiers such as AVX2 on
    /// AVX-512).
    pub(crate) fn host_collapse_impls(
        impls: &[super::linker::NativeImpl],
    ) -> alloc::vec::Vec<super::linker::NativeImpl> {
        use super::linker::{AbiKind, IsaTag};
        let host = IsaTag::from(super::isa::target().isa());
        let exact: alloc::vec::Vec<_> = impls
            .iter()
            .copied()
            .filter(|n| n.abi == AbiKind::Collapse && n.isa == host)
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        impls
            .iter()
            .copied()
            .filter(|n| {
                n.abi == AbiKind::Collapse
                    && matches!((host, n.isa), (IsaTag::Avx512, IsaTag::Avx2))
            })
            .collect()
    }

    /// Select the best runnable `Collapse` entrypoint for the running host CPU.
    pub(crate) fn select_host_collapse(
        impls: &[super::linker::NativeImpl],
    ) -> Option<super::linker::NativeImpl> {
        host_collapse_impls(impls).into_iter().next()
    }

    pub(crate) fn platform_lanes() -> core::num::NonZeroU32 {
        super::emit::lanes(super::isa::target().isa())
    }

    /// Host native object container target (format + architecture).
    pub(crate) const fn host_object_target() -> Option<super::linker::ObjectTarget> {
        Some(super::linker::ObjectTarget {
            format: super::HOST_OBJECT_FORMAT,
            arch: super::HOST_OBJECT_ARCH,
        })
    }

    /// Resolve a call protocol for `impls` on the running host ISA.
    pub(crate) fn call_protocol(
        impls: &[super::linker::NativeImpl],
    ) -> Option<crate::search::runtime::tiles::invocation::Protocol> {
        use super::linker::{AbiKind, IsaTag};
        let host_isa = IsaTag::from(super::isa::target().isa());
        // Prefer an internal BatchCall realization on the host ISA when present;
        // otherwise fall back to a host-ISA Collapse realization.
        if impls
            .iter()
            .any(|i| i.isa == host_isa && i.abi == AbiKind::BatchCall)
        {
            return Some(super::isa::call_protocol(host_isa, AbiKind::BatchCall));
        }
        if impls
            .iter()
            .any(|i| i.isa == host_isa && i.abi == AbiKind::Collapse)
        {
            return Some(super::isa::call_protocol(host_isa, AbiKind::Collapse));
        }
        None
    }

    /// Wrap a validated process-lifetime native realization as a zero-copy
    /// [`super::emit::CompiledKernel`] (`Pages::Linked`), checking that the
    /// host CPU can execute `native.isa`.
    ///
    /// # Safety
    ///
    /// `native.entry` must point to at least `native.code_len` bytes of valid
    /// executable machine code for `native.isa`, remaining mapped for the
    /// process lifetime.
    pub(crate) unsafe fn compiled_kernel_from_impl(
        native: super::linker::NativeImpl,
        tables: usize,
    ) -> Result<super::emit::CompiledKernel, super::linker::LinkerError> {
        let validated = native.validate()?;
        let host = super::linker::IsaTag::from(super::isa::target().isa());
        let runnable = validated.isa == host
            || matches!(
                (host, validated.isa),
                (super::linker::IsaTag::Avx512, super::linker::IsaTag::Avx2)
            );
        if !runnable {
            return Err(super::linker::LinkerError::InvalidNativeImpl(
                "NativeImpl ISA is not executable on this host CPU",
            ));
        }
        let ptr = validated.entry as *const u8;
        // SAFETY: caller guarantees process-lifetime executable code at `ptr..ptr+code_len`.
        let slice: &'static [u8] = unsafe { core::slice::from_raw_parts(ptr, validated.code_len) };
        // SAFETY: `StaticKernel` requires a 4 KiB-aligned whole `KernelFn` in executable memory.
        let static_kernel = unsafe { super::emit::StaticKernel::new(slice) };
        Ok(static_kernel.compiled(tables))
    }

    /// Expand inlineable references into a scratch quote for sweep-order
    /// pricing using [`super::linker::InliningLinker`].
    pub(crate) fn inline_for_sweep_quote(
        arena: &crate::ir::ExprArena,
        root: crate::ir::ExprId,
    ) -> Option<(crate::ir::ExprArena, crate::ir::ExprId)> {
        use super::linker::{InliningLinker, StaticLinkScope, StaticLinker};
        let mut quote = arena.clone();
        InliningLinker::new()
            .link(&mut quote, root, StaticLinkScope::All)
            .ok()
            .map(|value| (quote, value))
    }
}
#[cfg(target_arch = "wasm32")]
pub use host_policy::platform_cost_model;
#[cfg(target_arch = "wasm32")]
pub use host_policy::platform_cost_vector;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use pipeline::lattice;
#[cfg(target_arch = "wasm32")]
mod host_policy {
    pub(crate) use super::emit::compile;

    /// Cost model for the probed Wasm SIMD host profile.
    #[must_use]
    pub fn platform_cost_model() -> &'static crate::search::egraph::CostModel {
        super::web::host_profile().cost_model()
    }

    /// Fixed-shape platform cost vector for the probed Wasm SIMD host profile.
    #[must_use]
    pub fn platform_cost_vector() -> &'static crate::ir::PlatformCostVector {
        super::web::host_profile().cost_vector()
    }

    /// Search model for the probed Wasm SIMD host profile.
    #[must_use]
    pub fn platform_search_model() -> &'static crate::search::egraph::decision::SearchModel {
        super::web::host_profile().search_model()
    }

    /// Frame model for the probed Wasm SIMD host profile.
    #[must_use]
    pub fn platform_frame_model() -> &'static crate::search::egraph::decision::SearchModel {
        super::web::host_profile().search_model()
    }

    pub(crate) fn wasm_relaxed_simd_flag() -> u32 {
        super::emit::supports_relaxed_simd_flag()
    }

    pub(crate) fn has_runnable_impl(_impls: &[super::linker::NativeImpl]) -> bool {
        true
    }

    pub(crate) fn host_collapse_impls(
        _impls: &[super::linker::NativeImpl],
    ) -> alloc::vec::Vec<super::linker::NativeImpl> {
        alloc::vec::Vec::new()
    }

    pub(crate) fn select_host_collapse(
        _impls: &[super::linker::NativeImpl],
    ) -> Option<super::linker::NativeImpl> {
        None
    }

    pub(crate) fn platform_lanes() -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new(super::web::wasm::LANES).expect("Wasm SIMD128 has 4 f32 lanes")
    }

    // The portable compiler has no native host object target.
    pub(crate) const fn host_object_target() -> Option<super::linker::ObjectTarget> {
        None
    }

    pub(crate) fn call_protocol(
        _impls: &[super::linker::NativeImpl],
    ) -> Option<crate::search::runtime::tiles::invocation::Protocol> {
        None
    }

    pub(crate) unsafe fn compiled_kernel_from_impl(
        _native: super::linker::NativeImpl,
        _tables: usize,
    ) -> Result<super::emit::CompiledKernel, super::linker::LinkerError> {
        Err(super::linker::LinkerError::InvalidNativeImpl(
            "native machine code cannot be linked on wasm32",
        ))
    }

    // The portable compiler has no native named-row checkpoint.
    pub(crate) fn checkpoint(_: &crate::ir::Kernel) -> Option<u64> {
        None
    }

    pub(crate) fn inline_for_sweep_quote(
        _arena: &crate::ir::ExprArena,
        _root: crate::ir::ExprId,
    ) -> Option<(crate::ir::ExprArena, crate::ir::ExprId)> {
        None
    }
}
pub use host_policy::{platform_frame_model, platform_search_model};

/// Lazily resolved cost model for the active compilation platform.
pub static PLATFORM_COST_MODEL: std::sync::LazyLock<&'static crate::search::egraph::CostModel> =
    std::sync::LazyLock::new(platform_cost_model);

/// Lazily resolved lane width for the active compilation platform.
/// Crate-private: the sole way to read the active platform's lane count inside `pixelflow-codegen`.
pub(crate) static PLATFORM_LANES: std::sync::LazyLock<core::num::NonZeroU32> =
    std::sync::LazyLock::new(host_policy::platform_lanes);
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

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_os = "macos"
))]
const HOST_OBJECT_FORMAT: linker::ObjectFormat = linker::ObjectFormat::MachO;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(target_os = "macos")
))]
const HOST_OBJECT_FORMAT: linker::ObjectFormat = linker::ObjectFormat::Elf;
#[cfg(target_arch = "aarch64")]
const HOST_OBJECT_ARCH: linker::ObjectArch = linker::ObjectArch::AArch64;
#[cfg(target_arch = "x86_64")]
const HOST_OBJECT_ARCH: linker::ObjectArch = linker::ObjectArch::X86_64;

/// Platform GPU surfaces and dynamic linker seam (selected at this seam).
pub mod gpu {
    pub use super::linker::{self, LinkerError};
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub use super::metal;
    #[cfg(target_arch = "wasm32")]
    pub use super::webgpu;
}

/// Native static-text macro plumbing (selected at this seam).
pub mod __private_emit {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub use super::emit::Page;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub use super::emit::StaticKernel;
}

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
    /// Fixed workload and randomization shared by all arms in a comparison.
    #[derive(Clone, Copy)]
    pub struct Trial<'a> {
        /// Expression compiled in each arm.
        pub kernel: &'a crate::ir::Kernel,
        /// Common output domain.
        pub shape: crate::ir::LatticeShape,
        /// Reproducible interleave order.
        pub seed: u64,
        /// Number of timed rounds.
        pub rounds: usize,
    }

    /// Timed GPU comparisons at fixed input, with the incumbent first.
    pub struct RunPair {
        /// GPU nanoseconds per output. Empty when both schedules coincide.
        pub samples: [Vec<f64>; 2],
        /// The same tile and run height on the same kernel.
        pub identical: bool,
        /// Number of unequal packed words across the full output grid.
        pub changed_outputs: usize,
    }

    /// Programs compiled from a single Metal kernel and each trial's full model.
    pub struct ScheduleBatch<const N: usize> {
        /// First identical MSL program and dispatch on this input.
        pub ids: [usize; N],
        /// GPU nanoseconds per output, empty for a cancelled comparison.
        pub samples: [Vec<f64>; N],
        /// Number of unequal packed words relative to the first program.
        pub changed: [usize; N],
    }

    #[cfg(target_os = "macos")] // cfg-encapsulation: native benchmark entry
    use crate::codegen::metal as device;

    #[cfg(not(target_os = "macos"))] // cfg-encapsulation: unsupported benchmark target
    mod device {
        use crate::ir::{Kernel, LatticeShape};
        use crate::search::egraph::decision::SearchModel;

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn compare_pixels(
            _name: &str,
            _kernel: &Kernel,
            _shape: LatticeShape,
        ) -> Result<(), Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn profile_schedules<const N: usize>(
            _trial: super::Trial<'_>,
            _models: [&SearchModel; N],
            _cancel: impl FnOnce([usize; N]) -> bool,
        ) -> Result<super::ScheduleBatch<N>, Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn profile_runs(
            _trial: super::Trial<'_>,
            _models: [&SearchModel; 2],
        ) -> Result<super::RunPair, Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }
    }

    pub use device::{compare_pixels, profile_runs, profile_schedules};
}

pub mod web;

mod wgsl;
#[cfg(any(test, target_arch = "wasm32"))]
mod wgsl_compute;
pub use crate::ir::key::fnv1a64;
pub use error::CompileError;

#[cfg(test)]
mod allocation_tests;
#[cfg(test)]
mod guard_tests;
