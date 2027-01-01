//! PixelFlow Linker & `v1alpha5` KernelRef ABI.
//!
//! See `pixelflow-codegen/src/linker/intent.md` and
//! `docs/compiler/2026-12-26-kernel-ref-abi.md`.
//!
//! - [`v1alpha1`]: pre-release versioned KernelRef ABI, `KernelFn`, `Contract`,
//!   `NativeImpl`, `PortableKey`, and `#[repr(C)]` host discovery descriptors.
//! - [`wire`]: Static-Link canonical wire IR encoder and validated decoder.
//! - [`static_link`]: [`StaticLinker`] trait, [`StaticArtifact`], and
//!   [`InliningLinker`].
//! - [`dynamic_link`]: [`DynamicLinker`] trait, [`LinkedUnit`],
//!   [`LinkRegistry`], and [`validate_external_desc`].
//! - [`object`]: cross-platform ELF64 / Mach-O64 `.o` emission, `.pixelflow`
//!   metadata codec, and shared-object linking helper.
//! - [`loader`]: POSIX `dlopen`/`dlsym` (`RTLD_NODELETE`) loader registering
//!   `v1alpha5` manifests into [`LinkRegistry`].

mod definitions;
pub(crate) use definitions::Resolver;
#[cfg(test)]
pub(crate) use definitions::tests::{held, nested};
pub mod dynamic_link;
pub(crate) mod factored;
#[cfg(unix)]
pub mod loader;
pub mod object;
pub mod static_link;
pub mod v1alpha1;
pub mod wire;

pub use dynamic_link::{
    CompiledSlot, DynamicLinker, LinkRegistry, LinkedUnit, LoadedExport, StaticUnitDesc,
    validate_external_desc,
};
#[cfg(unix)]
pub use loader::load_shared_object;
#[cfg(unix)]
pub use loader::register_manifest;
pub use object::{
    ObjectArch, ObjectCodeEntry, ObjectFormat, ObjectTarget, ObjectUnit, UnitMetadata,
    decode_metadata, emit_object, encode_metadata, encode_metadata_with_version,
    link_shared_object, write_object,
};
pub use static_link::{InliningLinker, StaticArtifact, StaticLinkScope, StaticLinker};
pub use v1alpha1::{
    ABI_MAGIC, ABI_VERSION, ABI_VERSION_TAG, AbiKind, AbiStage, AbiVersion, AlgebraicAssumptions,
    BufferSchema, CEntryPoint, CManifest, CParamDesc, Contract, CostMatrix, CostMatrixEntry,
    CutOpCount, DependencySummary, DomainSort, ExportBinding, ExtentSpec, ExternalKernelDesc,
    FLAG_HAS_COST_MATRIX, FLAG_HAS_FACTORIZATION, FLAG_HAS_IR_BODY, FactorCut, Factorization,
    FieldSort, ImplTarget, IsaTag, KERNEL_CODE_ALIGN, KernelFn, KernelSignature, LinkerError,
    MANIFEST_SYMBOL, NativeImpl, PARAM_SLOT_DROPPED, ParamBinding, PortableKey, RangeSort,
    UniformSchema, UniformSort, WireErrorKind, param_bindings_for_kernel,
};
pub use wire::{
    WireIr, decode_bytes, decode_term, encode_term, encode_term_with_ref_key, read_bound_term,
    write_bound_term,
};

/// Wrap a process-lifetime resident [`NativeImpl`] (such as one loaded via
/// [`load_shared_object`]) as a zero-copy `CompiledKernel`
/// (`Pages::Linked`), validating alignment, code length, and host ISA.
///
/// # Safety
///
/// `native.entry` must point to at least `native.code_len` bytes of valid
/// executable machine code for `native.isa`, remaining mapped for the
/// lifetime of the process.
///
/// # Errors
///
/// Returns [`LinkerError::InvalidNativeImpl`] if `native` fails validation or
/// cannot execute on the running host.
pub unsafe fn compiled_kernel_from_impl(
    native: NativeImpl,
    tables: usize,
) -> Result<crate::codegen::emit::CompiledKernel, LinkerError> {
    // SAFETY: caller upholds process-lifetime native code invariant.
    unsafe { crate::codegen::host_policy::compiled_kernel_from_impl(native, tables) }
}

/// Validate and register build-time linked [`StaticUnitDesc`] units directly
/// into the process-global [`LinkRegistry`].
///
/// Portable across native CPU and WebAssembly targets: on `wasm32`, `tiers` is
/// empty ([`crate::codegen::aot::LinkedTier`] is uninhabited), so only the decoded
/// [`Contract`] and optional IR body are registered.
///
/// # Safety
///
/// Same preconditions as [`LinkRegistry::register_static_units`].
///
/// # Errors
///
/// Propagates all validation and collision errors from
/// [`LinkRegistry::register_static_units`].
pub unsafe fn register_static_units(
    units: &[StaticUnitDesc],
) -> Result<alloc::vec::Vec<LinkedUnit>, LinkerError> {
    // SAFETY: caller upholds `register_static_units` invariants.
    unsafe { LinkRegistry::global().register_static_units(units) }
}

mod bundle;
pub use bundle::{EncodedBundle, decode_kernel_bundle, encode_kernel_bundle};
