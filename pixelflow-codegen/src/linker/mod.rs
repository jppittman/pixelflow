//! PixelFlow Linker & `v1alpha1` KernelRef ABI.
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
//!   `v1alpha1` manifests into [`LinkRegistry`] and `jit_cache::linked`.

pub mod dynamic_link;
#[cfg(unix)]
pub mod loader;
pub mod object;
pub mod static_link;
pub mod v1alpha1;
pub mod wire;

pub use dynamic_link::{
    DynamicLinker, LinkRegistry, LinkedUnit, LoadedExport, validate_external_desc,
};
#[cfg(unix)]
pub use loader::compiled_kernel_from_impl;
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
    DependencySummary, DomainSort, ExportBinding, ExtentSpec, ExternalKernelDesc,
    FLAG_HAS_COST_MATRIX, FLAG_HAS_IR_BODY, FieldSort, ImplTarget, IsaTag, KERNEL_CODE_ALIGN,
    KernelFn, KernelSignature, LinkerError, MANIFEST_SYMBOL, NativeImpl, PARAM_SLOT_DROPPED,
    ParamBinding, PortableKey, RangeSort, UniformSchema, UniformSort, WireErrorKind,
    param_bindings_for_kernel,
};
pub use wire::{WireIr, decode_bytes, decode_term, encode_term, encode_term_with_ref_key};
