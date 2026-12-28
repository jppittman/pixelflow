//! Ahead-of-time code on WebAssembly: there is none to link. A wasm binary
//! cannot carry native machine code, and its own tier is compiled when the
//! module loads, so a kernel built at build time is compiled there like any
//! other. This is the target's half of `crate::aot`: the same names, with
//! the linked tiers an empty set by construction rather than by omission.

/// A tier of linked code. Uninhabited here: no tier is linked into a wasm
/// binary, so a `&[LinkedTier]` is always empty.
#[derive(Clone, Copy, Debug)]
pub enum LinkedTier {}

/// Convert a build-time linked tier into a [`crate::linker::NativeImpl`].
/// Unreachable on WebAssembly because [`LinkedTier`] is uninhabited.
pub(crate) fn linked_tier_to_native_impl(
    tier: LinkedTier,
    _extent: crate::linker::ExtentSpec,
) -> Result<crate::linker::NativeImpl, crate::linker::LinkerError> {
    match tier {}
}

/// The target's tier seam for linked code: a wasm binary links none, so the
/// native tiers' bytes are discarded here, before they reach the binary.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (avx2: $avx2:literal, avx512: $avx512:literal, neon: $neon:literal $(,)?) => {
        &[]
    };
}
