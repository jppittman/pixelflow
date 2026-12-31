//! Ahead-of-time code on WebAssembly: there is none to link. A wasm binary
//! cannot carry native machine code, and its own tier is compiled when the
//! module loads, so a kernel built at build time is compiled there like any
//! other. This is the target's half of `crate::codegen::aot`: the same names, with
//! the linked tiers an empty set by construction rather than by omission.

/// Opaque handle to build-time linked native code. Empty on WebAssembly.
#[derive(Clone, Copy)]
pub struct LinkedTiers;

impl core::fmt::Debug for LinkedTiers {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("LinkedTiers(..)")
    }
}

impl LinkedTiers {
    #[doc(hidden)]
    #[must_use]
    pub const fn __empty() -> Self {
        Self
    }

    pub(crate) const fn empty() -> Self {
        Self
    }

    pub(crate) const fn as_slice(self) -> &'static [LinkedTier] {
        &[]
    }
}

/// A tier of linked code. Uninhabited here: no tier is linked into a wasm
/// binary.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LinkedTier {}

/// Convert a build-time linked tier into a [`crate::codegen::linker::NativeImpl`].
/// Unreachable on WebAssembly because [`LinkedTier`] is uninhabited.
pub(crate) fn linked_tier_to_native_impl(
    tier: LinkedTier,
    _extent: crate::codegen::linker::ExtentSpec,
) -> Result<crate::codegen::linker::NativeImpl, crate::codegen::linker::LinkerError> {
    match tier {}
}

/// The target's tier seam for linked code: a wasm binary links none, so the
/// native tiers' bytes are discarded here, before they reach the binary.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (avx2: $avx2:literal, avx512: $avx512:literal, neon: $neon:literal $(,)?) => {
        $crate::__private::aot::LinkedTiers::__empty()
    };
}
