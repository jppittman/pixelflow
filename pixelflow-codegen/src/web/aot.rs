//! Ahead-of-time code on WebAssembly: there is none to link. A wasm binary
//! cannot carry native machine code, and its own tier is compiled when the
//! module loads, so a kernel built at build time is compiled there like any
//! other. This is the target's half of `crate::aot`: the same names, with
//! the linked tiers an empty set by construction rather than by omission.

use pixelflow_ir::{Kernel, LatticeShape};

/// A tier of linked code. Uninhabited here: no tier is linked into a wasm
/// binary, so a `&[LinkedTier]` is always empty.
#[derive(Clone, Copy, Debug)]
pub enum LinkedTier {}

/// Make build-time code the compile of `kernel` at `shape`: here, nothing to
/// make, since `tiers` is necessarily empty and the kernel is compiled at
/// load like any other.
pub fn link(_kernel: &Kernel, _shape: LatticeShape, _digest: u64, tiers: &'static [LinkedTier]) {
    if let Some(&tier) = tiers.first() {
        match tier {}
    }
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
