//! The aarch64 probe. Advanced SIMD (NEON) is part of the base architecture
//! every 64-bit Arm implementation ships, so there is nothing to ask the CPU
//! and one tier to run: `emit/aarch64.rs` uses no extension beyond it.

use super::Target;

/// Every target this host can execute: NEON, always.
pub(super) fn runnable() -> Result<Vec<Target>, &'static str> {
    Ok(vec![Target::Neon])
}

/// The tiers an aarch64 binary links: NEON, its only one. The x86-64 tiers'
/// bytes are dropped here, at the seam, and never reach the binary.
///
/// Not public API: the expansion of an ahead-of-time kernel (`crate::aot`)
/// calls this with every tier's code, and the target keeps what it can run.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (avx2: $avx2:literal, avx512: $avx512:literal, neon: $neon:literal $(,)?) => {
        &[($crate::isa::Isa::Neon, $crate::__static_text!($neon))]
    };
}
