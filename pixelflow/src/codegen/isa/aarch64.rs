//! The aarch64 probe. Advanced SIMD (NEON) is part of the base architecture
//! every 64-bit Arm implementation ships, so there is nothing to ask the CPU
//! and one tier to run: `emit/aarch64.rs` uses no feature beyond it.

use super::Isa;

/// The widest tier this host can execute: NEON, always.
pub(super) fn widest() -> Result<Isa, &'static str> {
    Ok(Isa::Neon)
}

/// An AArch64 optional feature by name, probed safely via OS/runtime
/// feature detection (sysctl on macOS, HWCAP/getauxval on Linux).
macro_rules! arm_feature {
    ($name:tt) => {
        $crate::codegen::isa::Cpuid {
            name: $name,
            present: || std::arch::is_aarch64_feature_detected!($name),
        }
    };
}
pub(super) use arm_feature;

/// An x86-64 feature by name, which no aarch64 host has.
macro_rules! x86_feature {
    ($name:tt) => {
        $crate::codegen::isa::Cpuid {
            name: $name,
            present: || false,
        }
    };
}
pub(super) use x86_feature;

/// The tiers an aarch64 binary links: NEON, its only one. The x86-64 tiers'
/// bytes are dropped here, at the seam, and never reach the binary.
///
/// Not public API: the expansion of an ahead-of-time kernel (`crate::codegen::aot`)
/// calls this with every tier's code, and the target keeps what it can run.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (avx2: $avx2:literal, avx512: $avx512:literal, neon: $neon:literal, wasm: $wasm:literal, metal: $metal:expr, wgsl: $wgsl:expr, open: $open:expr $(,)?) => {
        $crate::__private::aot::LinkedTiers::__from_raw(
            &[(
                $crate::__private::linker::IsaTag::Neon,
                $crate::__static_text!($neon),
            )],
            $metal,
            $open,
        )
    };
}
