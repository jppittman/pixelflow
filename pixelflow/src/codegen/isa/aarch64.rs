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

/// Pass the consuming crate's destination to the host kernel author.
#[cfg(feature = "metal")]
#[macro_export]
macro_rules! platform_kernel {
    ($($author:ident)::+ $(, $input:tt)*) => {
        $($author)::+!(aarch64_metal $($input)*)
    };
}

#[cfg(not(feature = "metal"))]
#[macro_export]
macro_rules! platform_kernel {
    ($($author:ident)::+ $(, $input:tt)*) => {
        $($author)::+!(aarch64 $($input)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (@device) => { None };
    (@device $device:expr) => { $device };
    (neon: $neon:literal, $(device: $device:expr,)? open: $open:expr $(,)?) => {
        $crate::__private::aot::LinkedTiers::__from_raw(
            &[(
                $crate::__private::linker::IsaTag::Neon,
                $crate::__static_text!($neon),
            )],
            $crate::__static_tiers!(@device $($device)?),
            $open,
        )
    };
}
