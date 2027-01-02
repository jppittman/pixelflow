//! The x86-64 probe: what each tier's encoder needs, asked of CPUID.
//!
//! Every requirement names the instructions in the emitter that need it, so
//! a new encoding in `emit/avx2.rs` or `emit/avx512.rs` that every host of the
//! tier can run has one place to declare what it needs — and `xtask
//! isa-matrix` keeps its own copy of these names honest by only running a tier
//! this probe would select. What only some hosts of a tier have is a row of
//! [`FEATURES`](super::FEATURES) instead.

use super::{Cpuid, Isa};

/// One CPUID feature by name. `is_x86_feature_detected!` takes only a
/// literal, so each feature carries its own probe.
macro_rules! x86_feature {
    ($name:tt) => {
        $crate::codegen::isa::Cpuid {
            name: $name,
            present: || std::is_x86_feature_detected!($name),
        }
    };
}
pub(super) use x86_feature;

/// An AArch64 feature by name, which no x86-64 host has.
macro_rules! arm_feature {
    ($name:tt) => {
        $crate::codegen::isa::Cpuid {
            name: $name,
            present: || false,
        }
    };
}
pub(super) use arm_feature;

/// The floor: what the AVX2 tier (`emit/avx2.rs`) executes, every feature
/// required.
///
/// - `avx2` — the 256-bit integer forms: `vpaddd`/`vpsubd`/`vpmulld`/
///   `vpminsd`/`vpmaxsd`/`vpminud ymm` (`IAdd` to `IMax`, `UMin`),
///   `vpslld`/`vpsrld`/`vpsrad ymm` (the shifts), `vpmovzxbd ymm, xmm` (the lane iota),
///   `vgatherdps ymm` (`Gather`), and `vbroadcastss ymm, xmm` from a
///   register (`Const`, `Uniform`), which is AVX2 where only the
///   memory-source form is AVX. AVX2 implies AVX, which is the rest of the
///   encoder: the `ymm` float arithmetic and `vfmadd`'s operands, `vcmpps`,
///   `vroundps`, `vinsertf128`/`vextractf128`, `vmovmskps`,
///   `vcvttps2dq`/`vcvtdq2ps`, and the OS having enabled `ymm` state, which
///   `is_x86_feature_detected!` checks with the bit.
/// - `fma` — `vfmadd231ps`, the one-rounding `MulAdd`. Not implied by `avx2`
///   in CPUID any more than in rustc's feature model, and no shipping CPU has
///   ever offered one without the other (Intel: both since Haswell; AMD: FMA3
///   predates AVX2 by a generation — x86-64-v3 codifies the pairing). So
///   AVX2-without-FMA is not a narrower tier but a paper configuration, and a
///   two-rounding `MulAdd` for it would put two materially different kernels
///   under one environment fingerprint (`pixelflow-pipeline/src/journal.rs`).
///   A host lacking `fma` is refused.
const AVX2_FLOOR: &[Cpuid] = &[x86_feature!("avx2"), x86_feature!("fma")];

/// What the AVX-512 tier (`emit/avx512.rs`) needs beyond the floor.
///
/// - `avx512f` — the `zmm` register file (`zmm16..31` included) and the EVEX
///   encoding of everything arithmetic; `vcmpps` into a `k` register and the
///   `kmovw`/`kortestw` that read it (an arm's all-lanes test); `vptestmd`;
///   `vpternlogd` (`If`'s blend); `vrndscaleps` (`Floor`/`Round`);
///   the writemasked `vmovups` store of a remainder;
///   `vgatherdps zmm`; `vpmovzxbd zmm`; and `vcvttss2si`/`vmovq` in their
///   EVEX forms.
/// - `avx512dq` — `vpmovm2d`, which widens every comparison's `k` mask back
///   into a per-lane vector (the file's header says why F alone would fault
///   on any kernel with a comparison); the EVEX forms of the float logicals
///   `vandps`/`vorps`/`vxorps` (`BitAnd`/`BitOr`, `Neg`/`Abs`, the mask
///   blend); and EVEX `vpinsrq`. All DQ, not F.
/// - `avx512bw` — `vpshufb zmm`, a lookup's byte shuffle (`Lookup`). BW,
///   not F: an F+DQ part without BW would fault on any kernel with a lookup.
const AVX512_TIER: &[Cpuid] = &[
    x86_feature!("avx512f"),
    x86_feature!("avx512dq"),
    x86_feature!("avx512bw"),
];

fn missing(features: &[Cpuid]) -> Option<&'static str> {
    features.iter().find(|f| !(f.present)()).map(|f| f.name)
}

/// The widest tier this host can execute, or the floor feature it lacks.
pub(super) fn widest() -> Result<Isa, &'static str> {
    match (missing(AVX2_FLOOR), missing(AVX512_TIER)) {
        (Some(feature), _) => Err(feature),
        (None, Some(_)) => Ok(Isa::Avx2),
        (None, None) => Ok(Isa::Avx512),
    }
}

/// Pass the consuming crate's destination to the host kernel author.
#[cfg(feature = "metal")]
#[macro_export]
macro_rules! platform_kernel {
    ($($author:ident)::+ $(, $input:tt)*) => {
        $($author)::+!(x86_64_metal $($input)*)
    };
}

#[cfg(not(feature = "metal"))]
#[macro_export]
macro_rules! platform_kernel {
    ($($author:ident)::+ $(, $input:tt)*) => {
        $($author)::+!(x86_64 $($input)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (@device) => { None };
    (@device $device:expr) => { $device };
    (avx2: $avx2:literal, avx512: $avx512:literal, $(device: $device:expr,)? open: $open:expr $(,)?) => {
        $crate::__private::aot::LinkedTiers::__from_raw(
            &[
                (
                    $crate::__private::linker::IsaTag::Avx2,
                    $crate::__static_text!($avx2),
                ),
                (
                    $crate::__private::linker::IsaTag::Avx512,
                    $crate::__static_text!($avx512),
                ),
            ],
            $crate::__static_tiers!(@device $($device)?),
            $open,
        )
    };
}
