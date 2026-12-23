//! The x86-64 probe: what each target's encoder needs, asked of CPUID.
//!
//! Every requirement names the instructions in the emitter that need it, so
//! a new encoding in `emit/avx2.rs` or `emit/avx512.rs` reaching for another
//! extension has one place to declare it — and `xtask isa-matrix` keeps its
//! own copy of these names honest by only running a tier this probe would
//! select.

use super::{Gfni, Target};

/// One CPUID feature an encoder's instructions need: the name CPUID (and
/// this crate's refusals) spell it by, and the probe for it.
/// `is_x86_feature_detected!` takes only a literal, so each feature carries
/// its own.
struct Feature {
    name: &'static str,
    present: fn() -> bool,
}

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
const AVX2_FLOOR: &[Feature] = &[
    Feature {
        name: "avx2",
        present: || std::is_x86_feature_detected!("avx2"),
    },
    Feature {
        name: "fma",
        present: || std::is_x86_feature_detected!("fma"),
    },
];

/// What the AVX-512 tier (`emit/avx512.rs`) needs beyond the floor.
///
/// - `avx512f` — the `zmm` register file (`zmm16..31` included) and the EVEX
///   encoding of everything arithmetic; `vcmpps` into a `k` register and the
///   `kmovw`/`kortestw` that read it (an arm's all-lanes test); `vptestmd`;
///   `vpternlogd` (`If`'s blend); `vrndscaleps` (`Floor`/`Round`);
///   `vrcp14ps`/`vrsqrt14ps`; the writemasked `vmovups` store of a remainder;
///   `vgatherdps zmm`; `vpmovzxbd zmm`; and `vcvttss2si`/`vmovq` in their
///   EVEX forms.
/// - `avx512dq` — `vpmovm2d`, which widens every comparison's `k` mask back
///   into a per-lane vector (the file's header says why F alone would fault
///   on any kernel with a comparison); the EVEX forms of the float logicals
///   `vandps`/`vorps`/`vxorps` (`BitAnd`/`BitOr`, `Neg`/`Abs`, the mask
///   blend); and EVEX `vpinsrq`. All DQ, not F.
/// - `avx512bw` — `vpshufb zmm`, a lookup's byte shuffle (`Lookup`). BW,
///   not F: an F+DQ part without BW would fault on any kernel with a lookup.
const AVX512_TIER: &[Feature] = &[
    Feature {
        name: "avx512f",
        present: || std::is_x86_feature_detected!("avx512f"),
    },
    Feature {
        name: "avx512dq",
        present: || std::is_x86_feature_detected!("avx512dq"),
    },
    Feature {
        name: "avx512bw",
        present: || std::is_x86_feature_detected!("avx512bw"),
    },
];

fn missing(features: &[Feature]) -> Option<&'static str> {
    features.iter().find(|f| !(f.present)()).map(|f| f.name)
}

/// What a target with [`Gfni::Present`] needs beyond its tier:
/// `vgf2p8affineqb`, a bit matrix product over GF(2) (`BitMatXor`). The `ymm`
/// form needs AVX and the `zmm` form AVX-512F, which each tier has, so the one
/// bit answers for both. No tier implies it: Gracemont has it with AVX2 and no
/// AVX-512, and Skylake-X has AVX-512 without it.
const GFNI: &[Feature] = &[Feature {
    name: "gfni",
    present: || std::is_x86_feature_detected!("gfni"),
}];

/// Every target this host can execute, the default first: the widest tier
/// before the narrower, and each with the extension before without. Or the
/// floor feature it lacks.
pub(super) fn runnable() -> Result<Vec<Target>, &'static str> {
    if let Some(feature) = missing(AVX2_FLOOR) {
        return Err(feature);
    }
    let mut tiers: Vec<fn(Gfni) -> Target> = Vec::new();
    if missing(AVX512_TIER).is_none() {
        tiers.push(Target::Avx512);
    }
    tiers.push(Target::Avx2);
    let mut extensions = Vec::new();
    if missing(GFNI).is_none() {
        extensions.push(Gfni::Present);
    }
    extensions.push(Gfni::Absent);
    Ok(tiers
        .into_iter()
        .flat_map(|tier| extensions.iter().map(move |&gfni| tier(gfni)))
        .collect())
}

/// The tiers an x86-64 binary links: AVX2 (the floor) and AVX-512, both, so
/// the tier [`detect`](super::detect) picks at startup is always present. The
/// NEON bytes are dropped here, at the seam, and never reach the binary.
///
/// Not public API: the expansion of an ahead-of-time kernel (`crate::aot`)
/// calls this with every tier's code, and the target keeps what it can run.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (avx2: $avx2:literal, avx512: $avx512:literal, neon: $neon:literal $(,)?) => {
        &[
            ($crate::isa::Isa::Avx2, $crate::__static_text!($avx2)),
            ($crate::isa::Isa::Avx512, $crate::__static_text!($avx512)),
        ]
    };
}
