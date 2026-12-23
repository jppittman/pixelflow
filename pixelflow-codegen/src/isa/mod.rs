//! Which instruction set the JIT emits for: decided once per process, by the
//! CPU, at the first call to [`detect`].
//!
//! Every backend in [`crate::emit`] compiles on every host — emission is a
//! pure function into bytes — so the target never decided which backends
//! *exist*, only which one is *instantiated*. The choice is CPUID's, not the
//! build's flags: the widest tier this host can execute, with a floor of
//! AVX2+FMA on x86-64 (there is no SSE2 tier) and NEON on aarch64. A host
//! below the floor is refused, loudly, with the feature it lacks named.
//!
//! The width follows the tier ([`jit_vector_bytes`]),
//! and nothing else in the workspace holds one: `pixelflow-core` asks for it
//! rather than carrying a vector type of its own to assert against.
//!
//! A tier is what every CPU of its class has. What only some of them have is
//! an *extension* (`Gfni`), asked of CPUID on its own and never part of a
//! tier's guarantee. The tier and its extensions together are the `Target`:
//! everything emission reads about a machine, so two compiles for one target
//! are the same bytes.
//!
//! `PIXELFLOW_ISA` names a target exactly, overriding the choice *downward*:
//! `avx2` on an AVX-512 host runs the 256-bit backend with no extension,
//! `avx2+gfni` the same with one. That is how one machine tests every x86
//! target. It is refused, never silently downgraded, when it names a target
//! the host cannot run. Read once, with the detection: the target is a fact
//! about the process, and a compile cache keyed on shape assumes it does not
//! change under it.
//!
//! See docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md.

use std::sync::OnceLock;

/// Byte width of the vector the JIT emits for on this host: 64 (AVX-512), 32
/// (AVX2) or 16 (NEON). The register width of the backend [`detect`]
/// selects, and the one width in the workspace — `pixelflow-core` asks for it
/// here rather than carrying a vector type of its own to assert against.
#[must_use]
pub fn jit_vector_bytes() -> usize {
    crate::emit::vector_bytes(detect())
}

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
use x86_64::runnable;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
use aarch64::runnable;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("pixelflow-codegen emits x86-64 (AVX2, AVX-512) and aarch64 (NEON) code only");

/// The instruction-set tier the JIT emits for. One per process.
///
/// Each names one backend in [`crate::emit`] and one vector width; the two
/// x86-64 tiers are ordered, and a host that can run `Avx512` can run `Avx2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// x86-64, 256-bit `ymm` kernels: AVX2 with FMA3, the floor.
    Avx2,
    /// x86-64, 512-bit `zmm` kernels: AVX-512F with DQ and BW.
    Avx512,
    /// aarch64, 128-bit NEON: the architecture's baseline, so its only tier.
    Neon,
}

impl Isa {
    /// Every tier. Ahead-of-time code is emitted for each (`crate::aot`).
    pub const ALL: [Self; 3] = [Self::Avx2, Self::Avx512, Self::Neon];

    /// The name `PIXELFLOW_ISA` spells this tier as, with no extension.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }

    /// This tier with no extension: what every host that runs the tier can
    /// execute, and so what linked code is emitted for (`crate::aot`).
    pub(crate) const fn guaranteed(self) -> Target {
        match self {
            Self::Avx2 => Target::Avx2(Gfni::Absent),
            Self::Avx512 => Target::Avx512(Gfni::Absent),
            Self::Neon => Target::Neon,
        }
    }
}

/// Whether emitted code may use the Galois-field instructions, which CPUID
/// reports apart from every tier: some AVX2-only CPUs have them and some
/// AVX-512 ones do not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gfni {
    Present,
    Absent,
}

/// What code is emitted for: a tier, and which extensions beyond the tier's
/// guarantee it may use. An extension is a field of the tiers that can have
/// it, so there is no aarch64 target with an x86 one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    Avx2(Gfni),
    Avx512(Gfni),
    Neon,
}

impl Target {
    /// Every target, in the order `PIXELFLOW_ISA`'s error message lists them.
    const ALL: [Self; 5] = [
        Self::Avx2(Gfni::Absent),
        Self::Avx2(Gfni::Present),
        Self::Avx512(Gfni::Absent),
        Self::Avx512(Gfni::Present),
        Self::Neon,
    ];

    /// The tier: which backend, and how wide.
    pub(crate) const fn isa(self) -> Isa {
        match self {
            Self::Avx2(_) => Isa::Avx2,
            Self::Avx512(_) => Isa::Avx512,
            Self::Neon => Isa::Neon,
        }
    }

    /// The name `PIXELFLOW_ISA` spells this target as: its tier's, then each
    /// extension it has.
    const fn name(self) -> &'static str {
        match self {
            Self::Avx2(Gfni::Present) => "avx2+gfni",
            Self::Avx512(Gfni::Present) => "avx512+gfni",
            _ => self.isa().name(),
        }
    }

    fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|target| name.trim().eq_ignore_ascii_case(target.name()))
    }
}

/// The environment override, for diagnosis and for CI. See [`requested`].
const OVERRIDE_VAR: &str = "PIXELFLOW_ISA";

/// The tier this process emits for: the widest the host can execute, unless
/// `PIXELFLOW_ISA` names another it can. Decided on the first call and fixed
/// for the life of the process.
///
/// # Panics
///
/// On a host below the floor (x86-64 without AVX2 or without FMA), naming the
/// missing feature, and on a `PIXELFLOW_ISA` that is no target's name or names
/// one this host cannot execute.
#[must_use]
pub fn detect() -> Isa {
    target().isa()
}

/// The name of the target this process emits for, as `PIXELFLOW_ISA` spells
/// it: the tier, and each extension in use (`avx512+gfni`). What a
/// measurement or a log records, since two processes emit the same code for
/// a kernel only where this is the same.
///
/// # Panics
///
/// On a host below the floor and on a refused `PIXELFLOW_ISA`, as [`detect`].
#[must_use]
pub fn target_name() -> &'static str {
    target().name()
}

/// The target this process emits for.
///
/// Decided on the first call and fixed for the life of the process: the
/// widest tier the host can execute with every extension it has, unless
/// `PIXELFLOW_ISA` names another target it can also execute.
///
/// # Panics
///
/// On a host below the floor (x86-64 without AVX2 or without FMA), naming the
/// missing feature; on a `PIXELFLOW_ISA` that is not a target's name; and on
/// one that names a target this host cannot execute. Each is a refusal rather
/// than a fallback, so a run always emits what it says it emits.
pub(crate) fn target() -> Target {
    static TARGET: OnceLock<Target> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let runnable = runnable().unwrap_or_else(|missing| {
            panic!(
                "this CPU lacks `{missing}`, and the JIT has no tier below AVX2+FMA on x86-64: \
                 pixelflow emits AVX2 or AVX-512 code on x86-64 and NEON on aarch64, and \
                 nothing narrower (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)"
            )
        });
        match requested() {
            None => runnable[0],
            Some(target) if runnable.contains(&target) => target,
            Some(target) => panic!(
                "{OVERRIDE_VAR}={} names a target this host cannot execute; it can run {}. The \
                 override is refused rather than downgraded so that a run emits exactly the \
                 target it was asked for, or nothing.",
                target.name(),
                names(&runnable)
            ),
        }
    })
}

/// Every target this host can execute, for a test that runs each in one
/// process.
#[cfg(test)]
pub(crate) fn runnable_here() -> Vec<Target> {
    runnable().expect("this host runs the tests, so it is above the floor")
}

/// `PIXELFLOW_ISA`, if set.
///
/// | value | effect |
/// |---|---|
/// | unset | the widest tier the host can execute, with every extension it has |
/// | `avx2`, `avx512`, `neon` (case-insensitive) | that tier and no extension, if the host can execute it; refused otherwise |
/// | `avx2+gfni`, `avx512+gfni` | that tier with the extension, likewise |
/// | anything else | panic, quoting the offending value — no silent failures |
fn requested() -> Option<Target> {
    let raw = std::env::var_os(OVERRIDE_VAR)?;
    let parsed = raw.to_str().and_then(Target::parse);
    Some(parsed.unwrap_or_else(|| {
        panic!(
            "{OVERRIDE_VAR}={raw:?} is not one of {}. This variable can only pick a target the \
             host can execute, never invent one — so an unrecognized value fails loudly rather \
             than picking a default.",
            names(&Target::ALL)
        )
    }))
}

fn names(targets: &[Target]) -> String {
    targets
        .iter()
        .map(|target| format!("`{}`", target.name()))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_can_execute_the_target_it_detected() {
        assert!(runnable_here().contains(&target()));
    }

    #[test]
    fn a_name_round_trips_and_is_case_insensitive() {
        for target in Target::ALL {
            assert_eq!(Target::parse(target.name()), Some(target));
            assert_eq!(
                Target::parse(&target.name().to_ascii_uppercase()),
                Some(target)
            );
            assert_eq!(Target::parse(&format!(" {} ", target.name())), Some(target));
        }
        for refused in ["sse2", "", "gfni", "neon+gfni", "avx2+", "avx2-gfni"] {
            assert_eq!(Target::parse(refused), None, "{refused:?}");
        }
    }

    /// A tier's own name is its target with no extension: `PIXELFLOW_ISA=avx2`
    /// emits what every AVX2 host can run, whatever this one also has.
    #[test]
    fn a_tiers_name_is_what_the_tier_guarantees() {
        for isa in Isa::ALL {
            assert_eq!(Target::parse(isa.name()), Some(isa.guaranteed()));
            assert_eq!(isa.guaranteed().isa(), isa);
        }
    }

    /// The default is the first, so the widest tier leads. A host that runs a
    /// target with an extension runs it without, which is what linked code
    /// relies on.
    #[test]
    fn the_widest_tier_is_first_and_every_tier_runs_without_extensions() {
        let targets = runnable_here();
        let bytes = |target: &Target| crate::emit::vector_bytes(target.isa());
        assert_eq!(
            Some(bytes(&targets[0])),
            targets.iter().map(bytes).max(),
            "{targets:?}"
        );
        for target in &targets {
            assert!(
                targets.contains(&target.isa().guaranteed()),
                "{target:?} of {targets:?}"
            );
        }
    }
}
