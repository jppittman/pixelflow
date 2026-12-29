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
//! an optional `Feature`, a row of `FEATURES`, asked of CPUID on its own
//! and never part of a tier's guarantee. A tier and a set of features is a
//! `Target`: everything emission reads about a machine, so two compiles for
//! one target are the same bytes. Which instructions a feature buys is
//! [`crate::emit`]'s to say.
//!
//! `PIXELFLOW_ISA` names a target exactly, overriding the choice *downward*:
//! `avx2` on an AVX-512 host runs the 256-bit backend with no optional
//! feature, `avx2+gfni` the same with one. That is how one machine tests what
//! others run. It is refused, never silently downgraded, when it names a
//! target the host cannot run. Read once, with the detection: the target is a
//! fact about the process, and a compile cache keyed on shape assumes it does
//! not change under it.
//!
//! See docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md.

pub(crate) mod named_rows;

use pixelflow_search::egraph::decision::induction;
use std::fmt;
use std::sync::OnceLock;

// The lane latch takes add, compare, umaxv, fmov, cbnz
// and b. Give the cross-file dependency one extra unit.
// On M2 Max a six-word tie lost even with no table reads.
// A direct broadcast adds the conversion back with fcvtzs.
// An index step takes add, cmp, b.eq and b, plus dup and
// ucvtf per coordinate. Entry costs cancel for small bounds.
const NEON_COUNTERS: induction::Matrix = induction::Matrix {
    sample: induction::Weights {
        trips: 7,
        addresses: 1,
        ..induction::Weights::ZERO
    },
    index: induction::Weights {
        trips: 4,
        samples: 2,
        ..induction::Weights::ZERO
    },
};

/// Byte width of the vector the JIT emits for on this host: 64 (AVX-512), 32
/// (AVX2) or 16 (NEON). The register width of the backend [`detect`]
/// selects, and the one width in the workspace — `pixelflow-core` asks for it
/// here rather than carrying a vector type of its own to assert against.
#[must_use]
pub fn jit_vector_bytes() -> usize {
    crate::emit::vector_bytes(detect())
}

/// Fixed-shape cost vector for the host platform this process emits for.
#[must_use]
pub fn platform_cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    target().cost_vector()
}

/// Cost model for the host platform this process emits for.
#[must_use]
pub fn platform_cost_model() -> &'static pixelflow_search::egraph::CostModel {
    target().cost_model()
}

/// Search model for the host platform this process emits for.
#[must_use]
pub fn platform_search_model() -> &'static pixelflow_search::egraph::decision::SearchModel {
    target().search_model()
}

/// Model for the frame graph, including named producer and read operands.
#[must_use]
pub fn platform_frame_model() -> &'static pixelflow_search::egraph::decision::SearchModel {
    target().row_model(pixelflow_search::runtime::interactions::RowKind::Named)
}

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
use x86_64 as probe;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
use aarch64 as probe;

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

    /// The name `PIXELFLOW_ISA` spells this tier as, with no optional feature.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }

    /// This tier with no optional feature: what every host that runs the tier
    /// can execute, and so what linked code is emitted for (`crate::aot`).
    pub(crate) const fn guaranteed(self) -> Target {
        Target {
            tier: self,
            features: 0,
        }
    }

    /// This tier with every optional feature that `present` answers for and
    /// the tier can have.
    fn with_features(self, present: impl Fn(&Row) -> bool) -> Target {
        FEATURES
            .iter()
            .filter(|row| present(row))
            .fold(self.guaranteed(), |target, row| {
                target.with(row).unwrap_or(target)
            })
    }

    /// Whether a host of this tier also runs `narrower`'s code.
    fn includes(self, narrower: Self) -> bool {
        self == narrower || matches!((self, narrower), (Self::Avx512, Self::Avx2))
    }
}

impl From<Isa> for crate::linker::IsaTag {
    fn from(isa: Isa) -> Self {
        match isa {
            Isa::Avx2 => Self::Avx2,
            Isa::Avx512 => Self::Avx512,
            Isa::Neon => Self::Neon,
        }
    }
}

impl From<crate::linker::IsaTag> for Isa {
    fn from(tag: crate::linker::IsaTag) -> Self {
        match tag {
            crate::linker::IsaTag::Avx2 => Self::Avx2,
            crate::linker::IsaTag::Avx512 => Self::Avx512,
            crate::linker::IsaTag::Neon => Self::Neon,
        }
    }
}

/// A CPU feature that some hosts of a tier have and others lack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Feature {
    /// Galois-field instructions. Gracemont has them with AVX2 and no
    /// AVX-512, and Skylake-X has AVX-512 without them.
    Gfni,
    /// The bit count of a 32-bit or 64-bit lane, at 512 bits. The narrower
    /// forms need AVX512VL, which no tier has, so AVX2 cannot have it.
    Vpopcntdq,
    /// ARM `FEAT_DotProd` (`SDOT` / `UDOT` 4-byte dot-product accumulate).
    DotProd,
}

/// One CPU feature: the name CPUID spells it by, and the probe for it. Both
/// come from one literal, so a refusal names the feature that was asked for.
struct Cpuid {
    name: &'static str,
    present: fn() -> bool,
}

/// What is known about one [`Feature`].
struct Row {
    feature: Feature,
    /// The narrowest tier whose guarantee its instructions build on.
    tier: Isa,
    cpuid: Cpuid,
}

impl Row {
    /// As `PIXELFLOW_ISA` spells it: CPUID's name, less the `avx512` prefix
    /// that the tier already says.
    fn name(&self) -> &'static str {
        let name = self.cpuid.name;
        name.strip_prefix("avx512").unwrap_or(name)
    }

    /// This feature's place in a target's set.
    const fn bit(&self) -> u64 {
        1 << self.feature as u64
    }
}

/// Every optional feature, in the order a target's name lists them.
const FEATURES: &[Row] = &[
    Row {
        feature: Feature::Gfni,
        tier: Isa::Avx2,
        cpuid: probe::x86_feature!("gfni"),
    },
    Row {
        feature: Feature::Vpopcntdq,
        tier: Isa::Avx512,
        cpuid: probe::x86_feature!("avx512vpopcntdq"),
    },
    Row {
        feature: Feature::DotProd,
        tier: Isa::Neon,
        cpuid: probe::arm_feature!("dotprod"),
    },
];

/// What code is emitted for: a tier, and the optional features beyond its
/// guarantee that emission may use.
///
/// A feature enters the set through `Target::with` only, which refuses one
/// the tier cannot have, so no aarch64 target holds an x86 feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    tier: Isa,
    /// The union of its features' [`Row::bit`]s.
    features: u64,
}

impl Target {
    /// Dense slot count covering every `(Isa, feature_mask)` combination.
    pub(crate) const SLOT_COUNT: usize = Isa::ALL.len() << FEATURES.len();

    /// The tier: which backend, and how wide.
    #[must_use]
    pub const fn isa(self) -> Isa {
        self.tier
    }

    /// Dense index in `0..Self::SLOT_COUNT` uniquely identifying `(tier, features)`.
    pub(crate) const fn slot_index(self) -> usize {
        ((self.tier as usize) << FEATURES.len()) | (self.features as usize)
    }

    /// Fixed-shape platform cost vector for this target (including any enabled
    /// optional CPU features such as GFNI and VPOPCNTDQ).
    #[must_use]
    pub fn cost_vector(self) -> &'static pixelflow_ir::PlatformCostVector {
        crate::emit::cost_vector(self)
    }

    /// Cost model for this target, constructed from [`Self::cost_vector`].
    #[must_use]
    pub fn cost_model(self) -> &'static pixelflow_search::egraph::CostModel {
        static MODELS: [OnceLock<pixelflow_search::egraph::CostModel>; Target::SLOT_COUNT] =
            [const { OnceLock::new() }; Target::SLOT_COUNT];
        MODELS[self.slot_index()].get_or_init(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(*self.cost_vector())
        })
    }

    /// Search model for this target, pairing [`Self::cost_model`] with its
    /// cache, call, scheduling and register allocation matrices.
    #[must_use]
    pub(crate) fn search_model(self) -> &'static pixelflow_search::egraph::decision::SearchModel {
        static MODELS: [OnceLock<pixelflow_search::egraph::decision::SearchModel>;
            Target::SLOT_COUNT] = [const { OnceLock::new() }; Target::SLOT_COUNT];
        MODELS[self.slot_index()].get_or_init(|| {
            let mut model = pixelflow_search::egraph::decision::SearchModel::from_cost_model(
                self.cost_model().clone(),
            );
            // Preserve the schedule experiment as a change of priors.
            // If four does not divide the row, a tie keeps one vector.
            #[cfg(feature = "schedule-experiment")]
            if self.isa() == Isa::Neon {
                const VECTORS: u32 = match option_env!("PF_EXPERIMENT_PIXELS") {
                    None => 2,
                    Some(s) => match s.as_bytes() {
                        b"4" => 1,
                        b"8" => 2,
                        b"16" => 4,
                        _ => panic!("PF_EXPERIMENT_PIXELS must be 4, 8 or 16"),
                    },
                };
                model.interleave.single.fixed = u32::from(VECTORS != 1);
                model.interleave.pair.fixed = u32::from(VECTORS != 2);
                model.interleave.quad.fixed = u32::from(VECTORS != 4);
            }
            model.induction = match self.isa() {
                Isa::Neon => NEON_COUNTERS,
                Isa::Avx2 | Isa::Avx512 => induction::Matrix::default(),
            };
            // M2 Max favored eliminating the repeated lane test even
            // across long gaps. Keep the existing layout on unpriced tiers.
            if self.isa() == Isa::Neon {
                model.guards.separate.tests = 1;
            }
            model
        })
    }

    /// The optional features in use.
    pub(crate) fn features(self) -> impl Iterator<Item = Feature> {
        self.rows().map(|row| row.feature)
    }

    fn rows(self) -> impl Iterator<Item = &'static Row> {
        FEATURES.iter().filter(move |row| self.has(row))
    }

    fn has(self, row: &Row) -> bool {
        self.features & row.bit() != 0
    }

    /// This target with `row`'s feature too, if its tier can have it.
    fn with(self, row: &Row) -> Option<Self> {
        self.tier.includes(row.tier).then_some(Self {
            features: self.features | row.bit(),
            ..self
        })
    }

    /// The first thing `wanted` needs that a host whose best target is this
    /// one lacks, by name. `None` if the host runs `wanted`.
    fn lacks(self, wanted: Self) -> Option<&'static str> {
        if !self.tier.includes(wanted.tier) {
            return Some(wanted.tier.name());
        }
        let missing = wanted.rows().find(|row| !self.has(row))?;
        Some(missing.name())
    }

    /// The target `name` spells: a tier, then `+` and a feature for each, in
    /// any order. The error names the part that is wrong.
    pub(crate) fn parse(name: &str) -> Result<Self, String> {
        let name = name.trim().to_ascii_lowercase();
        let mut parts = name.split('+');
        let tier = parts.next().expect("a split yields at least one part");
        let isa = Isa::ALL.into_iter().find(|isa| isa.name() == tier);
        let isa = isa.ok_or_else(|| {
            let tiers = Isa::ALL.map(Isa::name).join("`, `");
            format!("`{tier}` is not a tier, which is one of `{tiers}`")
        })?;
        parts.try_fold(isa.guaranteed(), |target, name| {
            let row = FEATURES.iter().find(|row| row.name() == name);
            let row = row.ok_or_else(|| {
                let names: Vec<_> = FEATURES.iter().map(Row::name).collect();
                let names = names.join("`, `");
                format!("`{name}` is not an optional feature, which is one of `{names}`")
            })?;
            let needs = row.tier.name();
            target
                .with(row)
                .ok_or_else(|| format!("`{tier}` cannot have `{name}`, which needs `{needs}`"))
        })
    }
}

/// The name `PIXELFLOW_ISA` spells this target as: its tier's, then each
/// feature it has, in `FEATURES`' order.
impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tier.name())?;
        self.rows().try_for_each(|row| write!(f, "+{}", row.name()))
    }
}

/// The environment override, for diagnosis and for CI. See [`target`].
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
/// it: the tier, and each optional feature in use (`avx512+gfni`). What a
/// measurement or a log records, since two processes emit the same code for
/// a kernel only where this is the same.
///
/// # Panics
///
/// On a host below the floor and on a refused `PIXELFLOW_ISA`, as [`detect`].
#[must_use]
pub fn target_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| target().to_string())
}

/// The target this process emits for, decided on the first call and fixed for
/// the life of the process.
///
/// | `PIXELFLOW_ISA` | target |
/// |---|---|
/// | unset | everything the host has: the widest tier with every optional feature |
/// | a tier (case-insensitive) | that tier and no optional feature |
/// | a tier, then `+feature` for each | that tier with exactly those features |
///
/// # Panics
///
/// On a host below the floor (x86-64 without AVX2 or without FMA), on a
/// `PIXELFLOW_ISA` that spells no target, and on one that spells a target this
/// host cannot execute, naming what is missing or wrong. Each is a refusal
/// rather than a fallback, so a run always emits what it says it emits.
#[must_use]
pub fn target() -> Target {
    static TARGET: OnceLock<Target> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let asked = std::env::var_os(OVERRIDE_VAR);
        let asked = asked.as_deref().map(std::ffi::OsStr::to_string_lossy);
        resolve(host(), asked.as_deref()).unwrap_or_else(|refusal| panic!("{refusal}"))
    })
}

/// The target a process on `host` emits for when `PIXELFLOW_ISA` is `asked`,
/// or why there is none.
fn resolve(host: Target, asked: Option<&str>) -> Result<Target, String> {
    let Some(asked) = asked else {
        return Ok(host);
    };
    let wanted = Target::parse(asked)
        .map_err(|reason| format!("{OVERRIDE_VAR}={asked:?} names no target: {reason}"))?;
    let Some(missing) = host.lacks(wanted) else {
        return Ok(wanted);
    };
    Err(format!(
        "{OVERRIDE_VAR}={wanted} needs `{missing}`, which this host lacks: the most it can run \
         is `{host}`. The override is refused rather than downgraded so that a run emits exactly \
         the target it was asked for, or nothing."
    ))
}

/// Everything this host has: its widest tier and every optional feature that
/// tier can have.
fn host() -> Target {
    let tier = probe::widest().unwrap_or_else(|missing| {
        panic!(
            "this CPU lacks `{missing}`, and the JIT has no tier below AVX2+FMA on x86-64: \
             pixelflow emits AVX2 or AVX-512 code on x86-64 and NEON on aarch64, and \
             nothing narrower (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)"
        )
    });
    tier.with_features(|row| (row.cpuid.present)())
}

/// The targets tests run: a CPU, and all it has. `xtask isa-matrix` runs the
/// same ones. A set of features no CPU has is not listed.
#[cfg(test)]
pub(crate) const PROFILES: [(&str, &str); 6] = [
    ("Haswell", "avx2"),
    ("Alder Lake", "avx2+gfni"),
    ("Skylake-X", "avx512"),
    ("Ice Lake, Zen 4", "avx512+gfni+vpopcntdq"),
    ("aarch64", "neon"),
    ("Apple Silicon, ARMv8.2+", "neon+dotprod"),
];

/// Every target a test can run in this process: see [`runnable_on`].
#[cfg(test)]
pub(crate) fn runnable_here() -> Vec<Target> {
    runnable_on(host())
}

/// Every profile `host` can execute, and `host` itself where it is none of
/// them, as a virtual machine that masks a feature can be.
#[cfg(test)]
fn runnable_on(host: Target) -> Vec<Target> {
    let mut targets: Vec<_> = PROFILES
        .into_iter()
        .map(|(_, name)| Target::parse(name).expect("a profile is a target"))
        .filter(|&target| host.lacks(target).is_none())
        .collect();
    if !targets.contains(&host) {
        targets.push(host);
    }
    targets
}

/// Literal ABI work for a direct NEON batch. Two branches (BL, RET),
/// three argument moves, two SP updates, a pair store for the inputs,
/// a result store and a result load. The callee reads each used axis.
pub const NEON_BATCH: pixelflow_search::runtime::tiles::invocation::Protocol = {
    use pixelflow_search::runtime::tiles::invocation::{Inputs, Protocol};
    Protocol {
        fixed: Inputs {
            body: 0,
            branches: 2,
            moves: 3,
            stack: 2,
            loads: 1,
            stores: 2,
            calls: 1,
        },
        coordinate_loads: 1,
    }
};

/// Literal ABI work for a linked native `KernelFn(ctx, out, pitch)` call.
pub const COLLAPSE_CALL: pixelflow_search::runtime::tiles::invocation::Protocol = {
    use pixelflow_search::runtime::tiles::invocation::{Inputs, Protocol};
    Protocol {
        fixed: Inputs {
            body: 0,
            branches: 2,
            moves: 3,
            stack: 2,
            loads: 1,
            stores: 2,
            calls: 1,
        },
        coordinate_loads: 1,
    }
};

/// Return the static [`Protocol`](pixelflow_search::runtime::tiles::invocation::Protocol)
/// for a native realization matching `(isa, abi)`.
#[must_use]
pub const fn call_protocol(
    isa: crate::linker::IsaTag,
    abi: crate::linker::AbiKind,
) -> pixelflow_search::runtime::tiles::invocation::Protocol {
    match (isa, abi) {
        (crate::linker::IsaTag::Neon, crate::linker::AbiKind::BatchCall) => NEON_BATCH,
        _ => COLLAPSE_CALL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(name: &str) -> Target {
        Target::parse(name).unwrap_or_else(|reason| panic!("{name:?}: {reason}"))
    }

    /// The process runs what `PIXELFLOW_ISA` asked for, and all the host has
    /// when it asked for nothing. A leg of `xtask isa-matrix` that ran
    /// another target would pass while testing the wrong code.
    #[test]
    fn the_process_emits_for_the_target_it_was_asked_for() {
        let asked = std::env::var_os(OVERRIDE_VAR);
        let expected = asked.map_or_else(host, |name| parsed(&name.to_string_lossy()));
        assert_eq!(target(), expected);
        assert_eq!(parsed(target_name()), target());
        assert_eq!(host().lacks(target()), None);
    }

    /// The op kinds kept at a 64x64 lattice, under `target`'s own prices, by
    /// a kernel the `kernel!` step expanded and its caller then composed.
    struct Composed<K, C> {
        /// What the macro saw.
        kernel: K,
        /// What the caller built around the macro's result.
        around: C,
    }

    impl<K, C> Composed<K, C>
    where
        K: FnOnce(&mut pixelflow_ir::ExprArena) -> pixelflow_ir::ExprId,
        C: FnOnce(&mut pixelflow_ir::ExprArena, pixelflow_ir::ExprId) -> pixelflow_ir::ExprId,
    {
        fn kinds(self, target: Target) -> Vec<pixelflow_ir::OpKind> {
            use pixelflow_ir::optimize::Optimize;
            use pixelflow_ir::{ExprArena, ExprData, LatticeShape};

            let mut source = ExprArena::new();
            let root = (self.kernel)(&mut source);
            let (mut expanded, root) = pixelflow_search::Saturate::macro_tier()
                .optimize(&source, root)
                .into_changed()
                .unwrap_or((source, root));
            let root = (self.around)(&mut expanded, root);
            let optimized = pixelflow_search::runtime::optimize_runtime_with_search(
                expanded.term(root),
                LatticeShape::new([64, 64]),
                target.search_model(),
            )
            .unwrap_or_else(|e| panic!("{target}: {e:?}"));
            let (arena, root) = &*optimized;
            let (mut pending, mut seen, mut kinds) = (vec![*root], Vec::new(), Vec::new());
            while let Some(id) = pending.pop() {
                if seen.contains(&id) {
                    continue;
                }
                seen.push(id);
                let node = arena.at(id);
                if let ExprData::Op(kind) = node.get() {
                    kinds.push(*kind);
                }
                pending.extend(node.children().map(|child| arena.id_of(child)));
            }
            kinds
        }
    }

    /// x86 has no instruction for an absolute fusion, so there the op is its
    /// steps, and taking it when something else already reads those steps
    /// repeats them. The `kernel!` step sees neither the target nor what its
    /// caller will read, and nothing undoes a fusion, so a kernel must reach
    /// the runtime tier unfused for an x86 target's prices to keep the
    /// shared steps.
    #[test]
    fn an_x86_target_keeps_the_steps_a_kernel_shares_with_its_caller() {
        use pixelflow_ir::OpKind;

        let fused = [
            OpKind::AbsDiff,
            OpKind::AbsLt,
            OpKind::AbsLe,
            OpKind::AbsGt,
            OpKind::AbsGe,
        ];
        for target in [Isa::Avx2, Isa::Avx512].map(Isa::guaranteed) {
            // `kernel!(|| (X - Y).abs())` times `X - Y`.
            let shared_difference = Composed {
                kernel: |a: &mut pixelflow_ir::ExprArena| {
                    let (x, y) = (a.push_var(0), a.push_var(1));
                    let difference = a.push_binary(OpKind::Sub, x, y);
                    a.push_unary(OpKind::Abs, difference)
                },
                around: |a: &mut pixelflow_ir::ExprArena, magnitude| {
                    let (x, y) = (a.push_var(0), a.push_var(1));
                    let difference = a.push_binary(OpKind::Sub, x, y);
                    a.push_binary(OpKind::Mul, magnitude, difference)
                },
            }
            .kinds(target);
            // `kernel!(|| if X.abs() < 1.5 { Y } else { X })` times `|X|`.
            let shared_magnitude = Composed {
                kernel: |a: &mut pixelflow_ir::ExprArena| {
                    let (x, y) = (a.push_var(0), a.push_var(1));
                    let magnitude = a.push_unary(OpKind::Abs, x);
                    let bound = a.push_const(1.5);
                    let inside = a.push_binary(OpKind::Lt, magnitude, bound);
                    a.push_ternary(OpKind::If, inside, y, x)
                },
                around: |a: &mut pixelflow_ir::ExprArena, chosen| {
                    let x = a.push_var(0);
                    let magnitude = a.push_unary(OpKind::Abs, x);
                    a.push_binary(OpKind::Mul, chosen, magnitude)
                },
            }
            .kinds(target);
            for (name, kinds) in [
                ("a shared difference", shared_difference),
                ("a shared magnitude", shared_magnitude),
            ] {
                assert!(
                    !kinds.iter().any(|kind| fused.contains(kind)),
                    "{target}, {name}: {kinds:?}"
                );
            }
        }
    }

    /// A host has the features its CPU reports, and of those only the ones
    /// its tier can have.
    #[test]
    fn a_host_has_what_its_cpu_reports_and_its_tier_can_have() {
        let all: Vec<_> = FEATURES.iter().map(|row| row.cpuid.name).collect();
        for (tier, reported, has) in [
            (Isa::Avx2, &[][..], "avx2"),
            (Isa::Avx512, &[], "avx512"),
            (Isa::Avx512, &["gfni"], "avx512+gfni"),
            (Isa::Avx512, &["avx512vpopcntdq"], "avx512+vpopcntdq"),
            (Isa::Avx2, &["avx512vpopcntdq"], "avx2"),
            (Isa::Neon, &all, "neon+dotprod"),
        ] {
            let host = tier.with_features(|row| reported.contains(&row.cpuid.name));
            assert_eq!(host.to_string(), has, "{tier:?} reporting {reported:?}");
        }
    }

    /// The override picks among what the host has, and a host that lacks part
    /// of what it was asked for refuses, naming that part.
    #[test]
    fn an_override_is_run_exactly_or_refused() {
        let host = parsed("avx512+gfni");
        assert_eq!(resolve(host, None), Ok(host));
        for name in ["avx2", "avx2+gfni", "avx512", "avx512+gfni"] {
            assert_eq!(resolve(host, Some(name)), Ok(parsed(name)));
        }
        for (name, offender) in [
            ("avx512+vpopcntdq", "needs `vpopcntdq`"),
            ("neon", "needs `neon`"),
            ("sse2", "`sse2` is not a tier"),
        ] {
            let refusal = resolve(host, Some(name)).expect_err(name);
            assert!(refusal.contains(offender), "{name:?}: {refusal}");
        }
    }

    /// Tests run profiles, so a feature in none of them would be untested.
    #[test]
    fn every_feature_is_in_a_profile() {
        for row in FEATURES {
            let tested = PROFILES.iter().any(|(_, name)| parsed(name).has(row));
            assert!(tested, "`{}` is in no profile", row.name());
        }
    }

    #[test]
    fn a_host_that_is_no_profile_is_tested_as_itself() {
        let host = parsed("avx512+gfni");
        assert!(runnable_on(host).contains(&host));
        assert_eq!(runnable_on(parsed("avx2+gfni")).len(), 2);
    }

    #[test]
    fn a_name_round_trips_and_is_case_insensitive() {
        for (_, name) in PROFILES {
            let target = parsed(name);
            assert_eq!(target.to_string(), name);
            assert_eq!(parsed(&name.to_ascii_uppercase()), target);
            assert_eq!(parsed(&format!(" {name} ")), target);
        }
        assert_eq!(parsed("avx2+gfni+gfni"), parsed("avx2+gfni"), "a set");
        assert_eq!(
            parsed("avx512+vpopcntdq+gfni").to_string(),
            "avx512+gfni+vpopcntdq",
            "the table's order, whatever order was given"
        );
    }

    /// Each refusal names the part that is wrong.
    #[test]
    fn a_name_that_spells_no_target_is_refused_by_its_offender() {
        for (name, offender) in [
            ("sse2", "`sse2` is not a tier"),
            ("", "`` is not a tier"),
            ("gfni", "`gfni` is not a tier"),
            ("avx2-gfni", "`avx2-gfni` is not a tier"),
            ("avx2+", "`` is not an optional feature"),
            ("avx2+fma", "`fma` is not an optional feature"),
            ("neon+gfni", "`neon` cannot have `gfni`, which needs `avx2`"),
            (
                "avx2+gfni+vpopcntdq",
                "`avx2` cannot have `vpopcntdq`, which needs `avx512`",
            ),
        ] {
            let reason = Target::parse(name).expect_err(name);
            assert!(reason.starts_with(offender), "{name:?}: {reason}");
        }
    }

    /// A host runs its own tier and any narrower one, with no feature it does
    /// not have. What it lacks is named.
    #[test]
    fn a_host_runs_what_it_has_and_names_what_it_lacks() {
        for (host, wanted, lacks) in [
            ("avx512+gfni", "avx2+gfni", None),
            ("avx512+gfni", "avx512", None),
            ("avx512+gfni", "avx512+gfni+vpopcntdq", Some("vpopcntdq")),
            ("avx512+gfni+vpopcntdq", "avx2+gfni", None),
            ("avx512", "avx2+gfni", Some("gfni")),
            ("avx2+gfni", "avx512", Some("avx512")),
            ("neon", "avx2", Some("avx2")),
            ("avx512", "neon", Some("neon")),
        ] {
            let missing = parsed(host).lacks(parsed(wanted));
            assert_eq!(missing, lacks, "{wanted} on {host}");
        }
    }

    /// A tier's own name is its target with no optional feature, whatever
    /// this host also has, and every host runs its tier's.
    #[test]
    fn a_tiers_name_is_what_the_tier_guarantees() {
        for isa in Isa::ALL {
            assert_eq!(parsed(isa.name()), isa.guaranteed());
            assert_eq!(isa.guaranteed().features().count(), 0);
        }
        assert_eq!(host().lacks(host().isa().guaranteed()), None);
    }

    #[test]
    fn native_allocation_prices_follow_the_target_and_then_the_trial() {
        use pixelflow_ir::PlatformCostVector;
        use pixelflow_search::egraph::{
            CostModel,
            decision::{SearchModel, allocation::carry},
        };

        for tier in Isa::ALL {
            for mask in 0..1_u64 << FEATURES.len() {
                let target = tier.with_features(|row| mask & row.bit() != 0);
                let vector = target.cost_vector();
                let stock = target.search_model();
                let stack = if tier == Isa::Avx512 { 3 } else { 2 };
                assert_eq!(
                    stock.allocation.carry.row(),
                    [stack, 1, 0, stack],
                    "{target}"
                );
                let mut flat = vector.to_array();
                let names = PlatformCostVector::column_names();
                for (i, column) in carry::COLUMNS.iter().enumerate() {
                    let index = PlatformCostVector::LEGACY_LEN + i;
                    assert_eq!(names[index], format!("allocation.carry.{column}"));
                    assert_eq!(
                        flat[index],
                        stock.allocation.carry.row()[i] as usize,
                        "{target}"
                    );
                    flat[index] = i + 7;
                }
                let imported = PlatformCostVector::from_array(flat);
                let policy =
                    SearchModel::from_cost_model(CostModel::from_platform_vector(imported));
                assert_eq!(policy.allocation.carry.row(), [7, 8, 9, 10]);
                let mut table = policy.coefficients();
                let key = ("allocation.carry", "reloads");
                assert_eq!(table.insert(key, 11), Some(7));
                let trial = policy.reweighted(table.clone()).expect("allocator trial");
                assert_eq!(trial.coefficients(), table);
                let inputs = carry::Inputs {
                    reloads: 2,
                    ..Default::default()
                };
                assert_eq!(trial.carry_benefit(0, 0, inputs), 22);
                assert_eq!(policy.carry_benefit(0, 0, inputs), 14);
                assert_eq!(stock.carry_benefit(0, 0, inputs), 2 * u128::from(stack));
            }
        }
    }

    #[test]
    fn all_native_targets_share_cost_vector_shape_and_extension_pricing() {
        use pixelflow_ir::{OpKind, PLATFORM_COST_LEN, PlatformCostVector};

        for (_, name) in PROFILES {
            let target = parsed(name);
            let vec = target.cost_vector();
            let model = target.cost_model();
            let raw = vec.to_array();
            assert_eq!(raw.len(), PLATFORM_COST_LEN, "{name}");
            assert_eq!(PlatformCostVector::from_array(raw), *vec, "{name}");
            assert_eq!(model.platform_vector(), vec, "{name}");
            assert_eq!(model.branch_cycles(), vec.branch_cycles(), "{name}");
            assert_eq!(
                model.guard_edge_min_work(),
                vec.guard_edge_min_work(),
                "{name}"
            );
            assert!(vec.branch_cycles() > 0, "{name}");

            for op in OpKind::all() {
                let cost = vec.op_cost(op);
                assert_eq!(model.cost(op), cost, "{name}: {op:?}");
                if PlatformCostVector::is_priced_real_op(op) {
                    assert!(cost > 0, "{name}: real op {op:?} must have non-zero cost");
                } else {
                    assert_eq!(
                        cost, 0,
                        "{name}: leaf/structural/reinterpret op {op:?} must be free"
                    );
                }
            }
        }

        // GFNI lowers BitMatXor dramatically on both AVX2 and AVX-512 without
        // altering BitMatOr.
        for (without, with) in [
            (parsed("avx2"), parsed("avx2+gfni")),
            (parsed("avx512"), parsed("avx512+gfni")),
        ] {
            let base = without.cost_vector();
            let gfni = with.cost_vector();
            assert!(
                gfni.op_cost(OpKind::BitMatXor) < base.op_cost(OpKind::BitMatXor),
                "GFNI must lower BitMatXor on {with}"
            );
            assert_eq!(
                gfni.op_cost(OpKind::BitMatOr),
                base.op_cost(OpKind::BitMatOr),
                "GFNI must not alter BitMatOr on {with}"
            );
        }

        // VPOPCNTDQ lowers Popcount on AVX-512 without altering BitMatOr/Xor.
        let avx512 = parsed("avx512").cost_vector();
        let vpopcnt = parsed("avx512+vpopcntdq").cost_vector();
        assert!(
            vpopcnt.op_cost(OpKind::Popcount) < avx512.op_cost(OpKind::Popcount),
            "VPOPCNTDQ must lower Popcount on avx512+vpopcntdq"
        );
        assert_eq!(
            vpopcnt.op_cost(OpKind::BitMatXor),
            avx512.op_cost(OpKind::BitMatXor),
        );

        // NEON prices its native Popcount, UAddSat, Lookup, and TBL BitMatOr
        // below the software-emulated baseline.
        let neon = parsed("neon").cost_vector();
        for op in [
            OpKind::Popcount,
            OpKind::UAddSat,
            OpKind::Lookup,
            OpKind::BitMatOr,
        ] {
            assert!(
                neon.op_cost(op) < PlatformCostVector::NEUTRAL.op_cost(op),
                "NEON native {op:?} must beat neutral fallback"
            );
        }

        // Active host cost model matches target().cost_model().
        assert_eq!(
            crate::platform_cost_model().platform_vector(),
            target().cost_vector()
        );
    }
}
