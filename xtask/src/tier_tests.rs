//! Which tests `isa-matrix` runs at each x86-64 ISA level.

use crate::IsaExecutionMode;

/// One run of already-built test binaries under a level's `PIXELFLOW_ISA`.
pub enum TierTests {
    /// The workspace, doctests included.
    Workspace,
    /// The workspace's tests a nextest filter selects. A filter, never `-p`:
    /// selecting packages changes which features Cargo unifies, so the
    /// binaries the matrix built once do not match and are built again, inside
    /// the level (2m30s of the presubmit job, measured 2026-12-23).
    Matching(&'static str),
}

impl TierTests {
    pub fn cargo_args(&self) -> Vec<&'static str> {
        match self {
            Self::Workspace => vec!["test", "--workspace", "--all-features", "--no-fail-fast"],
            // `--no-tests fail`: a filter naming a module that has moved is a
            // failure. libtest calls zero tests a pass, and the closed form's
            // tests ran at no level from the day their module moved.
            Self::Matching(filter) => vec![
                "nextest",
                "run",
                "--workspace",
                "--all-features",
                "--profile",
                "ci",
                "--no-fail-fast",
                "--no-tests",
                "fail",
                "-E",
                filter,
            ],
        }
    }
}

/// The suites that emit, link and run what an optional feature changes,
/// and what a PASS from them covers.
/// `pixelflow-codegen` compares every profile the host runs and holds
/// linked code to its tier; `words` runs the word ops through the API.
pub const FEATURE_TESTS: (&str, TierTests) = (
    "features: codegen + core's word tests",
    TierTests::Matching(
        "package(pixelflow-codegen) | binary_id(pixelflow-core::words) \
         | binary_id(pixelflow-core::word_rebind)",
    ),
);

/// The tests `mode` runs per level.
///
/// `Smoke` names crates rather than the workspace, and the choice is not
/// "the fast tests" — it is **the crates whose output is per-level
/// machine code**. `pixelflow-codegen` emits it and `pixelflow-ir` defines
/// what it must compute; their suites check the JIT's values against
/// scalar references on the same inputs, so a level-specific miscompile
/// shows up as a value mismatch rather than a build error.
///
/// `pixelflow-core` is here because it *bakes* kernels — `Lattice::bake`
/// runs the whole optimizer-to-JIT path on expressions no synthetic test
/// writes, and then checks the pixels. That is a different question from
/// "does this op round-trip", and it was the only job that could have
/// caught a register allocator whose guard reconciliation was skipped on
/// one path: the shape needs a spilled value reloaded exactly at a
/// `If` arm's end, which a 600-node baked kernel produces and a
/// hand-written one does not. It ran at one tier only, and the bug was
/// invisible there because that tier reserved one more scratch register
/// per `MulAdd` and so allocated a different schedule.
///
/// `pixelflow-compiler` is here for the same reason: `kernel!`'s tests
/// bake what the macro expands to and pin the values, so its suite is
/// the one that runs the front end's programs through every tier's
/// emitter. A value the optimizer may compute through an estimate is the
/// tier's: `Recip`'s accuracy is `rcpps`'s at AVX2 and `vrcp14ps`'s at
/// AVX-512, and a test that pinned a quotient bit for bit passed at
/// AVX-512, where it was written, and failed at AVX2 — which presubmit's
/// plain `cargo test` sees only on a runner whose widest tier is AVX2.
///
/// `pixelflow-pipeline` is here for a narrower reason: it does not emit
/// machine code, but it *reads the vector width*. Its lane count is
/// `jit_vector_bytes() / 4`, so its measurement harness computes
/// different numbers at 8 and 16 lanes, and its plausibility floor is an
/// assertion over one of them. That made it per-level in behavior while
/// looking per-level in nothing else, and a floor test that restated the
/// formula as a literal passed at one level and failed at the others for
/// eight days of postsubmit before anything presubmit could see it.
///
/// Every other crate is left to postsubmit's workspace run, and that is
/// a price, not a claim that its tests mean the same at every level: a
/// test anywhere that bakes a kernel and pins its value is per-level
/// (the compiler's was). What earns a crate its place here is how much
/// of its suite is that, for what it costs to run per level.
///
/// The economics are why this belongs presubmit at all: the test binaries
/// are built once, so the marginal cost is execution only — under half a
/// minute per level.
///
/// `pixelflow-graphics` is here because its pixels are the tier's. A
/// register-allocator `unreachable!` reachable on AVX2+FMA alone (#1258)
/// and a glyph under a zoom that held its bound at AVX-512 and not at AVX2
/// both reached `main` while only a part of the crate ran here. Its
/// `loop_blinn` unit tests hold a glyph piece's closed form to an `f64`
/// reference arc by arc: spelled `δ/d`, a root's quotient became a hoisted
/// `recip` estimate, `3.9e-2` of coverage wrong at AVX2 and a tenth of
/// that at AVX-512.
pub fn of(mode: &IsaExecutionMode) -> Option<TierTests> {
    match mode {
        IsaExecutionMode::BuildOnly => None,
        IsaExecutionMode::Smoke => Some(TierTests::Matching(
            "package(pixelflow-codegen) | package(pixelflow-ir) \
             | package(pixelflow-core) | package(pixelflow-compiler) \
             | package(pixelflow-pipeline) | package(pixelflow-graphics)",
        )),
        IsaExecutionMode::BuildAndTest => Some(TierTests::Workspace),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cargo_args(mode: IsaExecutionMode) -> Vec<&'static str> {
        of(&mode)
            .expect("a mode that executes tests names them")
            .cargo_args()
    }

    /// The matrix builds `--workspace --all-features` once. Another selection
    /// of packages or features is another build, inside a level.
    #[test]
    fn every_level_runs_the_binaries_the_matrix_built() {
        for mode in [IsaExecutionMode::Smoke, IsaExecutionMode::BuildAndTest] {
            let args = cargo_args(mode);
            assert!(args.contains(&"--workspace"), "{args:?}");
            assert!(args.contains(&"--all-features"), "{args:?}");
            assert!(!args.contains(&"-p"), "{args:?}");
        }
    }

    #[test]
    fn smoke_is_a_subset_and_an_empty_one_fails() {
        let args = cargo_args(IsaExecutionMode::Smoke);
        assert!(args.contains(&"-E"), "{args:?} runs the whole workspace");
        assert!(
            args.windows(2).any(|w| w == ["--no-tests", "fail"]),
            "{args:?}"
        );
    }
}
