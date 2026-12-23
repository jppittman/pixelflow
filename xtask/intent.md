# xtask

**Is.** The workspace driver for testing executable CPU tiers and preparing the [terminal app](../core-term/intent.md). The build is an input to each run. A tier test changes the requested runtime ISA for the same binaries.

## Owns
- [Command dispatch](src/main.rs), workspace and Cargo target directory discovery, the `CoreTerm.app` layout, repeated LaunchServices starts and collection of crash diagnostics.
- `ISA_LEVELS` lists CPUs that exist, each as the target it runs. Haswell and Skylake-X are the bare tiers, AVX2 with FMA and AVX-512F with DQ and BW. `host_has_feature` checks the executing host. `IsaExecutionMode` determines which tests run for each eligible tier. A level with optional features (Alder Lake, `avx2+gfni`) runs only `FEATURE_TESTS`, the suites whose code a feature changes.
- The command sets `PIXELFLOW_ISA` per run. [ISA detection](../pixelflow-codegen/src/isa/intent.md) in the child owns instruction legality. [Codegen](../pixelflow-codegen/src/intent.md) owns the emitted programs.

## Never
- Never claim that a successful build tested an unavailable ISA. `NotRun` reports why a tier did not execute. A non-x86-64 host prints the scope of the command.
- No per-tier Cargo target, compiler flags or rebuilt executable. Derive the target directory from the workspace so the driver follows [Cargo configuration](../.cargo/config.toml).
- Do not put terminal behavior, kernel optimizations or OS event handling in the build driver. [Launch wiring](../pixelflow-runtime/src/engine_troupe/launch/intent.md) remains in runtime.

## Contract
- Run `cargo run -p xtask -- isa-matrix [--clippy] [--smoke | --build-only]`. The default runs the whole workspace per tier. Smoke selects with nextest filters over the one build (so it needs `cargo-nextest`), because `-p` would build again, and a filter that matches nothing fails. Smoke and build-only are mutually exclusive.
- `bundle` assembles the app. `bundle-run` also starts it. `launch-stability-check [--runs N] [--watch-seconds S]` exercises real launches and checks liveness and crash reports.
- `bake-eigen` converts the legacy eigenstructure dataset into Rust constants. Check the output consumer before invoking it.

## Enforced by
- [Presubmit](../.github/workflows/rust.yaml) exercises smoke mode and launch stability. [Postsubmit](../.github/workflows/postsubmit-flake-detection.yaml) requests full tier runs. A failed command must fail the invoking job.
- [The manifest](Cargo.toml) has no crate dependencies. The command dispatch rejects contradictory modes. Unknown CPU probe names panic.

## Behind
- As of 2026-12-22 the tier requirements are duplicated between the driver and codegen. A consistency test would make drift visible while keeping the driver independent of the renderer.
- `bake-eigen` still writes into the retired subdivision directory. No current [graphics](../pixelflow-graphics/intent.md) module consumes the result. The Cargo aliases cover bundling and baking only.

## Decided in
[Module map](../docs/MODULES.md) · [Runtime ISA selection](../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md) · [Selection as a phase](../docs/archive/plans/2026-10-08-selection-is-a-phase.md) · [As-if contract tests](../docs/process/2026-10-13-tests-check-the-as-if-contract.md)
