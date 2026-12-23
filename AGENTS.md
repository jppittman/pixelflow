# Repository Guidelines

## Architecture map
For work spanning PixelFlow crates, start with the [master plan](docs/MASTER_PLAN.md). Use [DENOTATION](docs/DENOTATION.md) for semantics and the [module map](docs/MODULES.md) to reach each module’s `intent.md`. The [path audit](docs/COMPILER_PATHS.md) identifies shared work, legitimate specializations and the decisions connecting them. Check the linked implementation and tests before proposing new machinery. Distinguish local experiments from committed behavior and update the relevant section of the map when an architectural decision changes.

## Arithmetic is finite, and `f32` is a choice
Integer, bit-matrix and finite-field arithmetic are first-class in PixelFlow, for pixels, CPU training and the compiler's own cost evaluation. This is settled: read [arithmetic is finite](docs/language/2026-12-22-arithmetic-is-finite.md) before touching arithmetic, and do not re-argue its rulings (§0) or the objections it answers (§6). The type names the algebra, and only that algebra's laws apply. Dependency and reachability are OR of ANDs, never XOR of ANDs. Tables and matrices are operands, and the cost model chooses among low-level operations.

## Optimization placement
**An optimization belongs in the earliest representation that contains all the information necessary to justify it. A backend peephole is reserved for opportunities exposed by instruction selection and register allocation.**

Distinguish the category of every compiler decision before choosing where it lives:
- **Factorization** (e.g., Horner vs. Estrin evaluation, helper inlining): algebraic equivalence in the e-graph / IR.
- **Schedule** (e.g., LICM, arena insertion order, branching vs. blending, per-field `RecordKernel` splitting): evaluation order, sharing, and control flow.
- **Resource allocation policy** (e.g., carry register reserve, operand re-tying in `LinearScan`, spilling): target-constrained register/slot assignment.

## PixelFlow scene conventions

Read [scene composition](pixelflow-graphics/README.md#compose-a-scene) and compare [Chrome Sphere](pixelflow-runtime/examples/chrome_sphere.rs) with [Foldlight](pixelflow-runtime/examples/foldlight/art.rs). Express geometry in local coordinates, materials as functions returning `scene3d::Rgba`, and occlusion with whole-color selects. Blend fractional coverage in channels before packing. Use a cheap conservative mask that includes antialiasing and glow when skipping material work. Preserve the same underlying scene at overlaps.

A literal lifts to a constant field through `From`. The compiler owns type-directed conversion and scalar lowering. The library owns its field representation, literal meaning and selection. Keep pixel order in `Pixel::packed_shifts` and packing in `render::packed`. Test both byte orders, coverage edges and mixed SIMD batches. For Foldlight changes compare guarded rendering with the full material and run the CPU/Metal parity test on a Mac.

## Project Structure & Module Organization
This repository is a Cargo workspace centered on `core-term`, a terminal emulator built on PixelFlow. Primary crates live in `core-term/`, `pixelflow-core/`, `pixelflow-graphics/`, `pixelflow-runtime/`, `pixelflow-compiler/`, `pixelflow-search/`, `pixelflow-pipeline/`, `pixelflow-ml/`, `pixelflow-ir/`, `pixelflow-codegen/`, `actor-scheduler/`, and `actor-scheduler-macros/`. Shared docs live in `docs/`, reusable assets in `assets/`, developer scripts in `scripts/`, and automation tasks in `xtask/`. Keep terminal-specific behavior inside `core-term`; do not move terminal logic into PixelFlow crates.

## Build, Test, and Development Commands
Use the stable Rust toolchain from `rust-toolchain.toml`.

- `cargo build --workspace`: build all workspace crates.
- `cargo test -p <crate>`: run while iterating, on the crate being changed.
- `cargo test --workspace`: run once, before pushing. CI adds every feature, every OS and every ISA tier; do not reproduce that locally (`docs/process/TESTING.md`).
- `cargo run --release -p core-term`: launch the terminal directly.
- `cargo bundle-run`: build and run the macOS app bundle.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: enforce lint rules.
- `cargo bench -p pixelflow-core` or `cargo bench -p actor-scheduler`: run focused benchmarks.
- `bash scripts/setup-git-hooks.sh`: activate native `.githooks/` (`git config core.hooksPath .githooks`) and verify required hook tools (`cargo`, `rustfmt`, `python3`, `git-lfs`).
- `bash scripts/check-pre-commit.sh`: run staged-aware fast formatting and static checks against the git index snapshot (pass `--all` to run all fast checks against the whole working tree).

## Coding Style & Naming Conventions
Design denotationally: decide what a thing *means* as a mathematical object, and encode that meaning in the type system, before writing the code that manipulates it (see "Denote before you build" in `CLAUDE.md`). A rule that lives only in a doc comment — "this operand must be a constant", "these bits are a mask, not a number", "these coordinates are in the caller's space" — is an invariant some later pass will break, and the repair always costs more than the type would have.

Fold before you dispatch (see `CLAUDE.md`, and `docs/process/STYLE.md` Code Structure rule 3). A fold leaves fewer live possibilities than it found; dispatch keeps every case alive for everything downstream to carry, so the two are an ordering rather than a division of labor between `if` and `match` — collapse the cases wherever they collapse, and reach for `match` only where they genuinely cannot. Guard clauses and early returns are that rule at function scope and the strongest form of it: a `return` deletes a case rather than collapsing it, and takes the join point with it, which is why code written this way accumulates no `else` blocks. Flat control flow is the symptom; eliminating cases is the reason. Branchless is the limit — and it is a property of the *denotation*, not the instruction stream, so the short-circuit branch codegen emits around an `If` is not a violation: it changes the work done, never the value.

Adding a second implementation of something the repo already does one way: if that category is already a trait, write another `impl`; if it isn't, extract a trait around the existing implementation *first*, rather than forking it, copying it, or bolting on a mode flag (`RegisterAllocator` with `LinearScan` in `pixelflow-codegen` is the worked example). This is the same factoring at type scope — the case is settled once, where the concrete type is chosen, leaving every use downstream unconditional. A `Box<dyn Trait>` instead pays dispatch at every call, and on a hot path is usually better as a `match` over an enum or static dispatch.

Follow `docs/process/STYLE.md`. Prefer clear names over explanatory comments; use Rustdoc for public APIs and regular comments only for design rationale. Avoid boolean parameters when an enum or separate function is clearer. Use `snake_case` for functions/modules/files, `CamelCase` for types, and named constants instead of unexplained numeric literals.

## Testing Guidelines
Place unit tests near the code they exercise and integration tests under each crate’s `tests/` directory. Existing patterns include names such as `ansi_parser_message_tests.rs` and `actor_roundtrip_tests.rs`. Test public behavior rather than internal implementation details. Run crate-targeted tests such as `cargo test -p core-term` while iterating and `cargo test --workspace` once before opening a PR; CI runs the rest. Which test runs where, and the 30-second budget each test has, are in `docs/process/TESTING.md`.

## Commit & Pull Request Guidelines
Recent history favors short, imperative commits with optional conventional prefixes, for example `feat(core): ...`, `feat(optimizer): ...`, and `docs: ...`. Prefer a scoped subject when the affected crate is clear. PRs should describe the behavioral change, list the crates touched, reference related issues or design docs, and include screenshots or terminal output when UI/runtime behavior changed.

## Architecture Notes
Preserve the repository boundary: PixelFlow crates stay general-purpose, while PTY, ANSI, and terminal state handling belong in `core-term`. Keep dependencies minimal and handle `Result` values explicitly; workspace lints deny ignored must-use results.

### Platform Encapsulation & Web Boundary (Hard Rule for Agents)
Do **not** write platform-gnostic code, platform-specific forks, or new `target_os` / `target_arch` / `wasi` / `wasm32` checks without **explicit human authorization**.

- **Three allowed target-selection seams only**:
  1. `pixelflow-codegen/src/mod.rs` — CPU ISA (`x86_64`, `aarch64`, `wasm32`) and GPU driver/shader codegen (`metal`, `webgpu`).
  2. `pixelflow-core/src/lattice/` (`lattice/backend/mod.rs`, `lattice/mod.rs`) — `LatticeBackend` (`Cpu`, `Metal`, `WebGpu`).
  3. `pixelflow-runtime/src/platform/` & `pixelflow-runtime/src/engine_troupe/launch/` — OS drivers (`linux/`, `macos/`, `web/`).
- **No single-platform files or crates**: Do not add a web-only (or any single-OS) crate, file, or API without an existing parallel for Linux **and** macOS unless a human explicitly authorizes it. All browser host glue belongs inside `pixelflow-runtime/src/platform/web/`.
- **Never exclude the JIT or threads**: Do not add `cfg` gates that compile out the JIT, threads, rasterizer, or shared graphics/runtime modules on a target. Every target runs the same lattice, JIT, and scheduler architecture behind the three seams.
