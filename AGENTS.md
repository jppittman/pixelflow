# Repository guidelines

How to work in this repository, for people and for every coding agent. This is
the one copy: `CLAUDE.md` and `GEMINI.md` import it, so a rule goes here and
nowhere else. Three documents carry the depth:

- [`docs/process/STYLE.md`](docs/process/STYLE.md) — how code is written, with examples. Read it before writing any.
- [`docs/DENOTATION.md`](docs/DENOTATION.md) — what each object means and its laws.
- [`docs/codegen/floating-point.md`](docs/codegen/floating-point.md) — FP edge-case tables, target divergences, and trig domain rules.

## Project Overview & Build Systems

- **core-term** — GPU-free terminal emulator built on PixelFlow.
- **pixelflow** — unified eDSL compiler (IR, e-graph search, native/Wasm/Metal/WebGPU codegen, `.pf` frontend, lattice evaluation).
- **pixelflow-graphics** — color, vector coverage, fonts, UI, analytic 3D, and packed scene rendering.
- **pixelflow-runtime** — platform-agnostic display/input/audio runtime.
- **actor-scheduler** — cooperative actor scheduler with priority lanes (`Control > Management > Data`).

Bazel is the primary build system (`MODULE.bazel`, `BUILD.bazel`, `.bazelrc`). Cargo manifests (`Cargo.toml`, `Cargo.lock`, minimal `build.rs` shims) stay working for crates.io publishing, while CI, native/Objective-C compilation, linking, and bundling live in Bazel.

For work spanning crates, start with the [master plan](docs/MASTER_PLAN.md), [DENOTATION](docs/DENOTATION.md), [module map](docs/MODULES.md) (links to every `intent.md`), and [path audit](docs/COMPILER_PATHS.md).

## Critical Constraints

- **NO TERMINAL LOGIC GOES IN PIXELFLOW.** PixelFlow is a general-purpose graphics library being extracted to its own crate/repo. Keep it terminal-agnostic.
- **NO RAW LANE ARITHMETIC.** Do not perform raw operations on SIMD values without explicit direction. Build `Kernel` values (or `kernel!`) and let the compiler emit instructions.
- **SIMD is an implementation detail.** Nothing outside `pixelflow/src/codegen`'s emitters names a lane or observes vector width. The ISA tier (AVX2+FMA floor, AVX-512 where available on x86-64; NEON on aarch64) is decided once at startup by CPUID inside `pixelflow/src/codegen/isa`, never by build flags or public ISA-checking APIs (`docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md`). Nothing crosses a compiled kernel's ABI as a vector (`fn(ctx, out, pitch)`).
- **Minimal public API.** Do NOT widen visibility of internal APIs without explicit permission. Keep internals `pub(crate)`. Public crate-root surfaces are enforced by `scripts/check-pixelflow-exports.sh` and the shrink-only `scripts/pixelflow_exports_exceptions.txt`.
- **Subtract before you add.** Reach the good version of a primitive by removing machinery, not stacking it. Put the opinion in the types so wrong shapes don't compile.
- **The control plane is 64-bit.** Every index, id, count, extent, and bound describing *a program* (`ExprId`, `ValueId`, fold bounds, binder slots, class ids) is 64 bits wide unless a profiler measurement documented on the type justifies narrowing. The **data** plane stays narrow (`f32` lanes, `u32` pixels, ISA encoding fields).
- **Arithmetic is finite, and `f32` is a choice.** Integer, bit-matrix, and finite-field (GF(2), GF(2⁸)) arithmetic are first-class (`docs/language/2026-12-22-arithmetic-is-finite.md`). Do not default to `f32` or re-argue this:
  - *The type names the algebra.* Use only laws that algebra has (mod-2³² integers are a ring, not a field; `min`/`max` distribute over saturating unsigned `+`, not wrapping `+`).
  - *Dependency and reachability are OR of ANDs* (never XOR of ANDs, which cancels pairs of paths).
  - *Tables and matrices are operands*, replaced without recompiling.
  - *Rounding is explicit*; forms differing by tolerance never share an e-class.
- **Denote before you build.** Say what a thing *means* in the type system before writing code — a convention written only in a comment is an invariant something else will eventually break. When you extend a type's meaning, extend its type. Follow `.claude/skills/denotational-design/SKILL.md` (Abbott → Elliott → Pike).

### Platform boundary

Do **not** write platform-specific forks or new `target_os` / `target_arch` / `wasi` / `wasm32` checks without **explicit human authorization**.

- **Three allowed target-selection seams only:**
  1. `pixelflow/src/codegen/mod.rs` — CPU ISA (`x86_64`, `aarch64`, `wasm32`) and GPU shader codegen (`metal`, `webgpu`).
  2. `pixelflow/src/lattice/` (`lattice/backend/mod.rs`, `lattice/mod.rs`) — `LatticeBackend` (`Cpu`, `Metal`, `WebGpu`).
  3. `pixelflow-runtime/src/platform/` & `pixelflow-runtime/src/engine_troupe/launch/` — OS drivers (`linux/`, `macos/`, `web/`).
- **No single-platform files or crates** without Linux + macOS parallels (browser glue belongs in `pixelflow-runtime/src/platform/web/`).
- **Never exclude the JIT or threads** behind `cfg` gates. Every target runs the same lattice, JIT, and scheduler architecture behind the three seams.

Enforced by `scripts/check-platform-seams.sh` (`scripts/platform_seam_allowlist.txt` only shrinks).

### Floating point at the edges

**The language gives you the instruction.** Edge-case IEEE-754 conformance is not on offer — use scalar Rust `f32` where you need it. Full target-agreement and x86/aarch64 divergence tables, `AbsDiff`/FMA/`Recip` rules, and trig domain proofs live in [`docs/codegen/floating-point.md`](docs/codegen/floating-point.md). Key invariants:

- **A mask is a bit pattern, not a number** (all-ones true, all-zeros false; `Lit::Mask(bool)`). Never spell a true mask as `1.0`.
- **Never fold target-divergent ops on the build host:** `ConstantFold` declines platform-specific cases (`OpKind::fold_is_platform_specific`) and estimates (`Recip`, `Rsqrt`).
- **Take what the hardware gives; never hand-roll something slower and worse.**
- **Precision is on the table; range is not.** Out-of-domain trig (`|x| >= TRIG_DOMAIN = 2²⁰`, `|x| > 1` for `asin`/`acos`) returns **NaN**, never a clamped value (`pixelflow/src/tests/trig_range_jit.rs`). One definition of `sin` lives in `pixelflow/src/ir/passes`.

## Workspace Structure

Workspace with 11 member crates (each crate and `mod.rs` directory carries an `intent.md`; read it before editing):

| Crate | Purpose |
|-------|---------|
| `pixelflow` | Unified compiler & runtime: private `ir`, `search`, `codegen`, `frontend`, `pipeline`, public `Kernel`/`Lattice`/`Manifold`, plus `pfc` and `pipeline` binaries. |
| `pixelflow-core` | Public facade over `pixelflow` plus `harmonics` and `quadrature`. |
| `pixelflow-compiler` | Thin `proc-macro = true` crate exposing `kernel!` and `kernel_raw!`. |
| `pixelflow-graphics` | Colors (`Rgba8`, `Bgra8`, `Color`), fonts (TTF, SDF), vector coverage, UI, analytic 3D, packed scenes, cell grids. |
| `pixelflow-svg` | `include_svg!`: build-time AOT-compiled SVG kernels linked into the binary. |
| `pixelflow-ml` | Graphics ML experiments (harmonic attention, SH feature maps). Not part of the compiler cost model. |
| `pixelflow-runtime` | Display/input/audio drivers (macOS Cocoa/Metal, Linux X11, Web WASI/WebGPU), vsync, render pool. |
| `actor-scheduler` | Cooperative run queue, mailboxes, and priority lanes (`Control > Management > Data`). |
| `actor-scheduler-macros` | Procedural macros for the actor system. |
| `core-term` | Terminal emulator: PTY I/O, ANSI parser, emulator state, key translation. |
| `xtask` | Build tooling: ISA test matrix (`isa-matrix`), macOS app bundling (`bundle-run`). |

Role personas (algebraist, numerics, language mechanic, refactor, reviewer) live in `.claude/agents/`.

## Core Concepts

[`docs/DENOTATION.md`](docs/DENOTATION.md) is the source of truth and wins where summaries differ. Operational essentials:

- **Pull-based evaluation:** `Kernel ──compile──▶ Manifold ──collapse──▶ samples`. A `Kernel` is a pure DAG with one binder (the fold); coordinates are warped via `Kernel::at`. No per-batch entry, no interpreter, no per-frame heap allocation. Camera is fixed at origin (warp coordinates to move).
- **Macro vs. runtime optimization:** Two representations (`AST` and `ExprArena`); optimization runs on `ExprArena` via `impl Optimize` (`kernel!` saturates; `kernel_raw!` uses `Identity`). **The macro tier never resolves `Dwrt`** so `Kernel::at` warps reach differentiated operands before runtime lowering (`pixelflow-compiler/tests/derivative_under_warp.rs`).
- **E-graph & cost model:** Saturation uses the static latency prior (`CostModel::latency_prior()`). Rule provenance (`provenance-journal` feature) feeds hindsight labeling for the offline saturation Guide. Dropped approaches (do not re-propose): RL/critic self-play (`docs/compiler/2026-07-07-guided-saturation-redesign.md`) and learned models replacing the latency table (`docs/compiler/2026-09-01-schedule-cost-model-denotation.md`).
- **`If` guards its arms:** `if any(m) { a }`, `if !all(m) { b }`, then one bitwise select. No uniform-only or blend-only path, no mispredict pricing.
- **Optimization placement:** Place every optimization in the earliest representation with the information to justify it — **Factorization** in e-graph/IR, **Schedule** in program/lowering, **Resource allocation** in regalloc/emit.
- **ExprArena:** Open phase (`ExprArena`) vs. finished phase (`Rooted<ExprData>` inside `Kernel`); readers take `Term` for both.
- **Actors:** Priority lanes `Control > Management > Data`. Control/Management prioritize latency and time out aggressive senders. Platform event loops run on the main thread (macOS Cocoa requirement).

## Development Workflow

### CI is the gate

**Green CI is permission to submit.** If you can break it, CI should catch it (presubmit if cheap, postsubmit otherwise; broken postsubmit gets reverted per [`docs/process/POSTSUBMIT.md`](docs/process/POSTSUBMIT.md)). **A gap in CI is a check to write, not a caveat to attach.**

Principle checks report through the `Charter checks` aggregate job. Every new job in `.github/workflows/rust.yaml` must either be in `charter`'s `needs:` or documented in `scripts/check_charter_jobs.py`. Every baseline/allowlist/exceptions file only shrinks (`scripts/baseline_ratchet.py`). Docs-only CLs skip scalar build jobs via job-level `if` (and per-step guards on matrix jobs so required matrix check names are always reported).

### Build & Test Commands

Use Bazel for building and testing (`.bazelrc` shares `/tmp/pixelflow-bazel-cache` across worktrees; see [BAZEL.md](BAZEL.md)).

```bash
bazel test //... --config=unit     # Default while iterating (30s/test budget)
bazel test //...                   # Once, before pushing
bazel build --config=clippy //...  # Clippy lints
bazel build --config=rustfmt //... # Formatting checks
bash scripts/setup-git-hooks.sh    # Once per clone: activate .githooks/
bash scripts/check-pre-commit.sh   # Fast checks on staged index (--all for full tree)
```

Test tiers and budgets live in `docs/process/TESTING.md`. Unit tests sit beside the code; integration tests in `tests/` test public behavior. Build profiles: `dev` (`opt-level=0`, `pixelflow` at `opt-level=1`), `release` (`opt-level=3`), `bench` (LTO), `dist` (LTO + strip). Workspace lints deny `unused_must_use`, `let_underscore_must_use`, `allow_attributes`, and `fn_params_excessive_bools` (all errors must be handled explicitly).

### Commits & PRs

One logical change per commit. Conventional subject required (`fix`, `feat`, `chore`, `test`, `revert`, `docs`, `perf`, `refactor`, `ci`), body explains *why*.

### SIMD Backend Selection

Decided once per process at first compile in `pixelflow/src/codegen/isa` (no `-C target-feature`, no `build.rs` probe, no SSE2 or scalar fallback). On x86-64: AVX-512 (`avx512f`/`dq`/`bw`) or AVX2+FMA floor; on aarch64: NEON; optional extensions (e.g. GFNI) probed separately. Override for diagnosis/testing with `PIXELFLOW_ISA=avx2|avx2+gfni|avx512|avx512+gfni|neon` (refused if unsupported, never downgraded). AOT code uses only tier-guaranteed features.

## Code Style

[`docs/process/STYLE.md`](docs/process/STYLE.md) is the guide; change style rules there.

- **Clarity over comments:** `///` says what a public API does; `//` says why.
- **Guard clauses**, then `match` over `else if`; **fold before you dispatch**.
- **Fewer than 4 arguments**, no 3 adjacent of one type (`scripts/check-signatures.sh`). **No boolean arguments.**
- **Named constants**, no magic numbers. **Trait first.**
- **Platform `cfg` is encapsulation, not sprinkle** (`scripts/check-cfg-encapsulation.sh`).
- **`#[expect(lint, reason = "...")]`**, never `#[allow]`.

## Common Patterns

- **Authoring kernels:** Formulas go in `kernel!` (`kernel_raw!` to skip optimization for benchmarks). Host Rust composes finished kernels with `Kernel` methods and `pixelflow-graphics`. Read `.agents/skills/pixelflow-kernel-author/SKILL.md` before writing scenes, UI surfaces, or audio cues.
- **Scenes:** Read [pixelflow-graphics/README.md](pixelflow-graphics/README.md#compose-a-scene) and compare `pixelflow-runtime/examples/chrome_sphere.rs` with `pixelflow-runtime/examples/foldlight/art.rs`. Keep pixel order in `Pixel::packed_shifts` and packing in `render::packed`; test both byte orders, coverage edges, and mixed SIMD batches.
- **Actors:** Send via `Message::Control` (highest) / `Message::Management` / `Message::Data` (lowest, backpressure).

## Platform Notes & Debugging Pitfalls

- **macOS:** Cocoa MUST run on the main thread (`pixelflow_runtime` started from `fn main()`). PTY I/O uses kqueue.
- **Linux:** X11 (`display_x11`) needs `libx11-dev libxext-dev libxft-dev libfontconfig1-dev libfreetype6-dev libxkbcommon-dev`. PTY I/O uses epoll.
- **Different codegen across machines / slow JIT:** Tier is CPU-selected at runtime (`RUSTFLAGS`/`target-cpu` don't change JIT output). Check `PIXELFLOW_ISA`. `"this CPU lacks avx2"` is the hard x86-64 floor.
- **Looking for `Field`:** Removed. Compose `Kernel` values and collapse on a `Lattice`.
- **Inspecting e-graph choices:** Build with `--features saturation-telemetry` (logs JSONL to `$PIXELFLOW_SATURATION_TELEMETRY` or stderr; see `pixelflow/src/search/telemetry.rs`). Saturation budgets are deterministic rule-application/minted-id/iteration counts; wall clock is a fail-loud safety ceiling (`PIXELFLOW_SATURATION_CEILING_MS` overrides for diagnosis only).
- **Rule provenance:** Enable `--features provenance-journal` (off by default).
- **Glyphs & hot paths:** Loop nests live inside emitted code (one call per stripe). Glyph coverage is exact closed-form pixel area (`clamped_box_area` in `pixelflow-graphics/src/vector/loop_blinn/formula.rs`), cached per tile in `fonts/atlas.rs` — valid under translation only. Four scene channels compile together so shared geometry emits once.
- **Cost model measurement:** Re-derive `CostModel::latency_prior()` with `cargo run --release -p pixelflow --features pipeline --bin pipeline -- measure_latency_prior`.
