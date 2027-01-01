# pixelflow

**Is.** The unified PixelFlow compiler and runtime crate: IR, e-graph search, native/WebAssembly/Metal/WebGPU codegen, `.pf` frontend, and `Lattice`/`Manifold` evaluation.

[Module map](../docs/MODULES.md) · [Library entry](src/lib.rs)

## Owns

- Private compiler internals: [ir](src/ir/intent.md), [search](src/search/intent.md), [codegen](src/codegen/intent.md), [frontend](src/frontend/intent.md), and opt-in [pipeline](src/pipeline/intent.md).
- Public language and evaluation surface: `Kernel`, `Uniform`, `Bits`, `Int`, `Cost`, `Monoid`, `BitMatrix`, [lattice](src/lattice/intent.md), `fastmath`, [raster](src/raster/intent.md), `linker`, and platform GPU surfaces.
- The standalone `pfc` AOT compiler binary (`src/bin/pfc.rs`) and the `pipeline`
  tool runner (`src/bin/pipeline.rs`, feature `pipeline`).

## Never

- Never exposes `ir`, `search`, `codegen`, `frontend`, or `pipeline` modules publicly,
  under any feature.
- Never leaks host ISA, lane width, or target architecture outside `codegen/isa` and `PLATFORM_LANES`.

## Contract

- Downstream crates compose `Kernel` values, compile them into `Manifold`s, and collapse them over `Lattice`s without seeing compiler internals.

## Enforced by

- Internal compiler test suite in [src/tests](src/tests/intent.md) and [tests/pf_to_dylib.rs](tests/pf_to_dylib.rs).
- `scripts/check-emit-boundary.sh` and `scripts/check-platform-seams.sh`.

## Behind

- Internal compiler passes and emitters stay `pub(crate)` behind the public `Kernel`/`Lattice`/`Manifold` boundary.

## Decided in

[Denotation](../docs/DENOTATION.md) · [Master plan](../docs/MASTER_PLAN.md)
