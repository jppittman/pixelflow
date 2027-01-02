# pixelflow

**Is.** The unified PixelFlow compiler and runtime crate: IR, e-graph search, native/WebAssembly/Metal/WebGPU codegen, `.pf` frontend, and `Lattice`/`Manifold` evaluation.

[Module map](../docs/MODULES.md) · [Library entry](src/lib.rs)

## Owns

- Private compiler internals: [ir](src/ir/intent.md), [search](src/search/intent.md), [codegen](src/codegen/intent.md), [frontend](src/frontend/intent.md), and opt-in [pipeline](src/pipeline/intent.md).
- Minimal public language and evaluation surface: `Kernel` (continuous and discrete functions), `Lattice` (finite domain `[w, h]` with backend selectors `Cpu`, `Metal`, `WebGpu`), and `Manifold` (the compiled program owning its code and argument bindings).
- The standalone `pfc` AOT compiler binary (`src/bin/pfc.rs`) and the `pipeline`
  tool runner (`src/bin/pipeline.rs`, feature `pipeline`).

## Never

- Never exposes `ir`, `search`, `codegen`, `frontend`, or `pipeline` modules publicly,
  under any feature.
- Never adds new public exports beyond `Kernel`, `Lattice`, `Manifold`, and the backend
  selectors (`Cpu`, `Metal`, `WebGpu`). Legacy exports listed in
  [pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt)
  only shrink.
- Never leaks host ISA, lane width, or target architecture outside `codegen/isa` and `PLATFORM_LANES`.

## Contract

- Downstream crates compose `Kernel` values, compile them into `Manifold`s on a `Lattice`,
  and collapse them without seeing compiler internals or hidden global compilation state.

## Enforced by

- Internal compiler test suite in [src/tests](src/tests/intent.md) and [tests/pf_to_dylib.rs](tests/pf_to_dylib.rs).
- `scripts/check-pixelflow-exports.sh` (ratcheted by [pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt)),
  `scripts/check-emit-boundary.sh`, and `scripts/check-platform-seams.sh`.

## Behind

- `DiscreteManifold` and `BilinearSampler` still exist as separate public types; they are
  to be absorbed into `Kernel` (a discrete kernel is a `Kernel`).
- `jit_cache` still backs compilation globally; compilation ownership is moving onto
  `Manifold` itself so the global cache can be deleted.
- Remaining legacy public exports are tracked in
  [pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt),
  which only shrinks.

## Decided in

[Denotation](../docs/DENOTATION.md) · [Master plan](../docs/MASTER_PLAN.md)
