# pixelflow-runtime/src/platform/web

**Is.** The browser end of the pull: one `PlatformOps` driver (`WebOps`) over
WASI shared memory, browser event-loop callbacks (`WebWaker`, `WebWorkers`),
and the JavaScript host scripts (`runtime.js`, `shared.js`, `thread.js`,
`wasi.js`, `callback.js`, `input.js`, `worklet.js`).

## Owns
- `WebOps`, `PlatformMemory`, `WebWaker`, and `WebWorkers` (`mod.rs`), parallel
  to `platform/linux/` and `platform/macos/`.
- Browser input translation (`events.rs`) and WASI session exports
  (`session.rs`).
- Browser host JS shims for shared WASI threads, Canvas 2D / WebGPU
  presentation, Web Audio worklet, and DOM input (`*.js`).

## Never
- No blocking wait on the browser principal thread.
- No separate `web_scene` or offline `gpu.js` pipeline: `RenderTarget` matches
  `Scene::Packed` and `Scene::WebGpu` compiled through `Lattice`.

## Contract
`mod.rs` exports `WebOps`, `PlatformMemory`, `WebWaker`, and `WebWorkers` —
applications use the same `EngineTroupe::with_config`, `register_transducer`,
`play`, and `play_with_audio` API as Linux and macOS. `runtime.js` exports
`openRuntime`.

## Enforced by
- `cargo check --target wasm32-wasip1-threads -p pixelflow-runtime` (default and
  `--features webgpu`).
- `node --test pixelflow-runtime/src/platform/web/*.test.mjs`.
- `scripts/check-cfg-encapsulation.sh`.

## Behind
- The surface size is fixed at launch. See [hardware verification](../../../../docs/results/2026-12-17-product-webgpu.md) for staged compute and its limits.

## Decided in
`docs/MASTER_PLAN.md` and `README.md` in this directory.
