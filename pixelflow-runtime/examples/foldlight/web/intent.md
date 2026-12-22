# pixelflow-runtime/examples/foldlight/web

**Is.** The WASI application entry and page for the [runtime](../../../intent.md)
Foldlight example, using the same simulation and artwork as [desktop](../native/intent.md).

## Owns
- [The Rust entry](mod.rs) exports `start`, constructs a fixed 960 × 540 window,
  registers [the draw transducer](../draw.rs) and starts the engine with audio.
  [Game state](../game.rs), [simulation](../simulation.rs), [art](../art.rs)
  and [sound](../sound.rs) are shared Rust modules.
- `compile` selects a CPU lattice or, under `webgpu`, a WebGPU lattice.
  Both prepare [the scene](../../../../pixelflow-graphics/src/render/intent.md)
  once per extent and bind the same uniform order to each requested frame.
- [The page](index.html) and [play module](play.js) supply controls, renderer
  choice and status. [The native export](../../foldlight.rs) supplies the
  `audio.pfl` image included from `PIXELFLOW_BUILD`.

## Never
- Keep game logic out of JavaScript. [The shared browser host](../../../src/platform/web/intent.md)
  owns input translation, WASI workers, canvas presentation and the device
  callbacks. [WebGPU codegen](../../../../pixelflow-codegen/src/webgpu/intent.md)
  owns shader generation.
- Leave device-rate specialization and callback ownership to [the audio adapter](../../../src/audio/backend/intent.md).
  A browser frame request cannot advance the audio clock.

## Contract
[Build and launch instructions](README.md) use [the packaging script](../../../../scripts/foldlight-web.sh).
`start` links music and jump windows to the [registered machine](../../../src/api/intent.md).
[The page](play.js) calls `openRuntime` and forwards input. Unchanged idle
frames can skip presentation while controls remain active.

## Enforced by
[Offline verification](verify.js) exercises a jump, periodic music, silence
and restart and rejects unwanted standalone audio programs.
[Tab checks](../../../../scripts/foldlight-tabs.mjs) exercise browser startup.
[Native replay](../native/tests.rs) separately checks the shared frame logic.

## Behind
As of 2026-12-22 the browser duplicates `field` and `Shader::new` from the
native entry. The offline verification checks samples. It cannot establish
scene equality or input latency across the two renderers.

## Decided in
[Browser runtime](../../../src/platform/web/README.md) ·
[WebGPU evidence](../../../../docs/results/2026-12-17-product-webgpu.md) ·
[Module map](../../../../docs/MODULES.md)
