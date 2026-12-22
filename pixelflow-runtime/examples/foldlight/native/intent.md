# pixelflow-runtime/examples/foldlight/native

**Is.** The desktop entry for Foldlight, a [runtime](../../../intent.md) example
that binds a changing simulation to a reusable scene at the drawable extent.

## Owns
- [Native selection](mod.rs) uses the [CPU lattice](cpu.rs) by default and
  [Metal placement](metal.rs) on macOS with `metal`. Both pass a lattice to
  [Shader::new](../../foldlight.rs) to compile the same [art](../art.rs).
- `play` registers a resizable window and [the application](../draw.rs) using
  [register_transducer](../../../src/api/intent.md). The `audio` feature adds
  [music and effect windows](../sound.rs) before engine startup.
- [The simulation](../simulation.rs) observes keys, advances motion on frame
  requests and skips unchanged idle values only in the same generation.
  [Draw](../draw.rs) retains the program while the physical extent matches.
  A replacement generation can demand a new draw at the same shape.

## Never
- Keep gameplay in [game](../game.rs), artwork in fields and platform resource
  management in [launch](../../../src/engine_troupe/launch/intent.md).
  No backend should implement an independent simulation.
- [Graphics](../../../../pixelflow-graphics/src/render/intent.md) binds colours
  and frame arguments. [Lattice placement](../../../../pixelflow-core/src/lattice/backend/intent.md)
  delegates computation to [codegen](../../../../pixelflow-codegen/src/intent.md).

## Contract
[The executable](../../foldlight.rs) constructs `EngineTroupe`, then calls
`native::play`. Its separate `--web` path exports an audio image and reference
room pixels for [the browser example](../web/intent.md). It does not launch
the desktop event loop in export mode.

## Enforced by
[Replay tests](tests.rs) send frame requests without opening a window and
check lighting and support bounds. [Game tests](../game_tests.rs) check
contacts, movement and reachability. [The benchmark](../bench.rs) measures
render work into platform memory separately from presentation and input.

## Behind
As of 2026-12-22 `field` and `Shader::new` are duplicated in the executable
and [the WASI entry](../web/mod.rs). Keep the parameter order synchronized.
A common constructor fits beside the shared draw machine.

## Decided in
[Foldlight measurements](../../../../docs/results/2026-12-14-foldlight.md) ·
[Metal scheduling](../../../../docs/results/2026-12-15-foldlight-metal.md) ·
[Module map](../../../../docs/MODULES.md)
