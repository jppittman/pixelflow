# core-term

**Is.** A terminal application that turns a shell's byte stream and user
input into a grid of cells and answers PixelFlow frame requests.

## Owns
- [Startup](src/main.rs) opens the PTY, creates the writer handle, starts
  the app and [PTY actors](src/io/event_monitor_actor/intent.md), then runs
  the [engine](../pixelflow-runtime/intent.md) on the main thread.
- [I/O](src/io/intent.md) moves bytes. [ANSI](src/ansi/intent.md)
  recognizes ordered runs and commands. [Terminal state](src/term/intent.md)
  interprets those, mouse, keys and control events.
- [TerminalApp](src/terminal_app.rs) is the state of a mailbox on the shared
  run queue. Its handler holds only the configuration. Each message returns
  its [effects](src/terminal_app/effects.rs), such as PTY replies, frames and
  clipboard requests, and the wiring delivers them in order. The PTY writer
  and the engine can each make the terminal wait. Neither ever
  [waits for it](../docs/runtime/2026-12-24-one-run-queue.md#cycles).
- `scene_for` packs changed rows of the snapshot. It invalidates the cell
  buffer on grid size or atlas generation changes, uses `Arc::make_mut`
  to preserve in-flight frames and binds the atlas shape *after* glyph
  insertion can grow it. It assigns glyphs their atlas slots and computes no
  coverage. Only startup does, for ASCII, before any actor runs.
- Skip a clean frame only when generation, geometry and border agree.
  Reject a stale requested extent. Synchronized output holds an existing
  frame or supplies the initial background when a drawable exists.

## Never
- Keep terminal semantics here. [Grid layout and field construction](../pixelflow-core/src/lattice/cell_grid.rs)
  and [scene specialization](../pixelflow-graphics/src/render/cell_grid.rs)
  sit across the rendering boundary. No native emitter, IR construction
  or pixel writes in the app. Compiler crates are [dev dependencies](Cargo.toml).
- No waiting in a handler and no sending from one. Return an effect.
- No parsing in a renderer, no display driver in a PTY actor and no bulk
  bytes on a priority lane. Use [scheduler backpressure](../actor-scheduler/intent.md).

## Contract
[Library modules](src/lib.rs) expose `spawn_terminal_app`, `TerminalApp`,
[TerminalData](src/messages.rs), configuration, input and emulation.
Dropping the returned `seat` stops the terminal, so drop the PTY actors first.
The app answers a frame request with `AppData::RenderFrame`, or `Skipped` when
nothing changed. It sends `RenderSurface` unasked, and only with something new
to show. Returning a scene records its generation.

## Enforced by
- [App tests](src/terminal_app.rs) compare incremental packing against a
  full rebuild, verify copy-on-write with retained frames and exercise
  resize bursts, DPI, selection, focus and clipboard responses. Others run
  the real mailboxes through child exit, window close, a crashed terminal and
  an engine that takes nothing.
- [Grid test support](tests/support/intent.md), [text equivalence](tests/print_text_equivalence.rs)
  and [actor round trips](tests/actor_roundtrip_tests.rs) isolate different
  boundaries. [Scene bench](benches/build_scene.rs) exercises app work.
- [Terminal ownership rule](../desloppify/rules/no-terminal-logic-in-pixelflow.json).

## Behind
December 2026. `build_scene` comments describe a metric-only rebind.
`CellGridView::frame` currently specializes on both shape and metrics.
The older `CellGridPackedManifold` has a different binding contract.
The [language proposal](../docs/language/2026-09-25-the-language-is-kernel.md)
D13 still raises the placement of grid-specific types.

## Decided in
[Discrete kernels](../docs/DENOTATION.md#6-discrete-kernels) ·
[Tables as kernels](../docs/language/2026-10-15-kernels-evaluate-kernels.md) ·
[Pipeline proposal](../docs/language/2026-09-24-one-pipeline.md) ·
[Module index](../docs/MODULES.md)
