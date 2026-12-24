# PixelFlow runtime

PixelFlow runs an application in a native window. The platform supplies
input events, display timing and drawable memory. The application answers
frame requests with a scene. The renderer fills the frame and returns it
to the platform for presentation.

## Play Foldlight

Hop across seven floating islands to the glowing portal. A red dotted arc
means the next ledge is too high. Bend the landscape to bring it within
reach. You can change the bend in midair.

From the workspace root, with the repository's stable Rust toolchain, run

```sh
cargo run --release -p pixelflow-runtime --example foldlight
```

The default renderer uses the CPU and starts without sound. The example
compiles the scene on the first frame and again when the drawable size
changes. Allow a moment for that work.

| Keys | Action |
|---|---|
| A / D or ← / → | Hop one island left or right |
| W / S or ↑ / ↓ | Bend the world in either direction |
| Space or F | Flatten the world |
| L | Toggle lighting, including the moon's cast shadow |
| O | Toggle ambient contact darkening |
| R | Restart the room, or return to the first room after winning |

Add `--features audio` for jump effects and a looping rendition of
“Au clair de la lune” drawn from Widor’s 1883 edition. On macOS you can
also choose Metal or combine both features.

```sh
cargo run --release -p pixelflow-runtime --example foldlight --features audio
cargo run --release -p pixelflow-runtime --example foldlight --features metal
cargo run --release -p pixelflow-runtime --example foldlight --features metal,audio
```

### Requirements

- **CPU** — The [native JIT](../pixelflow-codegen/src/isa/mod.rs) requires
  x86-64 with AVX2 and FMA or AArch64 with NEON. The runtime checks the
  host at startup, including when a scene uses Metal.
- **macOS** — The window driver uses an NSView display link and requires
  macOS 14 or newer. The optional Metal backend needs a Metal device.
- **Linux** — The window driver needs an X11 display and the X11 and Xext
  development libraries. On Debian or Ubuntu install `pkg-config libx11-dev
  libxext-dev`. Add `libasound2-dev` for audio. The driver uses XPresent
  for refresh timing when available and logs a warning before using a
  60 Hz timer when the library or server extension is unavailable.

For an offscreen introduction to the renderer, run
`cargo run --release -p pixelflow-runtime --example chrome_sphere`.
It writes `chrome_sphere_single.ppm` in the working directory and times the
rendering work without opening a window.

## Try the settings menu

[Settings](examples/settings.rs) drives a [menu](../pixelflow-graphics/README.md#menus-and-huds)
from runtime events. Drag across the slider or press Tab and adjust with
the arrow keys. Press R to reset. Resize the window to see how the same
fitted surface handles device pixels and logical pointer coordinates.
The application updates its state on input and supplies scenes on frame requests.

```sh
cargo run --release -p pixelflow-runtime --example settings
cargo test --release -p pixelflow-runtime --example settings
```

## Follow a frame

[Foldlight](examples/foldlight.rs) composes two stateful
[transducers](../actor-scheduler/README.md#composing-transducers) on the
engine thread.

```rust
use pixelflow_runtime::actor::mealy::Transducer;

let _handle = troupe
    .engine_handle()
    .register_transducer(simulation.then(draw.on_some()), window)?;
```

1. `Simulation` consumes an `EngineEvent`. Key presses change game state.
2. Each `RequestFrame` carries a timestamp and a `FrameTarget` with the
   drawable size in device pixels and its generation. The simulation
   advances in fixed steps and snapshots the game at that size.
   `on_some()` skips the drawing step when there is no snapshot.
3. `Draw` compiles [the scene](examples/foldlight/art.rs) for that extent.
   On subsequent requests at the same size, it binds the current values
   and returns a `Scene`. The lattice selects CPU or Metal. The game uses
   the same [geometry and materials](../pixelflow-graphics/README.md#compose-a-scene)
   on both.
4. [The engine](src/engine_troupe.rs) treats `None` on a frame request as
   a skipped frame and returns the pacing credit. Returning a scene for
   any other event is an error.

The [platform actor](src/display/platform.rs) owns the frame pool and
[pacing policy](src/vsync_actor.rs). A native refresh can grant at most
one frame request. The platform recycles a buffer once it is available
again. A buffer release and a display refresh are separate observations.
During a resize, each geometry event retires the previous generation.
At the end of the batch, outstanding demand triggers allocation for the
latest nonempty surface. The engine rejects late replies from older
generations even if their dimensions match.

## Audio

An [`AudioScene`](src/audio.rs) holds finite and repeating mono fields. Each field
uses X for elapsed seconds and Y = 0. Bind a field with `scene.bind` and
open a track with `scene.track()`. `track.play(sound)` replaces or restarts
the sound now, and `track.stop()` silences the track. `play_at` and `stop_at`
take an `Instant`. A track plays in absolute time whether or not a device is
open, so neither call can fail.

Open speakers or headphones by sending the engine a message, as for a window.
`device` is `None` for the system default. Send it again with another id to play
the same scene elsewhere, and `DestroySink(id)` to close one sink.

```rust
engine.send(Message::Management(AppManagement::CreateSink(SinkDescriptor {
    id: WindowId(1),
    device: None,
    scene: Arc::new(scene),
})))?;
```

A driver asks its device when each block will be heard, and each start lands
on the sample heard at that time. If a sink has already drawn past a start,
it plays a finite sound whole from its next sample and joins a loop in phase.
See [the design](../docs/runtime/2026-12-24-a-scene-plays-on-many-sinks.md).

`prepare(sample_rate)` compiles each field at the requested rate.
For a loop, use `scene.bind(field.periodic_x(seconds), ..)`. Preparation
requires a provable whole-sample period of at most 2²⁴ samples for
unlimited playback. A cycle that fits in 4 MiB is baked once. Larger
cycles run live. Both wrap the integer sample offset before converting
to floating point, so playback retains sample precision across cycles.

`AudioTarget::render(heard, output)` evaluates active intervals on demand with
bounded scratch space, mixes overlapping voices and clips the mono sum to
`[-1, 1]`. `heard` is when the first sample is heard. Only a voice's local time
enters its field. This path also works offline without the `audio` feature.

On Linux the `audio` feature links ALSA, and without it `CreateSink` is an
error. Each sink runs on its own thread or callback and copies the mono mix to
each output channel. Display requests never advance sound. See the
[jump sound](examples/foldlight/sound.rs) and the
[game's registration code](examples/foldlight/native/mod.rs).

## Verify and measure

```sh
cargo test --release -p pixelflow-runtime --example foldlight
cargo test --release -p pixelflow-runtime --lib audio::
```

On a Mac with Metal, compare rendering on the two backends and run the
[offscreen benchmark](examples/foldlight/bench.rs).

```sh
cargo test --release -p pixelflow-runtime --features metal --example foldlight metal_surface_matches_cpu
cargo test --release -p pixelflow-runtime --features metal --example foldlight foldlight_backend_bench -- --ignored --nocapture
```

The benchmark reports setup separately, then CPU wall time, synchronous
Metal wall time and GPU execution time at 960×540 and 1920×1080. It omits
window presentation and refresh waits. Its results measure rendering
latency.
