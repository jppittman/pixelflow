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
[transducers](../actor-scheduler/README.md#composing-transducers) in the
engine's mailbox.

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
4. [The engine](src/engine_node.rs) treats `None` on a frame request as
   a skipped frame and returns the pacing credit. Returning a scene for
   any other event is an error.

The [driver](src/display/driver.rs) owns the frame pool and
[pacing policy](src/display/pacing.rs). A native refresh can grant at most
one frame request. The platform recycles a buffer once it is available
again. A buffer release and a display refresh are separate observations.
During a resize, each geometry event retires the previous generation.
Once the message that carried it is handled, outstanding demand triggers
allocation for the latest nonempty surface. The engine rejects late replies from older
generations even if their dimensions match.

## Audio

An [`AudioScene`](src/audio.rs) is one mono kernel. Mix by adding and duck by
multiplying: there is no mixer. What the kernel reads from the runtime is the
time since a `Start`, which the application sets with `play` and `stop`.

```rust
let (music, hop) = (Start::in_phase(), Start::whole());
let theme = music.time().started().select(tune().at(music.time() % 16., 0.), 0.);
let t = hop.time().seconds();
let sounding = hop.time().started().and(&t.lt(&0.16.into()));
let jump = sounding.select(takeoff(0.16).at(&t, 0.), 0.);
let scene = AudioScene::new(theme.add(&jump), [&music, &hop]);
```

`time % period` repeats a field and stays exact however long it plays.
`play_at` and `stop_at` take an `Instant`. A start is a point in absolute time
whether or not a device is open, so setting it cannot fail.

Open speakers or headphones by sending the engine a message, as for a window.
`device` is `None` for the system default. Send it again with another id to play
the same scene elsewhere, and `DestroySink(id)` to close one sink.

To offer a choice, send `RequestAudioDevices`. The answer is an
`EngineEventManagement::AudioDevices` event. Show each `AudioDevice`'s `label()`
and put the chosen one in `device`. How the platform names it stays inside the
runtime.

```rust
engine.send(Message::Management(AppManagement::CreateSink(SinkDescriptor {
    id: WindowId(1),
    device: None,
    scene: Arc::new(scene),
})))?;
```

A driver asks its device when each block will be heard, and each start lands
on the sample heard at that time. If a sink has already drawn past a start,
`Start::whole` plays the sound late from its beginning and `Start::in_phase`
joins it where it should be by now. See
[the design](../docs/runtime/2026-12-24-a-scene-plays-on-many-sinks.md).

`AudioTarget::render(heard, output)` fills mono samples, the first heard at
`heard`, and clips them to `[-1, 1]`. Get one from `scene.prepare(rate)`. This
path also works offline without the `audio` feature.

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
