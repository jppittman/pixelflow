# Running a PixelFlow application in the browser

The [browser session](session.rs) drives the same `EngineTroupe` API
(`EngineTroupe::with_config`, `register_transducer`, `play`, and
`play_with_audio`) as Linux and macOS. Keep the application constructor in
shared Rust.

## Build with Bazel

Use the [same linked scene dependency](../../../../BAZEL.md#linked-scenes)
in the native binary and `pixelflow_web`. The [example application](../../../../bazel/linked_scene_app.rs)
links its scene at startup, schedules it for the window, and binds values
on each frame request. The canvas driver installs the packaged WebGPU
program on first use when available. It can present the same bound frame
through Wasm SIMD when no device is available.

Serve `web_dist` with cross-origin isolation for shared memory. The runtime
supports both a `play.wasm` endpoint with WebAssembly MIME type and the
bundled `play.wasm.gz` file on a static host.

## Build a Cargo example

1. Optional: if your application uses `AudioScene::export()`, generate `audio.pfl`
   in `--web <directory>` (as in [Foldlight](../../../examples/foldlight.rs)).
2. Add a WASI `cdylib` example named `<example>-web`. In its
   [entry point](../../../examples/foldlight/web/mod.rs), compile the scene through
   `Lattice` (`Cpu` or `WebGpu`), export `start` with the C ABI, and launch via
   `EngineTroupe::with_config`, `register_transducer`, and `play` / `play_with_audio`.
3. Install `wasm32-wasip1-threads` with rustup. From the workspace root run
   `bash pixelflow-runtime/src/platform/web/build.sh <package> <example>`. The script
   packages the runtime in `target.noindex/<example>-web`. Add your HTML and
   page module there.

## Pull a real-valued field

On a worker, `Lattice::index(n).on(WebGpu).bake(&field)` compares the
direct field with legal factorizations at first-use prices. To reuse
a parameterized product, keep the same lattice and program across pulls.

```rust
let p = DiscreteParam::new([n as u32, 1]);
let zero = Kernel::constant(0.);
let field = Kernel::sum_over(n as u32, |i| {
    i.le(&Kernel::x()).select(p.nearest().at(i, &zero), &zero)
});
let grid = Lattice::index(n).on(WebGpu);
let mut plan = grid.prepare_product(&field)?.expect("ordered product");
let plane = plan.collapse(&[p.snapshot(samples)])?;
```

Here `n` is the number of samples and `samples` is an `Arc<Vec<f32>>`.
The default SIMD lattice accepts the same expression and snapshots.
Its collapse returns its table directly. On WebGPU
the driver submits all stages together and reads back the last plane.
A later pull can change the samples without changing an earlier result.
Missing or duplicate inputs, invalid grids, shader errors and device
limits are reported. Deploy the WASI module and runtime files from the
same build. The driver imports for linking and submitting have changed.

## Present sounds

Create windows and bind their possible sounds before launch. Send a sound
to a window to start it at the next device pull. Each window contributes
one field to the mix. Presenting another sound replaces the previous one.
Bind kernels with `AudioScene::bind`. Pass `..end` for a finite
duration or `..` for a proven whole-sample period of at most 2²⁴ samples.
The device prepares the same sampled manifolds on native and WASI.
For fixed scenes, call `audio.export()` in the host exporter and write the
bytes to `audio.pfl`. Build the same bindings in the app and pass
`audio.with_image(include_bytes!(concat!(env!("PIXELFLOW_BUILD"), "/audio.pfl")))`
to launch. Search runs once per continuous field during export. Device
preparation verifies the source expressions and binds local tables and
uniforms before specializing the sample clock and block widths. The image
is specific to this build. Dynamic scenes can still prepare directly.
A short-lived Rust worker prepares the browser device while rendering continues.
Presentations queued before the first pull follow the usual last-write rule.
The worklet links the resident modules once and reads captured tables
from the shared heap. Silent scenes do not open an audio context.

```rust
let music = audio.window();
let theme = audio.bind(tune(), ..);
music.present(theme)?;
```

Keep the window and sound in the application. Send `music.present(Sound::ZERO)?`
to silence that window and `music.present(theme)?` to restart it. Both messages
use the same queue. If several arrive before the next pull, the last wins.
A full queue reports an error. A dropped static sender leaves its last presentation
in place until it expires or the device closes.

For finite sampled audio, create a window with `AudioScene::sampled_window` at the source rate. Send a whole clip with `present` or interrupt it with `stop`. The worklet uses the same audio target and absolute sample clock as native output.

## Mount the page

Serve the directory over HTTPS or localhost. Use the included
[development server](serve.py) from that directory with a port argument,
or configure COOP `same-origin`, COEP `require-corp` and MIME type
`application/wasm`. Put a section in the page and run this module.

```js
import {openRuntime} from "./runtime.js";

const controller = new AbortController();
function fail(error) {
    if (controller.signal.aborted) return;
    controller.abort(error);
    console.error(error);
    document.body.textContent = String(error);
}
const runtime = await openRuntime({
    mount: document.querySelector("section"),
    signal: controller.signal,
    browserInput: true,
    fail,
});
const {input} = runtime.play();
```

Pass an optional `onInstallProgress(percent)` to `openRuntime` to show loading
progress inside the mount. The loader counts decoded Wasm bytes as the compiler
consumes them, including a bare gzip file from a static server. At 100 the image
has finished streaming. Keep the startup message visible until the first frame
replaces the mount's contents. A distributor that replaces the reactor request
with a CDN download owns progress for that stream.

With `browserInput` enabled, keyboard events are scoped to the mount and
its descendants. Make the mount focusable with `tabindex="0"`. The driver
forwards keys, canvas mouse buttons, motion, wheel and focus through `EngineEvent`.
Tab stays with the browser unless the focused application reports that
its current screen uses Tab. Before registration, pass the transducer through
`troupe.with_tab_navigation(app, |app| app.uses_tab())` to publish this
decision after each successful step. Shift+Tab always navigates backward. Escape
still reaches the application and releases the next Tab. Explain this
shortcut next to the stage and reference it with `aria-describedby`.
One primary touch acts as a left press. Release, cancellation and lost
capture end the press. The driver maps CSS coordinates to logical pixels.
Use `input("a")` for an accessible HTML
shortcut. Avoid a second keyboard listener. Existing pages that supply
their own input can leave `browserInput` off (the default).

The principal accepts one frame at a time. Returning
`None` on a frame request lets the browser sleep until input or a
visibility event. Return a scene while animation needs another
tick, even when a fixed simulation step has yet to elapse.

The current host supports one fixed-size surface with a width divisible by
four and table-free sound fields. The first input
opens the audio device if the application binds or imports any sounds. See
[Foldlight](../../../examples/foldlight/web/README.md) for native image comparisons,
offline audio verification and concurrent startup checks.
