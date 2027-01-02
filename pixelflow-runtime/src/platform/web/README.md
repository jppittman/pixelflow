# Running a PixelFlow application in the browser

The [browser session](session.rs) drives the same `EngineTroupe` API
(`EngineTroupe::with_config`, `register_transducer` and `play`) and the same
messages as Linux and macOS. Keep the application constructor in shared Rust.

## Application entry

Use an ordinary Rust binary with `fn main()`. Install the
`wasm32-wasip1-threads` standard library. Source [target.sh](target.sh)
in Bash to select the target and the reactor startup object shipped with
the installed Rust compiler.

```bash
source pixelflow-runtime/src/platform/web/target.sh
cargo rustc --release --target "$target" --bin my_app -- "${reactor_flags[@]}"
```

The principal instance runs `_initialize` and then Rust's `__main_void`
once. A nonzero status fails startup. On the browser thread, `play()`
installs the session and returns. JavaScript keeps driving `dispatch`
and `refresh`. Workers enter through `wasi_thread_start`.

To provide application imports, pass `prepareImports` to `openRuntime`.
It receives `{layout, signal, memory, mount}` and returns a namespace map.
Each namespace supplies `principal` and `worker` method tables. Call
`memory()` inside a method to obtain the current shared memory.

Serve `web_dist` with cross-origin isolation for shared memory. The runtime
supports both a `play.wasm` endpoint with WebAssembly MIME type and the
bundled `play.wasm.gz` file on a static host.

## Build a Cargo example

1. Optional: if your application uses `AudioScene::export()`, generate `audio.pfl`
   in `--web <directory>` (as in [Foldlight](../../../examples/foldlight.rs)).
2. Add a WASI binary example named `<example>-web`. In its
   [entry point](../../../examples/foldlight/web/mod.rs), compile the scene through
   `Lattice` (`Cpu` or `WebGpu`), and launch from `main` via
   `EngineTroupe::with_config`, `register_transducer` and `play`.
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

## Play sounds

Build the scene's kernel and its starts before launch, as on Linux and macOS
([runtime audio](../../../README.md#audio)). Keep the starts in the application,
and call `play` and `stop` on them.

For a Bazel application, declare `soundtrack = "music"`, call
`audio.export_library(directory)?` in the music build entry and pass
`music::link(audio)?` to launch. The same program accepts every supported
device rate. The sink binds its clock when it starts. An extraction alone
(`with_image`) still requires the device to compile rows.
A short-lived Rust worker prepares the browser device while rendering continues.
The worklet links the resident modules once and reads captured tables
from the shared heap.

Send `AppManagement::CreateSink` to play the scene, as on Linux and macOS.
Each sink has its own `AudioContext`, which the page opens after the first
gesture. The tune has been playing since `play`, so it joins part way through.
`RequestAudioDevices` lists what `enumerateDevices` shows this page, which is
nothing until the browser has granted it access to devices, and nothing where
an `AudioContext` has no `setSinkId`. The default device always works. The
page measures each context with `getOutputTimestamp` once a second, because the
audio thread has no system clock.

For finite sampled audio, create a window with `AudioScene::sampled_window` at
the source rate before opening a sink. Send a whole clip with `present` or
interrupt it with `stop`. Each sink begins a clip at its next pull. The worklet
uses the same audio target and sample clock as native output.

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
capture end the press. The driver maps CSS coordinates to logical points.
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
