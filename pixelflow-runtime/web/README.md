# Running a PixelFlow application in the browser

The [browser session](../src/platform/web/session.rs) accepts the same
`Transducer<Input = EngineEvent, Output = Option<Scene>>` as
`EngineHandle::register_transducer`. Keep the application constructor in
shared Rust. Applications that compile scenes dynamically use the ordinary
`SceneLattice` and `SceneProgram::bind`. Start them with
`platform::web::launch(title, size, app, audio, uses_tab)` and use the SIMD renderer.
The driver passes packed frames to the same raster pool as linked scenes.
For a single fixed scene the host can also link a program at build time
for both SIMD and WebGPU.

## Build a pair of examples

1. In the native example's `--web <directory>` path, call
   [`platform::export::scene`](../src/platform/export.rs) with the extent,
   RGBA field and ordered uniforms.
2. Add a WASI `cdylib` example named `<example>-web`. In its
   [entry point](../examples/foldlight/web/mod.rs), load `web_scene!()`
   into a `Bundle<N>` where N is the number of application uniforms.
   Export `start` with the C ABI. Pass `bundle.program(extent)` into the
   shared draw path and call `bundle.launch(title, app, audio, [])`.
   Use an empty `AudioScene` for silent apps. The last argument accepts
   optional preview input arrays for renderer comparisons.
3. Install `wasm32-wasip1-threads` with rustup. From the workspace root run
   `bash pixelflow-runtime/web/build.sh <package> <example>`. The script
   sets `PIXELFLOW_BUILD` and packages the runtime in
   `target.noindex/<example>-web`. Add your HTML and page module there.

## Scene images

The host exports a fixed extent and one argument layout. Both the image
embedded in the WASI build and the WGSL fragment use the same extracted
rows. The first SIMD draw links a Manifold to the image's PlaneCache.
The first WebGPU draw completes the tables required for immutable storage.
Rebuild the reactor, shader and layout together after changing a scene.

## Pull a real-valued WebGPU field

On the host, call `Lattice::index(n).on(WebGpu).compute(&field, &[parameter])`.
Pass the graph to [`platform::export::compute`](../src/platform/export.rs).
Serve the resulting manifest, binary data and shaders together with
[`compute.js`](compute.js) and [`gpu.js`](gpu.js). A page with a WebGPU
device can then use the exported field repeatedly.

```js
import {prepareCompute} from "./compute.js";
const program = await prepareCompute(device, location.href);
try {
    const result = await program.pull([new Float32Array(n)]);
    console.log(program.extent, result.length);
} finally {
    program.close();
}
```

Each pull accepts a Float32Array per parameter in caller order. Uniform
defaults and captured tables are fixed at export. Each returned array is
an independent snapshot. Intermediate buffers stay on the GPU. The caller
owns the device and its loss handler. Device limits, missing inputs,
invalid lengths and shader failures reject the operation.

To run the [example](../examples/product_export.rs) on loopback, execute
these commands at the workspace root and open `http://127.0.0.1:8000/`.
The [test page](compute.test.html) checks three concurrent pulls against
an independent reference and verifies input and lifetime errors.

```sh
cargo run --locked --release -p pixelflow-runtime --example product_export -- target.noindex/product-web 44100
(cd target.noindex/product-web && python3 ../../pixelflow-runtime/web/serve.py 8000)
```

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

For dynamic windows, call `audio.reserve_windows(count)` before launch.
On the browser principal after launch, use `web::with_engine` to send the
returned command through `engine.send(Message::Management(AppManagement::Audio(command)))`.
Send the request from `AudioManagement::create()` the same way and poll its
reply on a later turn. Present through the granted lease. Send
`AudioManagement::destroy(lease)` for ordered retirement. A full presentation
queue stays full until the device drains it, even after a new grant.
Dropping a lease also retires its contents.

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
const {input, select} = runtime.play();
```

With `browserInput` enabled, keyboard events are scoped to the mount and
its descendants. Make the mount focusable with `tabindex="0"`. The driver
forwards keys, canvas mouse buttons, motion, wheel and focus through `EngineEvent`.
Tab stays with the browser unless the focused application reports that
its current screen uses Tab. Shift+Tab always navigates backward. Escape
still reaches the application and releases the next Tab. Explain this
shortcut next to the stage and reference it with `aria-describedby`.
One primary touch acts as a left press. Release, cancellation and lost
capture end the press. The driver maps CSS coordinates to logical pixels
even when changing renderers. Use `input("a")` for an accessible HTML
shortcut. Avoid a second keyboard listener. Existing pages that supply
their own input can leave `browserInput` off (the default).

Call `select("gpu")` or `select("simd")` to present the current scene with
either renderer. The principal accepts one frame at a time. Returning
`None` on a frame request lets the browser sleep until input, a renderer
change or a visibility event. Return a scene while animation needs another
tick, even when a fixed simulation step has yet to elapse.

The current host supports one fixed-size surface with a width divisible by
four and table-free sound fields. The first input
opens the audio device if the application binds or imports any sounds. See
[Foldlight](../examples/foldlight/web/README.md) for native image comparisons,
offline audio verification and concurrent startup checks.
