# Running a PixelFlow application in the browser

The [browser session](../src/platform/web/session.rs) accepts the same
`Transducer<Input = EngineEvent, Output = Option<Scene>>` as
`EngineHandle::register_transducer`. Keep the application constructor in
shared Rust. The browser links a program at build time and uses its
`SceneProgram::bind` implementation at each draw.

## Build a pair of examples

1. In the native example's `--web <directory>` path, call
   [`platform::export::scene`](../src/platform/export.rs) with the extent,
   RGBA field and ordered uniforms. Call `export::cue` once for each optional
   sound field. Use a different name for each field. Pass a duration for a
   finite cue or `None` for a kernel with a proven X cycle. Unlimited cues
   require a whole number of samples per period at the device rate, up to
   2²⁴ samples. The device rejects an inexact period before playback.
2. Add a WASI `cdylib` example named `<example>-web`. In its
   [entry point](../examples/foldlight/web/mod.rs), load `web_scene!()`
   into a `Bundle<N>` where N is the number of application uniforms.
   Export `start` with the C ABI. Pass `bundle.program(extent)` into the
   shared draw path and call `bundle.launch(title, app, audio, [])`.
   Use an empty `AudioScene` for silent apps or register named cues with
   `web_cue!(audio, "name")`. The last argument accepts optional preview
   input arrays for renderer comparisons.
3. Install `wasm32-wasip1-threads` with rustup. From the workspace root run
   `bash pixelflow-runtime/web/build.sh <package> <example>`. The script
   sets `PIXELFLOW_BUILD` and packages the runtime in
   `target.noindex/<example>-web`. Add your HTML and page module there.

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
    fail,
});
const {input, select} = runtime.play();
window.addEventListener("keydown", event => {
    if (/^[a-z ]$/i.test(event.key)) input(event.key);
});
```

Call `select("gpu")` or `select("simd")` to present the current scene with
either renderer. The principal accepts one frame at a time. Returning
`None` on a frame request lets the browser sleep until input, a renderer
change or a visibility event. Return a scene while animation needs another
tick, even when a fixed simulation step has yet to elapse.

The current host supports one fixed-size surface with a width divisible by
four, ASCII key presses, and table-free sound fields. The first input
opens the audio device if the application imports any voices. See
[Foldlight](../examples/foldlight/web/README.md) for native image comparisons,
offline audio verification and concurrent startup checks.
