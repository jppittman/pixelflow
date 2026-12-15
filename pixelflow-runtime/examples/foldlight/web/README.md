# Foldlight in a browser

The [shared PixelFlow browser host](../../../web/README.md) handles startup, rendering and audio.
Foldlight supplies its Rust application, controls and reference scenes.

From the workspace root, install the stable Rust target once and run the local server.

```sh
rustup target add wasm32-wasip1-threads
scripts/foldlight-web.sh 8770
```

Open [Foldlight](http://127.0.0.1:8770/). Start with WASM SIMD or use
[WebGPU](http://127.0.0.1:8770/?renderer=gpu). Switch during play with the
buttons above the canvas. Both render the same Rust simulation at 960 × 540.
Use A/D to hop, W/S to bend, space to flatten, L/O for lighting and ambient
occlusion, M to silence or restart music, and R to restart the game. Arrow keys and the on-screen buttons also work.

[Run parity checks](http://127.0.0.1:8770/?test) in a browser with WebGPU.
The test renders two 16-second cycles on an offline 48 kHz device. It
triggers a jump during the first cycle, checks for exact repetition outside
the jump and compares the difference to the takeoff formula.
Use [44.1 kHz](http://127.0.0.1:8770/?test&rate=44100) to
exercise a cycle boundary inside a worklet block. It also silences and
restarts the music window and checks the samples after each command.
The test compares both renderers to three native RGBA frames including two moving poses and independent lighting
changes. Any channel difference over one fails. Readback is test-only.

## Concurrent startup

With the server running, run `node scripts/foldlight-tabs.mjs 8770` from
the workspace root. Set `CHROME` to the Chromium executable if it isn't
named `google-chrome`. The test uses two temporary browser profiles so
the tabs have two independent connection pools. Each profile opens three
tabs together for eight rounds and brings each tab forward to check its
first SIMD frame. A network failure or a missing frame fails the test.

Restart the Python server after editing `serve.py`. The startup banner
should show HTTP/1.1 and backlog 64. Each page starts eleven workers.
If a worker fails before entering Rust, check the network log for failed
`thread.js` or `wasi.js` requests.

## Deployment

Without a port the script builds static files under
`target.noindex/foldlight-web`. Serve over HTTPS or localhost with
`application/wasm` for Wasm files. Both backends use shared Rust mailboxes and require these response headers.

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

## Compilation and execution

The native Foldlight example exports the existing scene using the RGBA8
packer, static plane materialization and runtime optimizer. The two target
emitters consume one linked program. Its layout records the canonical slot
of each game input and preserves captured defaults. Chrome compiles
the resulting SIMD128 module and WGSL shader on demand.

The browser runs the same `EngineTroupe`, `Simulation.then(Draw.on_some())`,
frame pacing, window keeper, green coordinator and renderer actor as the
desktop. The principal drives `WebOps` via `WebWaker` and browser callbacks.
It starts three dedicated WASI threads for the engine, coordinator host and
renderer. The renderer returns responses directly to the coordinator's
management lane. This avoids a synchronous setup handshake on the UI thread.

The driver grants one reusable Rust frame. For SIMD the renderer sends
disjoint row jobs through eight persistent stripe actors' SPSC inboxes.
Only the dedicated rendering threads rendezvous at the completion barrier.
The generated kernel imports the same shared memory as the Rust runtime.
The principal copies the completed pixels to Canvas 2D while it owns the
frame. For WebGPU the renderer returns bound arguments with the loan and
the principal submits the shader to the canvas. JavaScript worker messages
carry startup and lifecycle information and main-thread wakeups.

Both platforms use the same simulation. Once motion settles, the simulation
stops advancing time. A frame request with unchanged scene arguments returns
`None`, which the engine translates to `AppData::Skipped`. Both responses
return frame credit. A skip also completes the browser callback without a
canvas update. The browser stops scheduling animation callbacks at rest or
in a hidden tab. Input, renderer changes and visibility changes wake it.

The browser runs the desktop example’s Rust sound constructor. Binding
each kernel optimizes its graph and emits a four-lane SIMD program.
WebAssembly.compile runs during startup. The worklet links the results
in a function table before the first pull. The music uses the traditional
*Au clair de la lune* melody from Widor’s 1883 collection. The mixer receives the cycle length in seconds alongside the program.
On first input the browser opens Web Audio. The principal prepares the Rust audio scene at the context
sample rate and hands its target to one AudioWorkletProcessor. The processor
instantiates the same runtime with shared memory and a private linear stack.
It never starts WASI or enters the actor scheduler. Each pull calls the same
`AudioTarget::render` as the offline path. It drains the music and effect
windows’ SPSC queues and mixes active fields independently of display refresh.
The device and stack have page lifetime. The music continues independently
of animation. The mixer wraps at the exact sample count for the device rate.

The graphics compiler runs at build time. One fixed-resolution surface scales
with CSS. The emitters cover pointwise packed pixels with indexed tables,
eager selects and no general reduction loops. SIMD requires a width divisible
by four. Unsupported nodes and grid sizes fail explicitly.
