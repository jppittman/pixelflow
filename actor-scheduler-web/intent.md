# Browser actor dispatch

**Is.** The bridge between a browser event loop and Rust actors. Rust owns the scheduler, the mailboxes
and the actors. The adapter builds independently of PixelFlow's native JIT.

## Owns

[runShared](shared.js) hosts a stable Rust `wasm32-wasip1-threads` reactor.
Serve the document and worker scripts over HTTPS or localhost with
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`. The test server sets both.

1. The window instantiates the module with a shared WebAssembly.Memory and
   calls `_initialize` once. Each Rust thread spawn sends the compiled module,
   shared memory and thread startup arguments to a dedicated worker.
2. The [worker](thread.js) instantiates the same module against that memory
   and calls `wasi_thread_start`. The Rust and WASI runtimes handle stack,
   thread-local storage and the Rust closure that owns the worker endpoints.
3. The generated `Troupe::launch(WebWorkers)` starts one thread per non-main
   actor. Each runs the usual blocking scheduler. Its doorbell parks and
   unparks the worker. Main-thread handlers must remain nonblocking.
4. The [probe](examples/shared/mod.rs) circulates four boxed buffers through three
   bounded SPSC data lanes. Rotate checks the request and rotates each word.
   Add verifies and advances it. Main checks order, values and allocation
   identity for 1,024 replies.
5. Actors keep only their outgoing edge. Closing the main sender lets Rotate
   drain and exit, then Add, then the main receiver. The browser waits for
   every worker exit. A worker error or cancellation terminates the group.
   Browser messages carry startup, wake, error and exit notifications.

The main instance owns all worker launches. Nested spawning is unsupported. [The WASI imports](wasi.js)
cover this probe, including diagnostics. A worker can yield briefly on a
private atomic word during allocator contention. The browser main thread
refuses blocking yields. Both workers exercise this import at startup.
The [Foldlight host](../pixelflow-runtime/examples/foldlight/web/README.md)
links a generated SIMD module to the reactor heap and supplies principal-only
display callbacks. The WASI monotonic clock uses a shared time origin across
workers. Unexpected calls to display callbacks from workers fail immediately.

## Never
Never wait on the browser principal or transport actor payloads through JS.

## Contract

Keep one `Arc<WebWaker>` per receiving scheduler. Construct it with
`WebWaker::new(address)`, pass a clone to the scheduler and call
`waker.dispatch` from the exported `dispatch() -> bool`. Sender and receiver
share the pending bit. Consuming it before the drain allows a handler to
request another turn. Return false on shutdown or final disconnection.

[startActor](callback.js) accepts a compiled module, imports and optional
`{address, peers}`. The peers Map owns one MessagePort per remote address.
It queues an initial task and coalesces local callbacks. Await `finished`
for completion or dispatch errors. The [callback probe](examples/callback/mod.rs)
also exercises this path with independent single-threaded Wasm instances.

## Enforced by

From the repository root with Node 22+ and Chrome, run the following.
Set CHROME to the browser executable if needed.

```sh
rustup target add wasm32-unknown-unknown wasm32-wasip1-threads
cargo build --locked --release --target wasm32-unknown-unknown -p actor-scheduler-web --example callback
cargo build --locked --release --target wasm32-wasip1-threads -p actor-scheduler-web --example shared
node actor-scheduler-web/tests/run.mjs target.noindex/wasm32-unknown-unknown/release/examples/callback.wasm target.noindex/wasm32-wasip1-threads/release/examples/shared.wasm
```

The headless check runs 64 cycles. For the [live demo](http://127.0.0.1:8769/),
use the command below. Pause stops new cycles. Ctrl+C stops the local server.

```sh
node actor-scheduler-web/tests/run.mjs --serve target.noindex/wasm32-unknown-unknown/release/examples/callback.wasm target.noindex/wasm32-wasip1-threads/release/examples/shared.wasm
```

## Behind
Each dedicated actor consumes a browser worker.
## Decided in
[Runtime architecture](../docs/MASTER_PLAN.md).
