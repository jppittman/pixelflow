# Foldlight Metal selector comparison

On an Apple M2 Max, the shared shader selector cut fresh 1080p setup by 65% and median synchronous frame time by 19%. The generated Metal source shrank from 977,268 to 88,102 bytes. The shared schedule places a computation used in multiple arms in a common enclosing scope. The old emitter cloned its scope for each arm and could emit the same computation repeatedly.

These are local release measurements from December 15, 2026, using Rust 1.100.0. Both versions used the same Foldlight scene, optimizer, tile planner, device bridge and working tree based on `09602bb7c`. The baseline used that revision's recursive Metal emitter. The candidate used the [shared scalar selector](../../pixelflow-codegen/src/shader.rs). The paired timing harness was a local experiment.

## Frame time

Each cell is the median of four run medians / median of four run p95s, in milliseconds. Each backend rendered 30 warmup frames and 900 measured frames per run. Both rendered the same state into separate platform surfaces. The order reversed every frame. Both resolutions passed comparisons at every 50th trace position within one byte per channel.

| Drawable | Emitter | Metal wall (ms) | GPU execution (ms) |
|---|---|---:|---:|
| 960 × 540 | Recursive | 0.534 / 0.763 | 0.334 / 0.491 |
| 960 × 540 | Shared | 0.394 / 0.631 | 0.204 / 0.259 |
| 1920 × 1080 | Recursive | 0.937 / 1.142 | 0.733 / 0.875 |
| 1920 × 1080 | Shared | 0.761 / 0.880 | 0.571 / 0.606 |

Wall time includes binding the game state, submission and the wait for completion. GPU execution uses command-buffer timestamps and is included in wall time. The benchmark excludes simulation, audio, presentation and vsync. GPU clocks varied between processes, so the comparison uses paired samples rather than historical frame times.

## Compilation

Times are medians of three measurements in milliseconds. Each fresh pair got a distinct extra bounds check against an X coordinate outside the drawable. Each pair then repeated the same source in reverse order. This exercises previously unseen source and immediate reuse without clearing system caches. The recursive emitter ran first for each fresh pair.

| Drawable | Emitter | Source bytes¹ | Metal bridge, fresh | Total setup, fresh | Total setup, repeat |
|---|---|---:|---:|---:|---:|
| 960 × 540 | Recursive | 975,710 | 533.1 | 639.4 | 108.3 |
| 960 × 540 | Shared | 87,854 | 123.1 | 205.3 | 81.2 |
| 1920 × 1080 | Recursive | 977,268 | 530.9 | 672.4 | 141.2 |
| 1920 × 1080 | Shared | 88,102 | 123.4 | 238.4 | 114.2 |

¹ Measured before adding the temporary bounds check.

Total setup times the Metal call to `compile_scene`, including optimization and table setup. The bridge column measures the nested call to `pf_compile`, including device and queue creation, library compilation and pipeline creation. Neither includes constructing the game field or drawing a frame. At 1080p, median time inside the emitter excluding the bridge fell from 28.7 to 3.0 ms.

## Running the standard benchmark

The [checked-in benchmark](../../pixelflow-runtime/examples/foldlight/bench.rs) measures one emitter per checkout. Run it on a Mac with a physical Metal device and repeat to see the effect of cached compilation.

```sh
cargo test --release -p pixelflow-runtime --features metal --example foldlight foldlight_backend_bench -- --ignored --nocapture
```

The standard run reports total setup, first dispatch, wall time and GPU execution. It also checks the CPU and Metal outputs. The separate bridge timer, fresh-source variants and paired dispatch loop above were confined to the experiment.
