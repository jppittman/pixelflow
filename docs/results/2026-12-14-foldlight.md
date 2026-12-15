# Foldlight on Apple M2 Max

Measured December 14, 2026 with Rust 1.100.0, Cargo release profile and 12 CPU workers. These are local measurements of the [SDF lighting version](../../pixelflow-runtime/examples/foldlight/art.rs) of Foldlight, including the fluttering scarf in the moon shadow. The working tree included changes beyond commit `a4677e92`.

## Render times

Each cell gives the **median / p95 in milliseconds** over 900 frames. Each run used the same game trace for CPU and Metal. GPU execution is part of Metal wall time.

| Drawable | Run | CPU wall | Metal wall | GPU execution |
|---|---|---:|---:|---:|
| 960 × 540 | 1 | 1.080 / 1.249 | 0.335 / 0.585 | 0.150 / 0.269 |
| 960 × 540 | 2 | 1.038 / 1.302 | 0.376 / 0.996 | 0.163 / 0.342 |
| 1920 × 1080 | 1 | 3.658 / 3.993 | 0.418 / 0.957 | 0.242 / 0.594 |
| 1920 × 1080 | 2 | 3.706 / 4.319 | 0.528 / 1.193 | 0.313 / 0.742 |

The [benchmark](../../pixelflow-runtime/examples/foldlight/bench.rs) renders to platform frame memory without presenting. It warms each backend for 30 frames, then repeats a 300-frame trace three times. The trace resets the game in each room, changes the bend and requests hops. CPU runs first, then Metal. The machine was also in use for development.

CPU wall time includes binding the game state and completing the frame. Metal wall time includes binding, submission and waiting for completion. GPU execution uses command-buffer timestamps. The timings exclude window presentation, vsync, audio and the simulation step. They do not measure displayed FPS, input latency or energy use.

## Startup

At 1080p the shared field took 1.16 s and 1.15 s to construct in the two runs. CPU compilation took 196 and 198 ms. Metal compilation and table setup took 157 ms in both. The first renders took 62 and 65 ms on CPU and 7.1 and 2.3 ms on Metal. The medians above describe steady state. No caches were explicitly purged.

## Reproduce

On a Metal-capable Mac running macOS 14 or newer, run this from the repository root.

```sh
cargo test --locked --release -p pixelflow-runtime --features metal --example foldlight foldlight_backend_bench -- --ignored --nocapture
```

The harness checks CPU and Metal output at six points per resolution outside the timed loops. It compares each visible color channel with a tolerance of one byte value. Both runs passed. To include the additional surface, gameplay, lighting and scaling tests, run the full example suite.

```sh
cargo test --locked --release -p pixelflow-runtime --features metal --example foldlight -- --include-ignored --nocapture --test-threads=1
```

For a CPU-only check on macOS or Linux, run `cargo test --locked --release -p pixelflow-runtime --example foldlight`. This checks behavior without measuring the two backends.
