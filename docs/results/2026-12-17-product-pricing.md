# Ordered product costs, December 17, 2026

## Question

How do device launch and compilation costs affect the order of a finite
product? The benchmark builds a strict comparison of the reduction index
with X, an indexed table load and a sum. Each run checks every result against
an independent sum of small integers. The same [product laws](../../pixelflow-search/src/egraph/traversal/products.rs)
and [lattice dependencies](../../pixelflow-core/src/lattice/quotient.rs)
apply to every emitter.

## Price and scope

A price is relative to one term of direct evaluation. A factor charges for
a residual fold and, if a quotient remains, a group fold. The model includes
a fixed launch cost, a penalty for idle lanes and the cost of each visit.
First use includes compilation. A prepared product explicitly requests a staged
plan and omits setup. The one-shot path also offers direct evaluation.
The values are heuristic priors from a single Apple Silicon host. A different
target can supply a different objective to `Lattice::price_product`.

## Native and Wasm SIMD

Use `cargo run --release -p pixelflow-core --example whole_demand -- auto 44100`
and repeat with `direct`. The [choices example](../../pixelflow-core/examples/choices.rs)
reports preparation and repeated execution separately. For Wasm, build the
examples for `wasm32-wasip1-threads` and run them using the [WASI runner](../../pixelflow-core/tests/wasi-runner.mjs).

```sh
cargo build --locked -p pixelflow-core --release --target wasm32-wasip1-threads --example whole_demand
node pixelflow-core/tests/wasi-runner.mjs target.noindex/wasm32-wasip1-threads/release/examples/whole_demand.wasm -- auto 44100
```

Median elapsed milliseconds on first use, including compilation. Native uses
five process pairs and Wasm uses three. The Wasm emitter pays more per term
relative to its setup, so it can profit from sharing at a smaller width.

| Points | Native direct | Native automatic | Wasm direct | Wasm automatic |
|---:|---:|---:|---:|---:|
| 8,192 | 22.33 | 22.39 | 77.1 | 79.0 |
| 16,384 | 86.64 | 86.83 | 264.4 | 115.3 |
| 32,769 | 345.01 | 83.16 | 1,014.6 | 135.5 |
| 44,100 | 624.44 | 83.83 | 1,825.1 | 136.4 |
| 65,536 | 573.10 | 80.05 | 4,015.7 | 128.9 |

A nearest table indexed by the binder can feed both consumers directly.
The first partial group still selects the unit beyond the source extent.
In five pairs of the choices example against e0890be, native prepared
execution at 65,537 points went from 195 to 163 microseconds. At 262,144
it went from 579 to 398 microseconds.

## Metal

Run `cargo test -p pixelflow-core --features metal --release --lib -- metal_product_costs --ignored --nocapture`
on macOS. These medians of seven synchronous pulls per method exclude
compilation. Both sides use the Metal device. Times include dispatch and
completion, with no intermediate copy to the host.

| Points | Selected factors | Direct ms | Staged ms |
|---:|:---|---:|---:|
| 8,192 | 64 × 128 | 1.337 | 0.540 |
| 32,769 | 99 × 331 | 4.501 | 0.574 |
| 44,100 | 126 × 350 | 5.412 | 0.588 |
| 65,536 | 128 × 512 | 11.175 | 0.626 |
| 131,072 | 128 × 1024 | 39.803 | 0.621 |
| 262,144 | 128 × 2048 | 150.761 | 0.732 |

These timings include the removal of a redundant input plane for an
already indexed table. Pipeline creation can dominate a single demand.
The one-shot Metal policy retains direct execution for small shapes.
Prepared plans reuse programs and bindings and publish a distinct immutable
buffer on each pull. A warm Metal library cache can change setup costs.
