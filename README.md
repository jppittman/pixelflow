# PixelFlow

PixelFlow is an experimental Rust language and runtime for **procedural graphics and sound**. Write a function of position to draw a frame, or a function of time to generate a sound. The same `kernel!` language describes both. Graphics run on a CPU SIMD JIT or Metal on macOS. Audio runs on the CPU at the output device’s sample rate.

[![Foldlight, a cat in a red scarf hopping between floating islands under a glowing moon](docs/images/foldlight.png)](pixelflow-runtime/examples/foldlight/art.rs)

**[Foldlight](pixelflow-runtime/examples/foldlight.rs)** is a playable puzzle about bending space. The same signed distance fields that draw the cat also cast its shadow. Each jump triggers a [160 ms sound effect](pixelflow-runtime/examples/foldlight/sound.rs) written in the shader language. [Core Term](core-term/) uses the same compiler to render a terminal.

## Play Foldlight

Use stable Rust 1.100 or newer. The CPU renderer requires [AVX2 and FMA on x86-64 or NEON on AArch64](pixelflow-codegen/src/isa/mod.rs). For desktop windows, use macOS 14+ with the Xcode command line tools, or Linux with an X11 display. On Debian or Ubuntu install `build-essential pkg-config libx11-dev libxext-dev libasound2-dev` first. You can omit `libasound2-dev` for a silent build.

```sh
git clone https://github.com/jppittman/pixelflow.git
cd pixelflow
cargo run --release -p pixelflow-runtime --example foldlight --features audio
```

Tap **A/D** to hop. When the next island is out of reach, try **W/S** to bend the world. **Space** flattens it and **R** restarts the room. Toggle lighting with **L** and contact occlusion with **O**.

| To run Foldlight with… | Use these flags |
|---|---|
| CPU graphics and sound | `--features audio` |
| Metal graphics and sound on macOS | `--features metal,audio` |
| CPU graphics without an audio device | Omit `--features audio` |
| Metal graphics without an audio device | `--features metal` |
| Browser with WASM SIMD or WebGPU | [Web build](pixelflow-runtime/examples/foldlight/web/README.md) |

## How a jump makes a sound

In [the artwork](pixelflow-runtime/examples/foldlight/art.rs), `X` and `Y` are coordinates. In [the jump effect](pixelflow-runtime/examples/foldlight/sound.rs), `X` is elapsed time in seconds. A rising pitch, a brief puff and a decaying envelope produce the whole sound.

The game calls `cue.play()?` when a hop succeeds. The [audio target](pixelflow-runtime/src/audio.rs) evaluates the active part of the field as the device requests samples. If the display skips a frame, the sound keeps its own time. The same target can [render offline](pixelflow-runtime/README.md#audio).

## How a pixel finds its color

A `Kernel` is a function you can transform before you ask for any samples. This example describes a disk, moves a second copy two units to the right, then samples their union. Negative values are inside.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

fn main() {
    let disk = kernel!(|| (X * X + Y * Y).sqrt() - 1.0);
    let shifted = disk.at(Kernel::x().sub(&Kernel::constant(2.0)), Kernel::y());
    let pair = disk.min(&shifted);

    let samples = Lattice::frame(4, 1).bake(&pair);
    assert_eq!(samples.buffer(), &[-1.0, 0.0, -1.0, 0.0]);
}
```

`.at()` changes where a field is sampled. `.bake()` evaluates it over the lattice and keeps the results. For a runnable example without a window, try `cargo run --release -p pixelflow-core --example lattice_eval`.

In [Foldlight’s artwork](pixelflow-runtime/examples/foldlight/art.rs), a moon ray maps a point on the ground back into the cat’s local coordinates. The [lighting code](pixelflow-graphics/src/lighting.rs) samples the silhouette there, so the scarf moves in the shadow as it flutters. The cat is a flat cutout. Nearby surfaces also use a distance-based approximation of ambient occlusion.

## What the compiler decides

The language restricts loops to bounded reductions and keeps output samples independent. The compiler can explore equivalent expressions in an e-graph, then choose one for the requested grid. A value that depends only on a row can move outside the CPU pixel loop. A field that stays fixed across frames may be worth baking.

The terminal gives a concrete example. At a 10×16 cell size, the compiler can prove that many pixels read the same cell attributes. The CPU can load those attributes once per cell. Metal can give one thread several vertical pixels. The [measurement notes](docs/MASTER_PLAN.md#metal-schedule-measurements) explain how the backends choose and check these schedules.

## Explore the project

| I want to… | Start here |
|---|---|
| Write a shader | [Language and macros](pixelflow-compiler/README.md) · [Kernels and lattices](pixelflow-core/README.md) |
| Draw shapes, light a scene or render text | [Graphics](pixelflow-graphics/README.md) · [Chrome sphere](pixelflow-runtime/examples/chrome_sphere.rs) |
| Handle input, frames and sound | [Runtime](pixelflow-runtime/README.md) · [Actor scheduler](actor-scheduler/README.md) |
| Understand optimization | [Search](pixelflow-search/README.md) · [IR](pixelflow-ir/src/) · [Code generation](pixelflow-codegen/src/) |
| Reproduce timings | [Foldlight benchmark](docs/results/2026-12-14-foldlight.md) · [Terminal benchmark](core-term/src/terminal_app/tile_bench.rs) |
| Follow the research | [Compiler and runtime map](docs/MASTER_PLAN.md) · [Design records](docs/README.md) · [Training tools](pixelflow-pipeline/) |

## Develop

Run `cargo run --release -p core-term` for the terminal. On macOS use `cargo bundle-run` to build and launch its app bundle. [Git LFS](.gitattributes) manages the larger assets and research data.

```sh
cargo build --workspace
cargo test -p pixelflow-core   # while iterating: the crate you are changing
cargo test --workspace         # once, before pushing
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

Enable the repository's native git hooks (which run staged-aware formatting and fast static checks on commit while preserving Git LFS hooks) or run the local guardrails manually:

```sh
bash scripts/setup-git-hooks.sh
bash scripts/check-pre-commit.sh        # check staged changes (index snapshot)
bash scripts/check-pre-commit.sh --all  # run all fast checks on the working tree
```

The APIs are evolving. Reports with a small reproducer, OS, CPU or GPU, build profile and frame dimensions are especially useful. See the [repository guidelines](AGENTS.md), [style guide](docs/process/STYLE.md) and [which tests run where](docs/process/TESTING.md).

[Apache License 2.0](LICENSE.md)
