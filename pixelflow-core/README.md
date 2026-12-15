# PixelFlow Core

A `Kernel` describes a function. A `Lattice` says how many samples to take
and which backend to use. Compose fields first, then sample the result.

## Building a kernel

This example uses [`kernel!`](../pixelflow-compiler/README.md) to describe a
circle and the Rust API to turn its signed distance into fractional coverage.
The result contains one `f32` per pixel, in row order.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

fn main() {
    let circle = kernel!(|cx: f32, cy: f32, radius: f32| {
        let dx = X - cx;
        let dy = Y - cy;
        (dx * dx + dy * dy).sqrt() - radius
    });

    let distance = circle(32.0, 32.0, 20.0);
    let coverage = Kernel::constant(0.5)
        .sub(&distance)
        .clamp(&Kernel::constant(0.0), &Kernel::constant(1.0));

    let pixels = Lattice::frame(64, 64).bake_pixels(&coverage);
    assert_eq!(pixels.buffer().len(), 64 * 64);
    assert_eq!(pixels.buffer()[0], 0.0);
    assert_eq!(pixels.buffer()[32 * 64 + 32], 1.0);
}
```

The three parameters are uniforms. Calling `circle` sets their defaults.
You can change them on a compiled program [without rebuilding the field](../pixelflow-compiler/README.md#change-arguments-between-frames).
If you prefer to build the whole expression in Rust, start with
`Kernel::x()`, `Kernel::y()` and `Kernel::constant(value)`.

## Lattices and materialization

A lattice has two axes and an extent `[width, height]`. Coordinate changes
belong to the field. For example, `field.at(Kernel::y(), Kernel::x())`
swaps the arguments.
The result of sampling a CPU lattice is a `DiscreteManifold`. Its
`.kernel()` method lets another field read those stored samples.

```rust
use pixelflow_core::{Kernel, Lattice};

fn main() {
    let x = Kernel::x();
    let y = Kernel::y();
    let ramp = x.add(&y.mul(&Kernel::constant(10.0)));
    let grid = Lattice::frame(3, 2);
    let table = grid.bake(&ramp);
    assert_eq!(table.buffer(), &[0., 1., 2., 10., 11., 12.]);

    let transposed = table.kernel().at(y, x);
    let result = Lattice::frame(2, 3).bake(&transposed);
    assert_eq!(result.buffer(), &[0., 10., 1., 11., 2., 12.]);
}
```

| Operation | Samples |
|---|---|
| `grid.bake(&field)` | Integer indices starting at `(0, 0)` |
| `grid.bake_pixels(&field)` | Pixel centers starting at `(0.5, 0.5)` |
| `Lattice::index(n).bake(&field)` | A single row of `n` samples at `Y = 0` |
| `Lattice::scanline(&field, width, y)` | A single row at integer index `y` |
| `Lattice::eval_at(&field, x, y)` | One sample at arbitrary real coordinates |

For four-tap interpolation, use `table.bilinear().kernel()`. For a function
of several fields, [`KernelFn`](src/kernel_fn.rs) accepts an array of
arguments at construction time. Four color channels can all vary over the
same two screen coordinates.

### Compile once and bind inputs

On CPU, `grid.compile(&field)` returns a `Manifold` specialized to the extent.
`program.bind(&[])` uses any data already carried by the kernel.
A table built with `DiscreteManifold::kernel_for` only declares its storage.
Pass the matching buffer identities and data to `bind` in that case.
Missing inputs and compilation failures panic on the CPU path.

`grid.collapse(&bound)` samples the bound program at integer indices.
For changing parameters, reuse a `UniformBlock` from `program.block()` and
apply it with `bound.with_uniforms(&block)`. See the
[manifold API](src/lattice/manifold.rs) for row regions and output strides.

### Choose a backend

The default CPU JIT targets x86-64 and AArch64. It handles SIMD width,
loop placement and register allocation. The crate uses `#![no_std]` with
`alloc`, but the native compiler dependencies require `std`.

On macOS with the `metal` feature, `grid.on(pixelflow_core::Metal)` selects
the GPU. Its `bake` returns a `Result` containing a shared Metal plane.
Handle compilation and dispatch errors explicitly. See
[the backend interface](src/lattice/backend/mod.rs).

On Wasm, `Lattice`, `IndexRange` and `LatticeBackend` are available without
the native compiler. A `lattice::LinkedLine` executes an already linked
row entry point. The caller supplies its arguments and origin slot.

For packed output use [PixelFlow Graphics](../pixelflow-graphics/README.md).
It handles channel order, composition and pixel storage. Both CPU and Metal
can request [alternative pixel traversals](../pixelflow-search/README.md#pixel-traversal)
when compiling packed fields.

## More operations

- [Kernel composition](../pixelflow-ir/src/kernel.rs) includes comparisons,
  `select`, symbolic derivatives, bounded reductions and `Bits` for word operations.
- [Midpoint quadrature](src/quadrature.rs) uses finite sums to approximate
  integrals and pixel averages. The caller chooses the sample count.
- [Static field discovery](src/lattice/materialize.rs) identifies work that
  a scene can bake once and reuse across frames.

## Test

```bash
cargo test -p pixelflow-core
```

## License

[Apache License 2.0](../LICENSE.md)
