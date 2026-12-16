# PixelFlow Compiler

`kernel!` lets you write a field as a Rust-like expression. It produces
code that builds a [PixelFlow kernel](../pixelflow-core/README.md).
The lattice chooses the execution backend when you compile or bake the field.

Use both `pixelflow-compiler` and `pixelflow-core` as dependencies. In a
sibling crate in this workspace, add these entries to `Cargo.toml`.

```toml
[dependencies]
pixelflow-compiler = { path = "../pixelflow-compiler" }
pixelflow-core = { path = "../pixelflow-core" }
```

## Start with an expression

`X` and `Y` are the current sample coordinates. A closure with no parameters
produces a `Kernel` directly. A parameterized closure builds one when called.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::Lattice;

fn main() {
    let ramp = kernel!(|| X + Y);
    let step = kernel!(|threshold: f32| if X < threshold { 0.0 } else { 1.0 });
    let image = step(2.0).at(&ramp, 0.0);
    let pixels = Lattice::frame(3, 2).bake(&image);
    assert_eq!(pixels.buffer(), &[0., 0., 1., 0., 1., 1.]);
}
```

The call to `.at` replaces the step's first coordinate with the ramp.
No intermediate image is needed.

## Change arguments between frames

In an item block, `pub fn` defines an entry and a private `fn` defines
a helper. Only entries read `X` and `Y` directly. Helpers receive their
coordinates as arguments. A scalar entry like `band` generates a host
function returning a `Kernel` and a `BandArgs` record for rebinding.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::Lattice;

kernel! {
    const HALF_WIDTH: f32 = 1.0;

    fn inside(x: f32, center: f32) -> bool {
        (x - center).abs() < HALF_WIDTH
    }

    pub fn band(center: f32) -> f32 {
        if inside(X, center) { 1.0 } else { 0.0 }
    }
}

fn main() {
    let grid = Lattice::frame(4, 1);
    let program = grid.compile(&band(0.0));
    let mut block = program.block();
    BandArgs { center: 2.0 }.write_into(&mut block).expect("band arguments");
    let bound = program.with_uniforms(&block);
    assert_eq!(grid.collapse(&bound).buffer(), &[0., 0., 1., 0.]);
}
```

`HALF_WIDTH` is a program constant. The initial center is a uniform default.
For scalar and record entries, each `f32` parameter takes one slot and a record takes
one slot per field. The closure form uses `block.set_declared([...])` for
positional binding. See [binding tests](tests/binding_times.rs).

## Compose entries inside one block

An entry can call another entry in the same `kernel!` block. The inner
call binds its arguments to fields in the caller. Only the outer signature
declares host uniforms. A later `.at` remaps the complete result, including
any coordinate dependence of those arguments. Each entry can still be
called from Rust on its own. Calls are acyclic. A count argument must be
known or an unchanged count parameter, just like a fold bound.

Library fields can implement `at(&self, x: &Kernel, y: &Kernel) -> Self`
alongside `select`. The macro supplies the coordinate expressions and any
captured tables. The library moves the entire value, including its masks.
See [the captured-table test](tests/library_field.rs).

## Place a record, choose it, then request one field or the whole table

A helper can build and return a record of `f32` fields. Here each slider
runs from −1 to 1 in its own coordinates. The upper slider runs backwards.
The two distances decide which volume to return.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

kernel! {
    pub struct Contact { pub distance: f32, pub volume: f32 }

    fn track_at(x: f32, y: f32) -> Contact {
        let u = x.clamp(-1.0, 1.0);
        let dx = x - u;
        Contact {
            distance: (dx * dx + y * y).sqrt(),
            volume: (u + 1.0) * 0.5,
        }
    }

    fn nearer(a: Contact, b: Contact) -> Contact {
        (a.distance <= b.distance).select(a, b)
    }

    pub fn slider() -> Contact { track_at(X, Y) }

    pub fn requested_volume() -> f32 {
        let track = slider();
        let upper = track.at(2.0 - X, Y - 1.0);
        let lower = track.at(X - 2.0, Y - 3.0);
        nearer(upper, lower).volume
    }
}

fn main() {
    let line = Lattice::index(5);
    let track = slider().at(Kernel::constant(2.).sub(&Kernel::x()), 0.);
    let volume = line.bake(&track.project(Contact::VOLUME));
    assert_eq!(volume.buffer(), &[1., 1., 0.5, 0., 0.]);

    let program = line.compile(&track);
    let table = line.collapse(&program);
    assert_eq!(table.project(Contact::DISTANCE).buffer(), &[1., 0., 0., 0., 1.]);
    let again = line.bake(&table.kernel());
    assert_eq!(again.project(Contact::VOLUME).buffer(), volume.buffer());

    let grid = Lattice::frame(5, 5);
    let volumes = grid.bake(&requested_volume());
    // At Y = 2 the tracks tie. The upper one wins.
    assert_eq!(&volumes.buffer()[10..15], &[1., 1., 0.5, 0., 0.]);
}
```

`.at` substitutes the same coordinates into every field. `if` and `.select`
choose two records of the same type with one mask. A public entry returning
`Contact` gives the host a `RecordKernel<Contact>`. The macro also generates
typed selectors from the uppercase field names. Projecting before compilation
gives a `Kernel` and drops the other fields' work. Projecting a `RecordTable`
shares the selected `DiscreteManifold`'s storage.

Whole records currently use the CPU. `line.bake(&track)` compiles and collapses
one scalar program per distinct root. A `RecordManifold` accepts one uniform
block and one set of discrete inputs for all its programs. Shared comparisons
are named after placement so the optimizer sees the same test for every
field. A shared test that reads an enclosing fold index or sits under a
symbolic derivative cannot be split. Single-field projections still work.
The [slider tests](tests/slider.rs) cover both macros and rebinding.
For input, `a_pointer_batch_samples_the_placed_slider_without_a_frame`
uses a lattice with one index per pointer. It supplies the coordinates via
`DiscreteParam`, moves the track with a uniform, and reuses the program.
Projecting volume alone drops the dependency on pointer heights.

## Pass fields and fold over samples

An item can accept another field via `impl Fn(f32, f32) -> f32`. Pass
a kernel or a scalar that lifts to a constant kernel. The argument must
have no free fold indices and cannot read a table through this interface.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::Lattice;

kernel! {
    pub fn sum_three(f: impl Fn(f32, f32) -> f32) -> f32 {
        (0..3).map(|i| f(X + (i as f32), Y)).sum::<f32>()
    }
}

fn main() {
    let line = Lattice::index(3);
    let ramp = kernel!(|| X);
    assert_eq!(line.bake(&sum_three(&ramp)).buffer(), &[3., 6., 9.]);
    assert_eq!(line.bake(&sum_three(0.5)).buffer(), &[1.5; 3]);
}
```

The fold visits a finite range. Its body can read sample coordinates.
Bounds can be constants or an entry's `usize` count, independent of the
pixel. Other supported reductions include products, minima, maxima,
`any` and `all`. See [fold examples](tests/fold_is_kernel_over.rs).

## Words and library fields

- A [word entry](tests/word_entry.rs) returning `u32` accepts varying fields
  via `.at(...)` and returns `Bits`. For example, the graphics library's
  [`ColorCube`](../pixelflow-graphics/src/render/packed.rs) packs four
  scalar fields into a word. Byte order belongs to the library.
- A [library field](tests/library_field.rs) defines the meaning of literals
  with `From<u32>` or `From<f32>`, and implements `select` for choices.
  The expected type determines how a literal lifts into the field.

## Optimization and tests

The macro checks names and types before lowering to the expression graph.
`kernel!` can optimize scalar templates during expansion. Composition with
field arguments is staged until the host supplies them. Symbolic derivatives
stay available for coordinate substitution. `kernel_raw!` skips the macro's
e-graph pass. Both macros still use [runtime optimization](../pixelflow-search/README.md)
when a lattice requests code. For floating-point operations such as division,
compare results with a tolerance appropriate to the application.

```bash
cargo test -p pixelflow-compiler
```

See the [macro reference](src/lib.rs) for syntax and the
[language design](../docs/language/2026-09-25-the-language-is-kernel.md)
for the rationale.

[Apache License 2.0](../LICENSE.md)
