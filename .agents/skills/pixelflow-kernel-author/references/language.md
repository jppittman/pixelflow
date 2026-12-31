# `kernel!` Language Reference

Verified against `pixelflow-frontend` (`pixelflow/src/frontend/parser/`, `pixelflow/src/frontend/sema/`, `pixelflow/src/frontend/ast/name.rs`),
which the `pixelflow-compiler` proc-macro crate delegates to, and `pixelflow-ir`
(`pixelflow/src/ir/kind.rs`).

## Two Forms

### 1. Items Block (Preferred)

```rust
use pixelflow_compiler::kernel;

kernel! {
    pub const TAU: f32 = 6.2831855;
    const SAMPLES: usize = 8;

    pub struct Box2 { pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32 }

    fn inside(b: Box2, x: f32, y: f32) -> bool {
        (x >= b.x0) & (x <= b.x1) & (y >= b.y0) & (y <= b.y1)
    }

    pub fn filled(b: Box2, gain: f32) -> f32 {
        if inside(b, X, Y) { gain } else { 0.0 }
    }
}
```

| Item | Visibility | Meaning | Host Emission |
|---|---|---|---|
| `struct P(f32 in lo..=hi);`, `struct H(f32);` | `pub` or private | Number type: a distinct `f32`, with or without a range (keeps doc comments only; no derives) | A struct that is always in range: `P::of`, `P::try_from`, `P::clamp`, `.get()` |
| `struct R { field: f32, ... }` | `pub` or private | Flat record of `f32` or number-type fields (keeps attributes except `repr`/`cfg`) | `#[repr(C)] struct R` (+ uppercase field selectors `R::FIELD` if returned by a `pub fn`) |
| `const C: f32 = cexpr;` | `pub` or private | Compile-time constant (`+ - * /`, unary `-`, `usize_const as f32`) | `pub const C: f32` if `pub` |
| `const N: usize = iexpr;` | `pub` or private | Compile-time count (`+ - * /`, checked integer ops) | `pub const N: usize` if `pub` |
| `fn helper(...) -> T` | private | Helper function, inlined (β-reduced) at each call; **cannot read `X`/`Y`** | None (internal to block) |
| `pub fn entry(...) -> T` | any `VIS` (`pub`, `pub(crate)`, `pub(super)`) | Entry point; **may read `X`/`Y`** | Host function + `<Entry>Args` struct (when eligible) |

- Entries in the same block may call other entries (acyclic DAG). An inner entry
  call binds expressions and declares **no** extra uniforms; only the outer
  signature declares host uniforms. A subsequent `.at(...)` remaps the entire
  result, including arguments passed to the inner entry.
- `kernel_raw!` has the exact same syntax as `kernel!` but passes `Identity` as
  the macro-time optimizer (useful only for benchmarking exact unoptimized forms
  or debugging). Prefer `kernel!` for production kernels.

### 2. Closure Form (Small Expressions Only)

```rust
let ramp = kernel!(|| X + Y);                              // -> Kernel
let disc = kernel!(|r: f32| (X * X + Y * Y).sqrt() - r);   // -> impl Fn(f32) -> Kernel
let unit = disc(1.0);                                      // -> Kernel
```

- Zero parameters evaluates to a `Kernel` directly.
- `N` parameters evaluates to a closure returning `Kernel`; every parameter is a
  uniform, rebound positionally via `block.set_declared([...])`.
- Closures **cannot** take `impl Fn(f32, f32) -> f32` kernel parameters or
  `usize` count parameters, and generate no `Args` struct.

---

## Types

| Type | Meaning | Allowed In |
|---|---|---|
| `f32` | Continuous real scalar field | Params, locals, records, returns |
| `bool` | Lane mask (all-ones / all-zeros; **not** a number) | Helper params, locals, helper **and entry** returns (`pub fn inside() -> bool` gives the host a mask `Kernel`: pass it to `select` only, never to arithmetic. It is a bit pattern, not `0.0`/`1.0`, and the host does not yet refuse the misuse), `if`/`.select` conditions |
| `u32` | 32-bit lane word (exact 32-bit literals, shifts, bitwise ops) | Word entry (`pub fn Pack(...) -> u32`) helpers/bodies |
| `usize` | Count: fold index, `usize` const, or entry count param (`pub fn f(n: usize)`) | Range bounds, `i as f32` cast only (no `usize` arithmetic on variables) |
| Number type | Block-declared `struct P(f32 in lo..=hi);`. Reads as `f32`; made from one by `P::clamp(e)`, or `H(e)` when it has no range. Literals and `f32` consts are checked at expansion | Params, locals, records, returns |
| `Record` | Block-declared `struct` of `f32` or number-type fields | Entry/helper params, locals, returns (`RecordKernel<R>`), `.at`, `if`/`.select`, `.field` |
| `impl Fn(f32, f32) -> f32` | Higher-order kernel parameter passed by host (`impl Into<Kernel>`): another kernel, a table, or a `Uniform`'s `.kernel()` | Params of helpers and of entries returning `f32`, a record or `bool` (refused on an entry returning a library field: use `f32` there); applied as `k(u, v)` or forwarded to a helper |
| `LibraryField` | Imported PascalCase Rust type (`Rgba`, `Surface`, etc.) | Entry/helper params, locals, returns; literals lift via `From<u32>`/`From<f32>`; requires `.select` and `.at`. Those two and literals are **all** the block can do with one: no channel access, no `mix`/`tint`, no constructor. Blend on the host |

---

## Coordinates, Operators & Methods

### Built-in Coordinates (Entries Only)
- `X` — column / horizontal coordinate (or elapsed time in seconds for audio).
- `Y` — row / vertical coordinate (`0.0` for 1-D index lattices and audio).
- `Z` and `W` are **retired** and refused by name; pass time, depth, or other
  per-frame scalars as `f32` uniform parameters instead.

### Operators
- **Arithmetic (`f32`):** `+`, `-`, `*`, `/`, unary `-`.
- **Comparisons (`f32 × f32 -> bool`):** `<`, `<=`, `>`, `>=`, `==`, `!=`.
- **Mask / Word Bitwise (`bool × bool -> bool`, `u32 × u32 -> u32`):** `&`, `|`.
- **Word Shift (`u32 << lit -> u32`):** `<<` with an integer literal in `0..32`.
- **Cast (`usize -> f32`):** `name as f32` (for fold index, `usize` const, or
  entry `usize` count param).
- **Not supported:** `%`, `!`, `&&`, `||`, `^`, `>>` (in surface DSL), `+=`,
  compound assignment.
  - Instead of `x % m`, write `x - (x / m).floor() * m` (or `(x / m).fract() * m`).
  - Instead of `!cond`, invert the comparison (`a >= b` instead of `!(a < b)`).
  - Instead of `&&` / `||`, write `&` / `|` on `bool` masks.

### Complete Method Table

Every method advertised by `pixelflow-compiler`:

| Category | Method | Arity (excluding receiver) | Notes |
|---|---|---|---|
| **Unary Math** | `.neg()` | 0 | Same as `-x` |
| | `.abs()` | 0 | |
| | `.sqrt()` | 0 | |
| | `.rsqrt()` | 0 | `1 / sqrt(x)`: a square root and a division on x86-64 and Wasm, an estimate with one refinement step on NEON (never constant-folded) |
| | `.recip()` | 0 | `1 / x`: a hardware division on x86-64 and Wasm, an estimate with one refinement step on NEON (never constant-folded) |
| | `.floor()`, `.ceil()`, `.round()` | 0 | `round` is nearest, ties to even, on every target (see numeric contract) |
| | `.fract()` | 0 | Library composition: `x - x.floor()` |
| **Trig** | `.sin()`, `.cos()`, `.tan()` | 0 | Defined for `\|x\| < 2²⁰`; NaN outside |
| | `.asin()`, `.acos()`, `.atan()` | 0 | `asin`/`acos` guard `\|x\| <= 1` (NaN outside) |
| | `.atan2(x)` | 1 | `y.atan2(x)` |
| **Exp / Log** | `.exp()`, `.exp2()` | 0 | Saturate past ±126 exponents |
| | `.ln()`, `.log2()`, `.log10()` | 0 | |
| | `.pow(e)` / `.powf(e)` | 1 | Both spellings accepted |
| **Binary / Ternary** | `.min(b)`, `.max(b)` | 1 | Hardware min/max (NaN behavior target-specific) |
| | `.hypot(b)` | 1 | Library composition: `(a * a + b * b).sqrt()` |
| | `.clamp(lo, hi)` | 2 | Library composition: `x.max(lo).min(hi)` |
| | `.mul_add(b, c)` | 2 | Single-rounding FMA `a * b + c` (the e-graph also fuses `a * b + c`) |
| **Comparison** | `.lt(b)`, `.le(b)`, `.gt(b)`, `.ge(b)`, `.eq(b)`, `.ne(b)` | 1 | Same as `<`, `<=`, `>`, `>=`, `==`, `!=` (yield `bool`) |
| **Choice** | `if m { a } else { b }` | — | Preferred spelling; `else` is mandatory; supports `else if` |
| | `m.select(a, b)` | 2 | Same IR node as `if` (`m` must be `bool`; works on `f32`, `bool`, records, library fields) |
| **Contramap** | `expr.at(u, v)` | 2 | Simultaneous substitution `X := u, Y := v` on `f32`, `bool`, records, or library fields |
| **Word Pack** | `.trunc_to_int()` | 0 | `f32 -> u32` signed truncation (`cvttps2dq` / `fcvtzs`) |
| **Identity** | `.clone()` | 0 | No-op identity |

### Lexical Placement: `with`

```rust
kernel! {
    pub fn ring(r: f32) -> f32 { X.hypot(Y) - r }

    pub fn two_rings(cx: f32, cy: f32) -> f32 {
        let fade = X / 320.0;                 // screen X: bound outside the block
        let a = with (X - cx, Y - cy) {       // inside: X, Y are the local frame
            ring(20.0)                        // an entry called here sees the new X, Y
        };
        let b = with (X + cx, Y - cy) { ring(12.0) };
        fade * a.min(b)
    }
}
```

- `with (u, v) { body }` is an expression. Inside `body`, `X` and `Y` read as
  `u` and `v`, and so does every `pub fn` entry called there. `u` and `v` are
  written in the enclosing frame. `with rec { .. }` takes a two-`f32` record.
- It is lexical: a `let` bound outside the block keeps its outer meaning when
  named inside. So does a **parameter**: an `Rgba` parameter named inside
  `with` is not moved; place it with `.at(u, v)`. A kernel (`impl Fn`)
  parameter is applied where you say, so `f(X, Y)` inside the block reads it
  at the block's coordinates.
- `.at(u, v)` is the other tool: it substitutes into the whole expression it
  is called on, outer `let`s included. Use `with` to draw a local-frame piece
  inside a screen-frame entry; use `.at` to move a finished value.
- Legal in `pub fn` entries and closures, in any expression position,
  including a fold body (each index gets its own frame). Not legal in private
  `fn` helpers, which have no `X`/`Y`.
- `DX`/`DY` inside `with` differentiate with respect to screen `X`/`Y`.

### Derivative Projections

```rust
kernel! {
    pub fn aa_disk(r: f32) -> f32 {
        let d = X.hypot(Y) - r;
        let grad = DX(d).hypot(DY(d)).max(1e-6);
        (0.5 - d / grad).clamp(0.0, 1.0)
    }
}
```

- `V(e)` (value identity), `DX(e)`, `DY(e)`, `DXX(e)`, `DXY(e)`, `DYY(e)`.
- Never shadow `V`, `DX`, `DY`, `DXX`, `DXY`, or `DYY` with a variable or function
  name.
- Symbolic derivatives survive `.at(...)` composition so the chain rule holds
  automatically (`DX(X * X).at(2.0 * X, Y)` evaluates to `8 * X`, not `4 * X`).
- Differentiating a discrete kernel (table) is refused at compile time.

---

## Bounded Folds (The Only Iteration)

Six exact spellings over a half-open range `(lo..hi)`:

```rust
(0..N).map(|i| expr).sum()                                  // Σ (identity 0.0); optional .sum::<f32>()
(0..N).map(|i| expr).product()                              // Π (identity 1.0); optional .product::<f32>()
(0..N).map(|i| expr).fold(f32::INFINITY, f32::min)          // min (identity +∞)
(0..N).map(|i| expr).fold(f32::NEG_INFINITY, f32::max)      // max (identity −∞)
(0..N).any(|i| mask_expr)                                   // ∃ (identity false; literal bounds only)
(0..N).all(|i| mask_expr)                                   // ∀ (identity true; literal bounds only)
```

Rules:
- Half-open `lo..hi` only (`lo..=hi` and open ranges are refused).
- Closure must be plain `|i| body` (no type annotations, `move`, return type, or
  patterns).
- `lo` and `hi` are either compile-time `usize` expressions (literals, `usize`
  consts, `+ - * /`) or an entry's **unchanged** `n: usize` parameter (`0..n`).
  - No bound arithmetic on runtime counts yet (`0..n + 1` is refused).
  - No bound may read `X`, `Y`, or an enclosing fold's index (user folds are
    rectangular).
  - `any` and `all` require compile-time bounds (value bounds are refused for
    mask monoids).
  - Counts must satisfy `<= 16_777_216` (`2²⁴`, exact `f32` integer limit).
- Access the binder in the body via `i as f32`.

---

## Records, Word Entries & Library Fields

### Number Types (`struct P(f32 in lo..=hi);`)
```rust
kernel! {
    pub struct Pulse(f32 in 1.0..=2.0);
    pub struct Height(f32);

    pub fn body(pulse: Pulse, height: Height) -> f32 {
        let calmer = Pulse::clamp(pulse * 0.5); // arithmetic gives an f32
        X * calmer + height
    }
}
let kernel = body(Pulse::of(1.5), Height::of(0.0));
```
- Give one to every host argument with a meaning or a range: two of them
  cannot be swapped, and an out-of-range value is refused where it is made.
- Use `Pulse::try_from(v)` for a value found at run time and `Pulse::clamp(v)`
  only where the nearest is what you want.
- Both ends are written and inside. A type belongs to its `kernel!` block.

### Flat Real Records (`struct`)
```rust
kernel! {
    pub struct Contact { pub distance: f32, pub volume: f32 }

    fn track_at(x: f32, y: f32) -> Contact {
        let u = x.clamp(-1.0, 1.0);
        Contact { distance: (x - u).hypot(y), volume: (u + 1.0) * 0.5 }
    }

    pub fn slider() -> Contact { track_at(X, Y) }
}
```
- Returning `Contact` from a `pub fn` gives the host a `RecordKernel<Contact>`
  and generates typed field selectors `Contact::DISTANCE`, `Contact::VOLUME`.
- `.at(u, v)` precomposes every field simultaneously; `if` / `.select` picks
  every field with one shared mask.
- Projecting before compilation (`slider().project(Contact::VOLUME)`) drops
  unused fields' computation completely.

### Word Entries (`-> u32`)
```rust
kernel! {
    fn byte(v: f32) -> u32 { (v * 255.0).clamp(0.0, 255.0).trunc_to_int() }

    pub fn PackRgba(r: f32, g: f32, b: f32, a: f32) -> u32 {
        byte(r) | (byte(g) << 8) | (byte(b) << 16) | (byte(a) << 24)
    }
}
```
- A PascalCase `pub fn Name(...) -> u32` emits a unit struct `Name` with
  `Name.at(r, g, b, a) -> Bits` and `Name.kernel() -> KernelFn`.
- Hex/integer literals in `u32` positions preserve all 32 bits exactly.

### Library Fields (`Rgba`, `ui::Surface`, Custom Types)
```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::scene3d::Rgba as Color;

kernel! {
    pub fn horizon(split: f32) -> Color {
        if Y < split { 0x1a1446 } else { 0xffb86c }
    }
}
```
- Import the PascalCase type in scope before `kernel!`.
- Literals lift via `From<u32>` / `From<f32>` on the target type (`Rgba`:
  `<= 0xffffff` is opaque RGB; `> 0xffffff` is `0xRRGGBBAA` — watch leading
  zeros, e.g. use `Rgba::rgb(0x0000ff)` or `Rgba::from_rgba_bytes(0x0000ffff)`).
- Choices call `.select(&mask, &other)` and placements call `.at(&x, &y)` on the
  library type, moving both paint and masks/replies together.

**Field functions.** An entry that returns a library field is a field function,
and its parameters differ from a scalar entry's:

```rust
kernel! {
    pub fn progress(u: f32, current: f32, fill: Rgba, track: Rgba) -> Rgba {
        (u <= current).select(fill, track)
    }
}
// Host: every `f32` parameter takes a field (`impl Into<Kernel>`).
let bar = progress(Kernel::x(), level.kernel(), 0x40c0ff, 0x202020);
```

- Its `f32` parameters are **fields**, not uniforms: pass a number, a kernel,
  or a `Uniform`'s `.kernel()`. It mints no uniform slots and has no `Args`.
- Its other parameters are library fields. `impl Fn`, records and `usize` are
  refused (`field functions accept scalar and library fields`).
- This is how a per-frame value reaches a colour scene; see
  [recipes.md](./recipes.md) recipe 1.

### Higher-Order Kernel Parameters (`impl Fn(f32, f32) -> f32`)
```rust
kernel! {
    pub fn blur3(f: impl Fn(f32, f32) -> f32) -> f32 {
        (0..3).map(|i| f(X + (i as f32) - 1.0, Y)).sum::<f32>() / 3.0
    }
}
```
- Host passes `&Kernel` or any `impl Into<Kernel>` (including `f32` literals!).
- Inside the block, `f` can only be applied `f(u, v)` or forwarded once per
  control path to a helper's kernel parameter (cannot be `let`-bound, returned,
  or stored in a record). Applying it inside a fold body, as above, is fine;
  forwarding it to a helper from inside a fold body is not.
- A block cannot call an entry of another block or of a library
  (`lighting::radial_falloff()` inside `kernel!` is refused). Build that
  kernel on the host and pass it in as an `impl Fn` parameter.
- The passed `Kernel` must be closed (no free fold index) and cannot read a
  discrete table through this interface.

---

## Binding Times & `<Entry>Args`

- Every `f32`, record, and `usize` parameter of a `pub fn` entry **that returns
  `f32`, a record or `bool`** becomes a
  **uniform** in declaration order (record fields expanded in struct declaration
  order). Even unread parameters keep their declared slot position.
- Calling `entry(defaults...)` returns a `Kernel` whose uniforms default to
  those values, and generates `struct <UpperCamelCaseEntry>Args` with
  `write_into(&mut block) -> Result<(), WrongArguments>`. A block of any
  other entry's program is refused: by the count, or by the parameter that
  is not its own. So is a NaN or an infinity, by name; the call itself
  panics on one.
- Entries taking `impl Fn(...)` parameters do **not** generate an `Args` struct
  (their uniform list concatenates the entry's own uniforms followed by each
  kernel argument's uniforms in parameter order).
- `Args` and a block exist on the scalar path (`Lattice::compile`) and on
  the packed compiles. `write_into` refuses a block whose program declares
  any uniform other than the entry's own. `SceneLattice::compile_scene` binds by `Uniform`
  handle instead and cannot see an entry's own uniforms: one left unlisted
  keeps its default on every frame, silently. For a colour scene pass host
  `Uniform`s in as `impl Fn` or field-function parameters.

---

## Common Compile-Time Refusals (What `kernel!` Rejects)

- **No collections:** `[T; N]`, `&[T]`, `[a, b]`, `v[i]`, `.iter()`,
  `.into_iter()`, `.map`/`.any`/`.all` on anything except a range.
- **No mutable or unbounded control flow:** `let mut`, `while`, `loop`, `for`,
  `return`, assignment, recursion, `if` without `else`, `if let`.
- **No non-trivial `let` patterns:** Only `let a = e;` and flat tuple destructuring
  `let (a, b) = (e1, e2);` (no `_`, `..`, nested tuples, or struct patterns).
- **No `X`/`Y` in private helpers**, no `Z`/`W` anywhere, no generics on items,
  no paths from outside the block (other than `f32::INFINITY`, `f32::NEG_INFINITY`,
  `f32::min`, `f32::max` in `.fold`), no unexact large integer literals in `f32`
  positions (write `16777217.0` instead of `16777217`).
- **Nesting depth cap:** Chained expressions past depth `1024` are refused; bind
  intermediate terms with `let` or factor into private helpers.
