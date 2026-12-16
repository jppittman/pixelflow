# Product types in the kernel language

**Status** · Flat real records through CPU collapse are implemented locally.
The remaining sections describe the proposed extensions.

**Created:** 2026-12-15

**Verified against:** `beca6e3ea5bc746fd38696a2928d044f2902eb04`

**Let a kernel return a record. Place it once, choose it once, then ask for
as much of the result as the consumer needs.** A slider can return both the
distance to its track and the volume at the nearest point. Choosing the
nearer of two tracks then gives the volume of the track that won.

The language needs a product in the **range**. The implementation can
represent one by an ordered list of existing terms with a checked result
type. The first useful program ends in a single projection and can use
today's scalar pipeline. Asking for the whole record adds a contract for binding
and tabulating several results together. Sharing a traversal is a further
optimization.

This extends [DENOTATION](../DENOTATION.md), following
[the language plan](2026-09-25-the-language-is-kernel.md) §1.3 and D7.
The design test is [Every material has an origin](../graphics/2026-12-15-every-material-has-an-origin.md).

The [working slider](../../pixelflow-compiler/tests/slider.rs) exercises the
first two rows of [the acceptance tests](#6-what-would-prove-each-capability).
The host types are `RecordKernel<R>`, `RecordManifold<R>` and `RecordTable<R>`.
[Record projections](../../pixelflow-core/src/lattice/record.rs) share handles.
The [CPU implementation](../../pixelflow-core/src/lattice/manifold/record.rs)
names common decisions after placement, then binds each program through its
own link. A shared predicate that reads a surrounding fold index or is
reached by a symbolic derivative cannot remain a closed optimization unit.
The split refuses those cases. A single projection can still compile.
Both compiler sites retain ordered roots. The scalar ABI is unchanged.

For the implementation delta, start with the [inventory](#3-inventory-at-the-verified-revision),
then follow the [compiler](#4-from-syntax-to-a-set-of-roots) and
[collapse](#5-from-roots-to-collapse) changes.

## 1. What changes in the denotation

Today §1 allows products in the domain, §2 already treats uniforms as a
product, and §5 states tabulation for an arbitrary `a`. But the grammar
ends an arrow in a base sort and §6 describes only `L → Real`. Make the
range explicit.

```text
S ::= Real | Int | Mask
D ::= S | D × D | Lattice(w, h)
R ::= S | R × R
T ::= R | D → T
```

A record names the projections of a finite, nonempty product. A tuple
numbers them. Keep record identity, field names and nesting in the source
type. Use declaration order for leaves, recursively, even when the literal
lists fields in another order. A point of `R` describes what a sample
means. A value in a kernel body is still a field over its domain, including
when it is constant. This adds no host scalar observation, callback, array,
recursion or new binder.

For a fixed domain and fixed parameters the implementation follows from
one isomorphism.

```text
(D → A × B)  ≅  (D → A) × (D → B)

⟨a, b⟩(p)                 = (a(p), b(p))
π₁⟨a, b⟩ = a              π₂⟨a, b⟩ = b
⟨π₁ k, π₂ k⟩              = k
πᵢ(k.at(g))               = (πᵢ k).at(g)
πᵢ(select(m, a, b))       = select(m, πᵢ a, πᵢ b)
select(m, a, b).at(g)     = select(m.at(g), a.at(g), b.at(g))
```

The direction matters. Compose on the left, where the caller can be
ignorant of the fields. Lower on the right, where the compiler already
knows how to substitute coordinates and select a value. The last law
moves the mask too. In `select(m, a.at(g), b)` only `a` moves. The
background and mask still see the caller's coordinates.

Extend §§5–6 for a lattice `L`, one binding and one sampling map, writing
`tab_L` for compile followed by collapse and `F_L R` for the table.

```text
index(tab_L(k))             = k restricted to L
F_L(A × B)                  ≅ F_L A × F_L B
projectᵢ(tab_L(k))          = tab_L(πᵢ k)
index(projectᵢ(t))          = πᵢ(index(t))
```

The second isomorphism requires the **same lattice** on both sides.
This is why storage can be one plane per leaf. Projection before collapse
can save work. Projection afterwards can share the plane. Neither exposes
an intermediate write.

Keep §3's monoids and §4's mask semantics. A comparison can choose an
entire record. Arithmetic, derivatives and reductions still require the
appropriate leaf. `min(distance)` and `min(volume)` generally describe
different tracks. A reduction that carries the winning payload would need
an associative operation, an identity and a tie rule of its own.

## 2. The smallest example worth shipping

The [local slider test](../../pixelflow-compiler/tests/slider.rs) exercises
the projected entry with both macros. The final public `slider` entry
below illustrates the proposed next step.

```rust
kernel! {
    pub struct Contact {
        pub distance: f32,
        pub volume: f32,
    }

    fn track_at(x: f32, y: f32) -> Contact {
        let u = x.clamp(-1.0, 1.0);
        let dx = x - u;
        Contact {
            distance: (dx * dx + y * y).sqrt(),
            volume: (u + 1.0) * 0.5,
        }
    }

    fn nearer(a: Contact, b: Contact) -> Contact {
        if a.distance <= b.distance { a } else { b }
    }

    pub fn requested_volume() -> f32 {
        let track = track_at(X, Y);
        let upper = track.at(2.0 - X, Y - 1.0);
        let lower = track.at(X - 2.0, Y - 3.0);
        nearer(upper, lower).volume
    }

    pub fn slider() -> Contact { track_at(X, Y) }
}
```

Only the last entry needs a public product handle. Entries may also call
other entries in the same block. Private helpers take coordinates explicitly.

At `(1, 2)` both distances are 1. The upper track wins the tie and
requests 1. The lower track would request 0. Taking the minimum of each
field would return the wrong volume. Both placements preserve length.
With differing scales the caller must first express the distances in a
common metric. Precomposition alone never changes units.

Follow the demand backwards.

| Consumer | What survives |
| --- | --- |
| `track_at(X, Y).volume` | Clamp and affine map. No square root or dependency on `Y`. |
| `nearer(upper, lower).volume` | Both distances feed the comparison. Only volume needs an output plane. |
| `nearer(upper, lower)` | The same predicate chooses both outputs. The answer retains the winning distance. |

This is the difference between **an unused output** and **an unused
computation**. Only reachability from the requested roots can tell them
apart. To answer “how far?” the producer must also retain a meaningful
distance. A [bounded SDF](../../pixelflow-graphics/src/sdf.rs) that clips
far from the shape can answer a coverage question without preserving
the ordering of distant shapes.

### Putting the paint back

A material could return `{ color, accepts, contact }`. A surface should
be expressible schematically as

```rust
let placed = material.at(local_x, local_y);
if hit { placed } else { background }
```

A cover can return identical paint and `accepts = false`. Selecting it
must leave all pixels unchanged and suppress the press. Optimizing away
the color choice is valid. Erasing the choice for the whole result would
be a bug. Distance zero and volume zero are both legitimate values, so
neither encodes absence.

The guarantee holds at each whole-value application and selection. A
programmer can still explicitly construct a different record from separate
projections. The type alone cannot infer ownership from alpha. Mix
fractional coverage in color channels, choose a response by an explicit
policy, and keep a conservative glow or antialiasing guard separate from
that policy. A transparent foreground can pass through the background's
response by construction.

For input, pull the relevant projection through the pointer coordinate
fields and collapse over the active contacts, e.g. `Lattice::index(n)`.
Use the scene bindings for the frame the user saw. A pure application
update consumes the press and the resulting values. Capture and drag
history belong to that update. This requires no picking graph, screen-sized
ID image or host callback per shape. Leave the existing CPU
[`eval_at` convenience](../../pixelflow-core/src/lattice/backend/cpu.rs)
out of the product API.

## 3. Inventory at the verified revision

| Boundary | Already works | What needs to change |
| --- | --- | --- |
| [Syntax](../../pixelflow-compiler/src/parser/expr.rs) and [checking](../../pixelflow-compiler/src/sema/body.rs) | Named flat `f32` input records, aliases, helper arguments and named field reads. Tuple `let` destructures immediately. | Constructing a record, binding a computed record, choosing and returning one, projecting an expression. Tuple values and nested fields are also missing. |
| [Host emission](../../pixelflow-compiler/src/emit/host.rs) | A host twin for an input record, ordered uniforms and generated `Args` for eligible entries. Separate staged paths for library fields, words and kernel parameters. | A declared record as an entry result. Today [`field_result`](../../pixelflow-compiler/src/ast/def.rs) recognizes a capitalized name. Just lifting the semantic refusal would route `Contact` into the external field path and affect `Args`. |
| [Composition](../../pixelflow-core/src/kernel_fn.rs) and [lowering](../../pixelflow-compiler/src/lower/intent.md) | `KernelFn::at` precomposes for arbitrary Rust result `T` at construction. One walk runs at expansion or in generated code. Scalar `.at` and `If` exist. | A checked collection of results through that walk. [`Lowered`](../../pixelflow-compiler/src/lower/site.rs) carries one root. A kernel parameter returns `f32`. |
| [IR](../../pixelflow-ir/src/dag.rs) | `Rooted::entries()` keeps explicit ordered entries. [`layout_of` and `arena_of`](../../pixelflow-ir/src/expr.rs) take root slices. | [`Kernel`](../../pixelflow-ir/src/kernel.rs) and [`Term`](../../pixelflow-ir/src/term.rs) expose a single result. A product needs a checked correspondence between fields and entries, and a way to isolate the live subgraph. |
| [Search](../../pixelflow-search/src/runtime.rs) and [codegen](../../pixelflow-codegen/src/backend.rs) | Optimize one term, link named units, relink arguments and emit one root at a shape. | A whole result needs a plan for multiple observations. A single projected leaf already fits. |
| [Lattice](../../pixelflow-core/src/lattice/backend/mod.rs) | Backend-specific preparation for real fields and pixels. CPU has [row collapse](../../pixelflow-core/src/lattice/manifold.rs) including raw word stores. | Bind a collection of programs together, carry the output schema through collapse and return all requested planes as one value. |
| [Tabulation](../../pixelflow-core/src/lattice/mod.rs) | CPU `DiscreteManifold` owns one shared `f32` plane with identity, dimensions and a way back to a kernel. | Projection of a table and reapplication of a whole record. Mixed results also need typed storage and reads. |

### Two tempting shortcuts

**`OpKind::Tuple` exists.** The [IR](../../pixelflow-ir/src/kind.rs)
can represent a variable-arity node and the [typed arena proposal](2026-10-17-the-arena-is-typed.md)
reserves it for a root. But [`a_tuple_is_declined_by_every_vocabulary`](../../pixelflow-search/src/egraph/insert.rs)
and [the optimizer error tests](../../pixelflow-codegen/tests/optimization_errors.rs)
pin a real boundary. Keep that refusal. An ordered result list lets each
arithmetic term stay in the vocabulary. There is no need for tuple
rewrites, a fallback interpreter or a second graph of choices and warps.

**The graphics library already returns a rich value.**
[`Rgba`](../../pixelflow-graphics/src/scene3d.rs) owns a tree of choices.
Its [packer](../../pixelflow-graphics/src/render/packed.rs) folds a leaf
to a word before selecting. That saves three selects and preserves a
whole-material guard. Treating every capitalized type as a transparent
record would destroy this property. Conversely, external fields alone
provide no general projection, binding or tabulation contract.

## 4. From syntax to a set of roots

### Check once, lower through the existing walk

In [semantic analysis](../../pixelflow-compiler/src/sema/analyze.rs),
resolve a declared record by name before classifying an external field.
Use that decision for literal lifting, host emission and `Args` generation.
An eligible entry returning a record still has one `Args` for its inputs.
Give the AST record literals, tuple expressions and projection on arbitrary
expressions. Check the entire result before pruning, including dead fields.
Diagnose missing, repeated and unknown fields, recursive records, invalid
tuple indices, mismatched arms and unsupported leaf sorts at their source.
A record of two reals cannot be passed as another record by accident.

Generalize [the walk](../../pixelflow-compiler/src/lower/walk.rs) from one
site term to a checked result shape with a term per leaf. Keep the scalar
case cheap. Record input bindings and computed products use the same
projection operation. Construction puts handles in declaration order.
A `let` shares them, helper application substitutes them, and projection
takes the matching slice. `.at` calls the existing substitution with the
same simultaneous arguments on all roots, sharing a memo for common
subterms. `if` and `.select` zip equal shapes with one mask term.

Use this walk at both sites. Have [expansion](../../pixelflow-compiler/src/emit/arena.rs)
replay the union of reachable nodes once and [staged emission](../../pixelflow-compiler/src/emit/staged.rs)
build the same result when caller fields arrive. Keep the current macro
optimizer for a scalar entry, including one that projects a local record.
For a product entry deliberately defer optimization until demand is known.
Preserve `kernel_raw!` as the unoptimized comparison. Never catch an
optimizer refusal and silently use its input.

An entry taking `material: impl Fn(f32, f32) -> Contact` then admits its
argument's environment once and applies its roots together. Extend
[`admit` and `apply`](../../pixelflow-ir/src/kernel.rs) without relaxing
their restrictions on open fold indices and table arguments. Admitting
a captured table through that API will require carrying its declarations
and data through the same splice. Until then report the offending field.
The direct builder can still compose a captured discrete kernel.

### Keep genericity at the result boundary

Proposed public types, with `R` naming the **range**. The `Kernel<L>`
shorthand in §5 of DENOTATION uses `L` for the **domain**. Spell the
latter `L → R` when revising that section.

```text
Kernel<R>            checked result over existing terms
Manifold<R>          prepared demand at one extent
DiscreteManifold<R>  tabulated demand at that extent

compile  : Kernel<R> × Extent                → Manifold<R>
collapse : Manifold<R> × Inputs              → DiscreteManifold<R>
project  : Field<R, A> × Kernel<R>           → Kernel<A>
project  : Field<R, A> × DiscreteManifold<R> → DiscreteManifold<A>
```

For example, generate `Contact::VOLUME` as a typed selector so the host
can write `slider().project(Contact::VOLUME)`. Inside `kernel!` the same
projection is `track_at(X, Y).volume`. Keep the descriptor and its constructors
checked so a caller cannot label arbitrary roots as `Contact`. The host
record's `#[repr(C)]` layout for arguments says nothing about plane layout.

Here `Inputs` denotes a snapshot of the program's arguments. Bind through
the existing backend API. Choose the projection before `compile` to save
work or after `collapse` to reuse the table. A prepared manifold already
has its outputs fixed.

Only the result type varies in the two operations a surface needs.

```text
at     : Kernel<R> × CoordinateMap             → Kernel<R>
select : Kernel<Mask> × Kernel<R> × Kernel<R> → Kernel<R>
```

A Rust surface helper can be generic in `R` using just these operations.
In `kernel!` a helper can name a concrete record and never inspect it.
Writing one polymorphic helper inside the language would additionally
require type variables. The slider needs no such language extension.

Start with additive typed handles over the existing storage. The present
unparameterized `Kernel` can also represent a mask or the contents of
`Bits`. Giving every existing call a default result of `f32` would be
unsound. Keep existing scalar entry signatures and provide a checked
bridge for each supported sort. Erase field names to positions at the
boundary. No arithmetic trait, e-class, register or instruction needs a
Rust type parameter for every possible record.

### Preserve order and sharing

Carry the result shape and ordered root handles over one shared term
environment. Follow [composition by handle](2026-12-14-composition-shares.md).
A projection selects handles without walking the graph. When demanded,
lay out just the union reachable from those entries, retaining their
order and multiplicity. Reuse the existing single-root view for one
leaf. A named product can initially name each projected term separately
through `by_ref`. Under a warp, link through names before substitution,
avoid capturing fold indices and keep derivatives symbolic.

```text
result      (d, d * d, d)
entries     [r0, r1, r0]        r0 = d, r1 = mul(r0, r0)
project .2  [r0]
```

`Dag::roots()` would lose both occurrences of `d` because it has a
parent. `Rooted::entry()` requires exactly one entry. Use `entries()`.
Also, passing one ID to `arena_of` alone does not prune the graph. It
walks the supplied DAG. Slice before conversion and relink the live slots.

## 5. From roots to collapse

### Compile a demand

Projection fixes the requested outputs before specialization. Asking for
the whole record requests every leaf. A tuple or smaller record of
projections requests a subset. Do not generate all possible subsets.

For the first CPU implementation, prepare one existing scalar program per
distinct demanded root at the same extent. This preserves SIMD, existing
search, code generation and the [stripe ABI](../../pixelflow-codegen/src/emit/intent.md).
It can recompute shared geometry once per program. Repeated references to
the same root with the same bindings can share a result plane.

Two obligations survive splitting.

1. **One argument snapshot.** Preserve the public declaration order, even
   for unused uniforms. Merge by identity and compute the map from that
   order to each program's live slots once. [`UniformBlock`](../../pixelflow-core/src/lattice/uniform.rs)
   checks its own link by pointer identity. Bind each program through its
   own link from one immutable snapshot, including captured and supplied
   discrete arguments. Validate every live input and extent before running.
2. **One decision per sample.** Splitting must preserve the winning arm.
   Independent extractions can round a shared comparison differently near
   a boundary. For a predicate shared by several outputs, require the
   same lowered predicate and inputs under the backend's arithmetic rules.
   Where that cannot be established, keep the choice together in a joint
   schedule or reject that split with a diagnostic. A tolerance on floats
   cannot excuse a different target. Test ties and adjacent floats.

The [JIT cache](../../pixelflow-codegen/src/jit_cache.rs) shares code
across instances by canonical structure and shape. Two equal programs
reading different uniforms may share code and still produce different
planes. Keep the binding maps with the instance. For a joint program add
ordered roots, sorts, aliasing of slots across roots, sampling convention
and destination layout to the key. Unused fields and parameter values
should never force recompilation of a projection.

### Tabulate, then use the result again

Extend [`LatticeBackend`](../../pixelflow-core/src/lattice/backend/mod.rs)
at the point of demand. A prepared product owns the shape, links and
programs. A collapse uses one region for every output. On the
[CPU](../../pixelflow-core/src/lattice/backend/cpu.rs) allocate checked
plane sizes, run whole stripes into private storage and publish one typed
table only after every plane succeeds. Preserve the empty-bake behavior.
Report the field path, backend and underlying error on failure. Never
return a partial record or fill a failed field with zero.

The index lattice samples `(i, j)`. A pixel observation composes
`(i + ½, j + ½)` exactly once. A packed word in a record does not, by
itself, request pixel centers. To sample interaction at the same points
as a frame, choose the same map for both demands.

Projecting a completed result shares its storage and `BufferIdentity`.
Reapplying the whole table brings its leaves back as discrete kernels
over the same extent. For a continuous caller, lift the same integer
address through each plane. Today's `DiscreteManifold::kernel()` already
implements a floor-and-clamp lift for nonempty real planes. Preserve its
empty-input refusal. Bilinear filtering is an explicit observation on
suitable continuous channels. Never interpolate a target, mask or packed
word. Apply the same restriction to [automatic materialization](../../pixelflow-core/src/lattice/materialize.rs).

### Mixed leaves and library types

| Leaf | Language meaning | Storage and reapplication |
| --- | --- | --- |
| `f32` | Real | Existing real plane and real read. |
| `u32` | Word operations supported by the language | Preserve all 32 bits in a word plane and a typed word read. |
| `bool` | Mask | Store canonical all-zero or all-one lanes. Read back as masks, independent of Rust `bool` layout. |

The existing [word entry](../../pixelflow-compiler/tests/word_entry.rs)
builds `Bits`, and `collapse_int_rows` can store bits. Neither proves the
sort of a captured plane. [`BufferDecl`](../../pixelflow-ir/src/arena.rs),
its data, linking, loads and cache signatures must agree on that sort.
Coordinate this with [the typed arena](2026-10-17-the-arena-is-typed.md)
and [JP-95](https://linear.app/jppittman/issue/JP-95/enforce-operand-and-result-types-throughout-the-arena-and-e-graph).
Real-only products can proceed independently. Keep `usize` counts under
their existing binding rules.

For an opaque library field inside a product, require the library to
supply whole-value selection, precomposition and a way to expose the
requested terminal representation. For `Rgba`, warp the choice masks
**and** channels. `map_channels` alone leaves the masks in the old frame.
Use `Rgba::select` for a choice, `mix` for fractional coverage, and
`Pixel::packed_shifts` and `render::packed` at the display boundary.
A packed observation is one word and one `If` per surviving choice.
A composable color table needs its full channels to round-trip. Packing
is lossy and cannot implement that law. Keep the representation and
literal conversions in the library. Reject unsupported observations by
name until the library supplies them.

### Other backends and the cost of fusion

[Metal](../../pixelflow-codegen/src/metal/mod.rs) has a real index program,
an immutable completed real plane and packed pixel destinations. Extend
device storage and binding lifetimes for several planes, including indexed
words. Keep the results resident through projection and reuse.
[Web export](../../pixelflow-codegen/src/web/mod.rs) currently targets
packed pixels in Wasm and WGSL. The [linked row path](../../pixelflow-core/src/lattice/backend/wasm.rs)
serves real samples. Each needs an explicit layout for the product demands
it supports. Expose unsupported combinations at preparation. No implicit
CPU execution or device readback.

Measure the split implementation before making fusion the default.
A fused CPU path can first re-intern selected scalar terms with common
bindings and then schedule their union. Joint extraction can follow if
independent optimization loses too much sharing. Generalize
[traversal](../../pixelflow-codegen/src/program/lattice.rs) and
[scheduling](../../pixelflow-codegen/src/program/lower.rs) to a list of
live output values. Compute variance per node and
[arm ownership](../../pixelflow-codegen/src/program/ownership.rs) over
**all** readers. A value needed unconditionally by a second result
cannot be hidden inside the first result's guarded arm.

Give each destination a validated pointer, pitch and sort. Check lengths,
overflow, non-overlap and tail stores before publishing. Keep the existing
single-output ABI for a single projection. Compare compilation time, shared
work, spills, bytes written and collapse time on the slider, an expensive
shared intersection and independent fields. Fusion can save a traversal
and still lose to register pressure.

## 6. What would prove each capability

The rows below are ordered by dependency. The first can ship without
a new runtime API. The second is the first complete round trip.

| Capability | Acceptance test |
| --- | --- |
| Local real records through a scalar entry | Run `requested_volume` through both macros. Compare against hand-written scalar `at` and `select`, including the tie. For `track_at(X, Y).volume` verify the emitted computation has no distance work. Replace only the [parser](../../pixelflow-compiler/src/tests/parser.rs) and [semantic](../../pixelflow-compiler/src/tests/sema.rs) refusals that become valid. Keep negative tests for invalid fields, types and arms. |
| Public real record and CPU table | On a `5 × 1` index lattice, `slider().at(2 - X, 0)` gives distances `[1, 0, 0, 0, 1]` and volumes `[1, 1, 0.5, 0, 0]`. Project before and after collapse, reapply the table and repeat. Check shared and distinct uniforms, rebinding, repeated roots, reordered literals, missing inputs, empty extents, stripes and SIMD tails. |
| Nested records, tuples and product-valued kernel arguments | Exercise `(d, d*d, d)`, a field selected out of a nested call, a warped reference, a fold index and a derivative under a warp. Compare staged and expanded programs. Preserve [capture avoidance](../../pixelflow-compiler/tests/at_is_contramap.rs), [chain rule](../../pixelflow-compiler/tests/derivative_under_warp.rs) and [parameter refusals](../../pixelflow-compiler/tests/kernel_typed_parameters.rs). |
| Mixed results and a placed material | Round-trip high-bit words and canonical masks exactly. With an identical-color cover, compare pixels and press eligibility before and after moving the whole scene. Check both byte orders, coverage edges, glow, all-true, all-false and mixed SIMD batches. Retain the packed single-choice test and [library field conversions](../../pixelflow-compiler/tests/library_field.rs). |
| Backend parity and joint schedules | Compare each supported backend with explicit scalar projections and the whole table at identical sample points. Verify a failure names the field. Check guards with an unconditional second reader. Measure split versus fused work and keep projection costs independent of unused siblings. |

On acceptance, amend DENOTATION §§1–2 and §§4–6 with the grammar,
projection laws and typed tabulation. Record the result contracts in the
compiler, IR, codegen and lattice module guides as each becomes available.
The decision to make now is whether **one function returning a product**
is the way to express a surface. The number of loops used to observe it
can stay a backend decision.
