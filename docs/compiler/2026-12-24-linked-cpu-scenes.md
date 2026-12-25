# Linked CPU scenes and resize

[Compiler paths](../COMPILER_PATHS.md) · [Graphics](../../pixelflow-graphics/src/render/intent.md) · [Lattice](../../pixelflow-core/src/lattice/intent.md) · [Code generation](../../pixelflow-codegen/intent.md)

For a fixed scene, target, set of immutable inputs and finite set of
extents, the build can own all search and emission. Resize selects a
schedule and allocates fresh state. Binding supplies actual frame
arguments. A linked scene contains no rendered frames.

## Build

1. Create one [Archive](../../pixelflow-core/src/lattice/manifold/archive.rs)
   per family. For each supported extent, construct the authored scene
   and call the usual [CPU compiler](../../pixelflow-graphics/src/render/contract.rs)
   with the target policy, sampling contract and horizon.
2. Keep the bytes from `scene.archive(&mut archive)` alongside that
   extent. Both the general and any guarded variant survive. The format
   currently requires finite argument declarations with defaults.
3. Call `archive.finish()` once. Link the immutable tables as data and
   place each numbered code entry in executable text using the same
   [static text facility](../../pixelflow-codegen/src/emit/executable/unix.rs)
   as the target loader. Preserve the build's
   [host slot](../../pixelflow-codegen/src/aot.rs). Equality of complete
   byte strings permits storage sharing after selection. It conveys no
   equivalence between layouts or permission to exchange entry shapes.
4. Generate the call to
   [SceneLibrary::link](../../pixelflow-graphics/src/render/contract/archive.rs).
   Supply the extent records, shared table bytes and a resolver for the
   original entry indices and table counts. The resolver uses
   `aot::resident` on the matching static text. This unsafe boundary is
   for trusted, same-build output only. The CPU slot, packing convention,
   ABI, scene, immutable inputs and model must match the build. Never
   load executable images from user data.

## Resize and execute

Use `library.schedule([w, h])` before replacing the current program. An
unprepared size returns an error. A scene that computes scale from Rust
integers can have different constants and even different structure at the
next extent. The shape alone cannot retarget that code.

The program has fresh buffer identities, cache validity and argument
slots. Its projected demand windows and gates come from the build. Only
immutable tables and executable text can be shared across the family.
A missing worker shape in a linked plan is an error. Test with changing
bindings, returning to the first size and checking both output hashes
and compiler activity.

## Exact band coverage

An entry for height eight cannot legally be called for four rows. The
[CPU driver](../../pixelflow-codegen/src/pipeline.rs) can instead select
one scalar expression in the complete band's cost context and lower it
twice. The tail is another traversal of that field with the same width,
inputs and target. Selection for the dominant shape is a policy choice.
Independent extraction at the tail could prefer a different expression.

[FrameImages](../../pixelflow-codegen/src/jit_cache/images.rs) offers
installed code before requesting either fresh build. Only the first
fresh build can supply the pointwise witness. It lives for that pair
of requests. Both emissions relink to the original declarations and
schedule for the exact submitted extents. A derivative traversal product
or a shape-specific accumulator may require independent decisions.
Product-eligible reductions and arbitrary scheduling, focus or binding
callbacks take the independent path. An immutable local checkpoint
uses an explicit deterministic focus contract. Neither case publishes
a borrowed selection as the standalone tail in the global cache.

If the tail divides the normal band, a single short entry can cover the
frame. Otherwise keep both. When a pixel tile wins it owns its traversal.
[The same decision evaluator](../../pixelflow-search/src/egraph/decision/image.rs)
scores both legal alternatives using the named row `bands.cover` with
two fixed-point coefficients.

| Column | Measurement | Default |
| --- | --- | ---: |
| `calls` | Worker calls for the entire frame, including the tail | 1 |
| `bytes` | Distinct native instruction bytes added beyond the common tail | 0 |

For 540 rows with complete bands of height eight, the two scores are
`68 × calls + additional_text_bytes × bytes` and `135 × calls`.
Prefer the smaller cover on a tie. The byte cost measures executable
payload. It excludes page padding, captures, pixel planes, and any
possible deduplication against unrelated programs elsewhere in a
binary. Both entries are emitted for this comparison. Only the chosen
cover enters the scene manifest. Image admission, cache validation and
plane placement keep their existing prices.

Use `model.reweighted` for named updates. For example, the following
model exchanges 4096 executable bytes for one invocation per frame.

```rust
let model = model.reweighted([
    (("bands.cover", "calls"), 4096),
    (("bands.cover", "bytes"), 1),
])?;
```

The local checkpoint scope is `band`. A version 2 policy includes the
new row. A version 1 checkpoint retains its original 94 rows in order
and uses the defaults for the new comparison. Missing or shifted
labels in either schema are errors. A trained row can later override
the initial time preference using the same scheduler and observer.
