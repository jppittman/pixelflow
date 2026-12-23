# Schedule parameters · compile once, reschedule on resize

| Status | Created | Verified against |
|---|---|---|
| Plan of record | 2026-12-23 | [`1cd26bc0426328ebcf8bbc23c43600ddb5ef9c39`](https://github.com/jppittman/pixelflow/tree/1cd26bc0426328ebcf8bbc23c43600ddb5ef9c39) |

Compile the available implementations ahead of time. At setup or resize,
choose a schedule for the actual extent and loop counts. Keep that plan
fixed while rendering frames. A frame can supply new argument values
without running the scheduler, the e-graph or a code generator.

A loop in a kernel may take its bounds from a constant or from a value
fixed for the life of the plan. We call the latter a **schedule parameter**
in the compiler. The distinction is part of the language. The spelling
below is a proposal. [Migration](#migration) describes the current API.

## Write a function that returns a function

Choose how many terms to sum. The result is a brush whose gain you can
change as often as you like.

$$
  \operatorname{shade}(n)(g) = g \sum_{i=0}^{n-1} f(X,i) + Y
$$

One possible [`kernel!`](2026-09-25-the-language-is-kernel.md) spelling is

```text
fn shade(n: Count)(gain: Real) -> Real {
    gain * (0..n).map(|i| f(X, i)).sum() + Y
}
```

The caller can reuse the first application.

```text
let brush  = shade(3)
let dim    = brush(0.8)
let bright = brush(1.2)
```

`shade(3)` fixes the three terms. `dim` and `bright` are fields over the
same lattice, with the same sum. Either can be sampled at any point.
The caller can keep `brush` and supply a fresh gain each frame. A resize
can reuse that same brush on a newly scheduled lattice. Application is
pure. It describes a field. Preparing the field for a particular lattice
is a separate step.

In this proposal the **outer** argument group of a two-group entry
chooses a member of a family. The **inner** group supplies arguments to
that member. A single group keeps its ordinary per-call meaning. `X`
and `Y` come from the lattice, and `i` from the sum. The types that
appear in the signature describe numbers. The grouping says when those
numbers may change.

An entry with only an outer argument can write `pattern(n: Count)()`.
A literal inside the body needs no argument. In particular, `0` in
`0..n` is known at build time.

This distinction still matters when both arguments are counts.
`take(n: Count)(k: Count)` can sum over `0..n` and compare `i < k` in
the body. Writing `0..k` instead must report that `k` arrives too late
and point to its declaration. Moving `k` to the outer group is an
explicit change to the caller's contract. A compiler must never infer
that change from a use in a range.

### After desugaring

The compiler records when each argument is bound while the two groups
are still visible. In the lowered expression, even the literal zero has
a binding stage.

```text
0      : Static<Count>
n      : ScheduleParam<Count>
gain   : Uniform<Real>
X      : Varying<Real, {X}>
Y      : Varying<Real, {Y}>
i      : Varying<Count, {i}>
result = gain × sum(i in 0..n, f(X, i)) + Y
```

The binding stages come from the entry's binders. They survive
flattening and substitution. An ordinary helper called inside `shade`
inherits the binding times of its actual arguments. Applying a helper
creates no additional plan. A read of `n` in ordinary arithmetic sees
the same value as the range. There is no second writable copy.

A schedule input need not be an extent. For example, a fixed tap count
for a filter can affect the chosen implementation even when the output
size stays the same. To vary the number of active taps on each frame, a
program can instead state a fixed range and make its contributions
conditional where that transformation preserves the declared algebra.

A frame argument can still change how much work executes. For example,
a mode switch may select a cheap arm or an expensive arm. Both
arms must be legal under the installed plan. The switch may select
a branch of already compiled code. It cannot trigger a new plan. A profile
can estimate the frequency of either arm when pricing the plan.

## Put the binding time in the type

Each value has an algebra, a binding stage and a set of free lattice or
fold indices. Each answers a different question.

| Proposed IR type | Value supplied by | Held fixed for | Examples |
|---|---|---|---|
| `Static<T>` | Rust or the AOT build | Compiled artifact | Literal, fixed coefficient, static trip count |
| `ScheduleParam<T>` | Setup or explicit reschedule | One immutable plan | Output extent, rectangular fold count |
| `Uniform<T>` | The caller binding a frame | One execution snapshot | Gain, tint, animation time, branch selector |
| `Varying<T, D>` | A lattice or fold binder | One assignment of the indices in D | X, Y, a reduction index |

The stage order is `static ≤ schedule ≤ frame ≤ evaluation`. An earlier
value may be read later. The reverse needs a new declaration and binding
at the earlier stage. Casting, copying a slot, observing the same value
for a hundred frames, or giving it a default never promotes it.

For an ordinary pure operation, join the stages of its inputs and union
their dependencies. A fold discharges its own index. Its result retains
the stages of its remaining free inputs and the bounds. A static empty range
can discard the body wherever the algebra permits. Rewrites must preserve
the declared interface even when they remove a read.

AOT includes compilation of generated kernels during the build. An
application that admits a new kernel later must prepare its artifact outside
the resize and frame paths. There is no mandatory JIT step between a build
and its first plan.

Both a schedule count and a frame argument have empty spatial support.
[`Variance::CONST`](../../pixelflow-ir/src/variance.rs) cannot distinguish
them. Likewise, a count's numeric domain says which values it admits.
It says nothing about when they may change. Keep stage, algebra and
variance separate in the type checker and the IR.

### The IR boundary

- Give a schedule parameter its own declaration, identity, slot and leaf,
  for example `Schedule(ScheduleId)` in [the expression vocabulary](../../pixelflow-ir/src/expr.rs).
  Preserve the distinction through typed construction, e-nodes, extraction,
  canonical keys, linking and serialized artifacts. An unresolved
  `Param` already has a meaning. Leave it alone.
- The existing literal, uniform and binder representations supply the
  other three kinds of leaves. The checked type of a derived expression
  records its earliest legal stage. A backend can share physical calling
  conventions after checking the stages. A frame writer must have no
  access to schedule slots.
- A parameter is identified by the declaration instance. Repeating a
  handle shares it. Equal names or current values do not merge independent
  declarations. A callee publishes its required schedule inputs and its
  factored cost in terms of those inputs. Substitution maps those identities
  into the caller, even across a retained call. A frame argument cannot
  satisfy a callee's schedule requirement. Report the argument and the
  consuming bound at that call site.
- Keep the [rectangular user-fold restriction](2026-10-25-kernel-staging-and-rectangular-folds.md).
  Initially accept a literal or a direct schedule count at either end.
  Reject a frame argument, coordinate, enclosing binder or computed endpoint
  at the source boundary. Internal transformations that introduce dependent
  bounds need a separate visit-count proof.
- Validate the count **before** narrowing it to a target representation.
  The current exact counter admits `0..=2²⁴`. An invalid or missing count
  fails scheduling. An admitted empty or reversed range has zero trips
  and the monoid identity. Keep existing restrictions on the monoid and
  bound sort.

## What the compiler retains

A single estimate made before the extent and counts are known loses the
point at which two schedules exchange places. A scalar *function* of the
unknown inputs would retain that information. The matrix representation
also keeps operation prices, repetition, sharing and target choice
separate, so they can be tuned independently.

For legal schedule `s`, let `d` be the output extents, `θ` the schedule
parameters other than the extents, and `w` the target prices. One useful
factorization of the [cost matrix](../compiler/2026-12-22-expression-cost-is-a-matrix.md)
is

```text
C_s(d, θ, w) = v_s(d)ᵀ M_s(θ) w + setup_s(d, θ, w)
```

Here the visit vector counts spatial repetitions. The matrix counts
operations by dependency and kind, including fold multiplicities. Charge
each repetition once. Count a shared DAG node once in its execution
scope. Storage, reads, dispatch and other schedule costs can use the
same decision rows. A memory limit rules out a plan before comparing
prices. A learned coefficient cannot make an illegal plan legal.

For a rectangular fold of `N` terms, the local contribution is

```text
N × (body + dependent children) + max(N − 1, 0) × combine
```

Work outside the binder stays outside this product. Independent nested
counts introduce products such as `N M`. Empty ranges and strides give
piecewise formulas. A triangular range needs a sum over the outer index.
The rectangular product would be wrong there.

The [same formula](../compiler/2026-12-22-expression-cost-is-a-matrix.md)
can leave trips in the visit vector by keeping a separate row per binder
scope. Moving a trip factor between the vector and the matrix leaves the
score unchanged. Multiplying both by it would double charge the fold.

The AOT compiler can contract the operation columns with known hardware
prices, cancel common work and retain a small comparison. At scheduling
time bind the dimensions and counts once. Preserve checked arithmetic,
the tie rule and the exact weights used. The trace should record why the
winner won. Only the selected implementation executes.

### A resize that changes the decision

Take an X-only sum used on every row. A direct traversal recomputes it
on each row. A strip computes it once per column, writes it once and
reads it back per pixel. Use the [worked prices](../compiler/2026-12-22-expression-cost-is-a-matrix.md)
of 1 for fixed work per sum, 2 per term, 1 per store and 3 per read.
Cancel the common final arithmetic. At width 8 and count 3,

```text
direct = W H (1 + 2N)             = 56 H
strip  = W (1 + 2N + 1) + 3 W H  = 64 + 24 H
```

| Extent | Direct | Strip | Plan |
|---|---:|---:|---|
| 8 × 1 | 56 | 88 | Direct |
| 8 × 2 | 112 | 112 | Direct wins the tie |
| 8 × 3 | 168 | 136 | Strip |

At fixed extent 8 × 3 the same comparison becomes `32 N + 16 > 80`.
Changing the count at setup also changes the decision. These are model
units. The fold order and the expression being evaluated stay the same.

## Compile, schedule, execute

```text
compile  (kernel, target, build budget) → artifact
schedule (artifact, extent, schedule arguments, resources) → plan
execute  (plan, frame arguments, output) → samples
```

**Compile once.** Search for equivalent expressions, prove where each
schedule is legal, and emit the code needed to cover the supported
domains. Keep the cost expressions and parameter layout with the code.
Spend the build budget on useful alternatives. An artifact may contain
several entries, including a general traversal for edges. Its machine
code can specialize a fixed inner rectangle without fixing the eventual
window size.

**Schedule at setup or resize.** Check the input domains, table shapes,
memory limits and proofs. Price the legal entries, choose a covering of
the requested lattice, and prepare the resources. A plan owns the
selected code handles, frozen parameters, regions and storage layout.
Changing the extent replaces that plan. In-flight frames finish against
their original immutable snapshot. Zero-size or unsupported domains must
have an explicit outcome. A failed schedule must leave the previous plan
intact and report the failure.

**Execute many times.** Bind frame arguments and run the chosen entries.
No saturation, extraction, compilation, linking on a miss or schedule
selection occurs in this step. A previously prepared general entry can
cover an edge. A missing entry discovered during execution is a broken
plan. Reject it with the required shape and entry. Never invoke a compiler
to repair it on a worker.

For example, an artifact with only an 8 × 4 rectangle does not cover
a 13 × 5 output exactly. It could also carry 4 × 4, 1 × 4, 8 × 1, 4 × 1
and 1 × 1 entries. Use widths 8, 4 and 1 across the first four rows and
again on the last row. The six calls cover 65 samples exactly. The last
column and row require no new machine code. The planner can compare this
cover with any other legal cover using the existing dispatch prices.

A resize may also require new tables. A new output extent does not
authorize applying an old table at a different domain. Preserve the
[table contract](../DENOTATION.md#5-the-lattice-and-evaluation) and
validate each footprint. Moving a plain rectangle to a valid origin
differs from reusing a quotient identity proved only on the old lattice.
Check the proof on the new domain. Never read or write a padded lane
outside its legal footprint.

### What invalidates what

| Change | Work authorized |
|---|---|
| Source expression, target ABI, arithmetic contract or build choices | Produce or load a compatible artifact outside execution |
| Output extent, schedule argument, planning weights or resource limits | Reuse the artifact and explicitly schedule a new plan |
| Frame data or a same-shape table snapshot | Bind a frame and invalidate only cached values that depend on the changed inputs |
| Coordinate or fold index | Evaluate the already scheduled expression |

The artifact key includes the typed program, target contract and any
facts baked into emitted entries. The plan key includes the artifact,
dimensions, frozen arguments and scheduling policy. Frame values do not
enter either key. A cached image or intermediate also needs the identities
and values on which its samples depend. Changing `gain` above can leave the
sum strip reusable while changing `n` invalidates it.

## Migration

The following boundaries describe the implementation at the revision above.
The typed scheduling interface is a design, and existing APIs still admit
uniform counts and shape compilation.

1. [The macro](../../pixelflow-compiler/src/emit/host.rs) and
   [the builder](../../pixelflow-ir/src/kernel.rs) currently transport a
   dynamic count through a uniform. Add the schedule type to both, then
   diagnose old bounds with a migration to a schedule count. Preserve
   literals and ordinary frame arguments. Reject a frame value used as a
   bound even through a call. Never silently reinterpret a frame argument.
2. Carry typed schedule slots through the compiler and the artifact format.
   Update the [fold work summary](../../pixelflow-ir/src/operations.rs)
   to name schedule identities. Existing uniform-bound matrix experiments
   establish the cost algebra. They confer no right to change a count on
   every frame. Reject incompatible images explicitly.
3. [Native AOT](../../pixelflow-codegen/src/aot.rs) already emits shape-specific
   entries. [The linked cache](../../pixelflow-codegen/src/jit_cache.rs)
   can supply a prepared rectangle. Extend the build to cover the supported
   family of domains. No backend may promise AOT execution without the
   appropriate executable entries.
4. Separate scheduling from frame binding. Today [a manifold](../../pixelflow-core/src/lattice/manifold.rs)
   can compile an unseen region on demand. [A pixel image](../../pixelflow-core/src/lattice/manifold/image.rs)
   stores extracted programs for one extent and can emit code on first bind.
   Both behaviors need explicit migration before these APIs can offer the
   new guarantee. Preserve the [existing traversal matrix](../../pixelflow-search/src/runtime/tiles/traversal.rs)
   and make the new choice observable through the same model. Include
   target-side preparation. For example, the [audio worklet](../../pixelflow-runtime/src/audio/backend/worklet.rs)
   uses prepared modules. A browser worker that compiles on its first
   draw still violates the execution contract.

## Acceptance tests

- Compile one expression and its legal implementations once. Test the
  table above, resize back, then repeat with counts 0, 2 and 3. Check the
  reduced comparison against full scores. A losing producer never runs.
- Desugar the two-group entry above. Check that `n` and `gain` get
  distinct stages, and so do `n` and `k` in `take` despite their equal
  numeric types. Check the `0..k` diagnostic in a helper and at the entry.
- Bind many distinct gains under one plan. Assert identical plan identity,
  unchanged schedule counters and correct samples. A frame write to a
  count must be unrepresentable in the typed API and rejected at any
  untyped boundary.
- Exercise both endpoints, nested products, shared bounds across calls,
  two same-named independent inputs, and one count used in arithmetic too.
  Reject lost stage identity, invalid counts and overflow explicitly.
- Resize to odd extents, smaller than one tile, and to a new aspect ratio.
  Verify exact coverage, origins, pitched output, untouched padding,
  legal table reads and the kernel's declared expression equivalence.
- Measure search, code emission, scheduling and execution separately.
  Count actual builds, including previously empty slots in a cache hit.
  After AOT, both resize and execution must show zero builds. After setup,
  only explicit rescheduling may increment the schedule counter.

## Earlier decisions

This replaces the uniform-count permission in [A bound is a value](2026-10-20-a-bound-is-a-value.md).
The [rectangular source restriction](2026-10-25-kernel-staging-and-rectangular-folds.md)
remains. Only the type of the dynamic endpoint changes. This decision
also replaces the requirement
to recompile on resize in the [schedule cost model](../compiler/2026-09-01-schedule-cost-model-denotation.md).
Bounds remain values. The algebra and numerical requirements continue to
follow [the program states its requirement](2026-12-22-the-program-states-its-requirement.md).
