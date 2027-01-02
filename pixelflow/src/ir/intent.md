# pixelflow-ir

**Is.** The language shared by the [front end](../../../pixelflow-compiler/intent.md), [search](../../../pixelflow/src/search/intent.md) and [code generation](../../../pixelflow/src/codegen/intent.md). A kernel denotes a function of coordinates and arguments. A term lets every reader see the same expression and declarations.

## Owns

- [Demanded images](../../../docs/compiler/2027-01-01-demanded-images.md) describe when an integer lattice can share one evaluation across several positions.

- [Residual identities](../../../docs/compiler/2027-01-01-residual-identities.md) define the producer tuple observed by each reader, its pullback at a call and its projections for placement, captures and fold endpoints.

- [Axis support](../../../docs/compiler/2026-12-28-axis-support.md) defines rectangular cardinality for coordinates and fold indices.

- Define input domains and exact rational absolute error requirements for scalar entries.
- [Kernel composition](kernel.rs), [declared inputs](arena.rs) and [typed literals](lit.rs). Construction may share an existing subexpression. Applying a coordinate map changes the argument of a function.
- [DAG identity and lifetimes](dag.rs), the [canonical key](key.rs), [interned definitions](store.rs) and the ordering of expanded arguments. A live `KernelRef` owns a definition. The store holds weak entries.
- [Bounded folds](fold.rs) give a body an index, range and combining operation. [Variance](variance.rs) records free dependencies. Closing a fold removes its own binder. An empty fold is the identity.
- [Word arithmetic](kind.rs) (`IAdd`, `ISub`, `IMul`, `IMin`, `IMax`, `BitXor`, `Sar`, `Popcount`, `Lookup`, `UAddSat`, `UMin`, `BitMatXor`, `BitMatOr`) and the monoids `ISUM`, `XOR`, `SATURATING_SUM` and `UMIN`, reached through typed folds. Each is total on 32-bit patterns and gives one answer on every target. `Lit::Int` holds a word by its value. [Legalization](passes/words.rs) writes a lookup, bit count, saturating add or bit matrix product as word arithmetic unless the target keeps it, and [target capabilities](passes.rs) (`LoweringTarget`) select expanded vs. domain-guarded native transcendentals, 1D vs. 2D gathers, and estimate vs. exact division ratios without target `cfg` gates.
- [Word legalization](passes/words.rs) drops the literal zero from wrapping addition and the literal one from wrapping multiplication on either side. Each is a typed integer. The other operand retains all 32 bits and its original guard.
- [The algebra a word is read under](kernel.rs). `Kernel<Word>` is bitwise, `Int` is signed and wraps, `Cost` is unsigned and saturates. A named crossing separates them. `BitMatrix` is an 8×8 matrix in two words, and each of its products names its rule.
- [Binding](bindings.rs) admits only the values an argument's parameter takes (`Admits`). Open arguments stay distinguishable from zero until supplied. [Dyadic arithmetic](dyadic.rs) supplies the exact domain for folding.

- The [platform cost vector](cost.rs) fixes the order of operation, guard and register carry prices. Import older arrays with `target.cost_vector().with_legacy_array(values)` to retain that target's carry prices. Both formats enforce their lengths in the array type.
- [Operation summaries](operations.rs) retain arithmetic per dependency and binder. [Symbolic matrices](../../../docs/compiler/2026-12-22-expression-cost-is-a-matrix.md#bind-time-scope) keep rectangular ranges factored by uniform identity until binding. A caller may reprice a projection, but still has to resolve aliases at the substituted arguments. [Site pricing](../../../pixelflow/src/search/runtime/tiles/work.rs) uses the same fold expansion.

## Never
- A node index belongs to its own graph. Read with `Node` and keep analysis in a graph's `SideTable`. A push may return an existing handle. Counting source occurrences as distinct work loses sharing.
- Keep open derivatives and references intact during construction. A warp must reach the differentiated function in the correct order. [Search](../../../pixelflow/src/search/egraph/intent.md) chooses expressions under its algebra.
- No device reads, materialization policy, SIMD width, register assignment or traversal choice. [Core](../../../pixelflow/src/lattice/intent.md) binds the lattice. [Codegen](../../../pixelflow/src/codegen/emit/intent.md) executes a chosen order.

## Contract
- The [crate surface](../lib.rs) exposes `Kernel::term`, `ExprArena`, `Dag` and `Rooted`. [Term](term.rs) pairs a node with its environment across open and finished phases. Rebuild through the destination arena to remap declarations. [`rebuild_many`](passes.rs) maps a caller and all its sites through one substitution. [`inspect_reachable_from`](kernel.rs) shares the linked expression between inspection and capture transfer.
- `Uniform` has a declared identity. `Bindings::set` can return `Inadmissible` and `values` can return `OpenArguments`. Preserve both errors across [program binding](../../../pixelflow/src/codegen/program/intent.md).
- `KernelStore::intern` is available with `std`. `KernelKey` names the reachable definition. Reuse of artifacts also needs compatible inputs, target and shape.
- [Optimization](optimize.rs) and [passes](passes.rs) give compiler stages a common transformation interface. Applications use the [core facade](../../../pixelflow-core/intent.md).

## Enforced by
- [Node traversal](../tests/node_kids.rs), [bounds](../tests/value_bounds.rs), [operation matrices](../tests/operations.rs), [empty folds](../tests/variance_empty_fold.rs), [exact arithmetic](../tests/dyadic_spec.rs) and the in-file binding and store tests.
- [Derivative under a warp](../../../pixelflow-compiler/tests/derivative_under_warp.rs), IR insertion and literal separation check the handoffs. Equal bits read as a real, a mask or a word stay distinct classes.
- [Presubmit](../../../.github/workflows/rust.yaml) checks `cargo check -p pixelflow-ir --no-default-features`. Host-only memoization and the global store require `std`.

## Behind
- As of 2026-12-22 a typed literal still does not give every computed node a sort. `Var(u8)` encodes both axes and binders. The [typed arena plan](../../../docs/language/2026-10-17-the-arena-is-typed.md) describes the gap.
- A compact summary can describe a definition, but substitution can merge operations across definitions. Check actual identities before charging or deleting shared work.

## Decided in
[Module map](../../../docs/MODULES.md) · [Denotation](../../../docs/DENOTATION.md) · [Composition shares](../../../docs/language/2026-12-14-composition-shares.md) · [One term, two phases](../../../docs/compiler/2026-12-14-one-term-two-phases.md) · [Composition is linking](../../../docs/language/2026-09-09-composition-is-linking.md) · [Kernels evaluate kernels](../../../docs/language/2026-10-15-kernels-evaluate-kernels.md) · [A bound is a value](../../../docs/language/2026-10-20-a-bound-is-a-value.md)

## Contractions

A [Contraction](contraction.rs) carries its algebra, output lattice and bounded shared axis. Only exact associative sums permit regrouping. [PackedRows](contraction/rows.rs) validates whole-word GF(2) storage and can produce an indexed kernel for any expression backend.

[Crate intent](../../intent.md) · [Module entry](mod.rs)
