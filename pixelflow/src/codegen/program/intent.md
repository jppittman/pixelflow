# pixelflow/src/codegen/program

**Is.** The shared schedule that assigns each definition in a legalized expression to a binding scope and to the conditional paths that need it.

[Module map](../../../../docs/MODULES.md) · [Codegen](../intent.md)
· [Schedule vocabulary](mod.rs) · [Selection](../selection.rs)

## Owns
- [Collapse](lattice.rs) factors a `Domain` into a traversal between the two halves of
  [legalization](../schedule.rs). [Lowering](lower.rs) gives real definitions a `ValueId`.
  The [sweep matrix](../../../../pixelflow/src/search/runtime/tiles/sweep.rs) orders independent SIMD batches.
  Both orders preserve grouped products, mixed-width tails, coordinates, pitch, reduction bounds and accumulator order.
  `Bits` and `Float` reuse their operand's identity without emitting an instruction.
  A proven contiguous read takes its first address from a sample or the integer column of each grouped batch.
  A `RawLookup` the target keeps defines two values, a `TableRow` placed by its row's variance and a `Shuffle`.
  A kept bit matrix product splits likewise: `MatrixRows` or `UnionColumns` read the matrix alone, and
  `MatrixProduct`, `LanewiseMatrixProduct` or `UnionProduct` reads the operand.
- [Nest](scopes.rs) uses each definition's variance to find the outermost scope binding all required names.
  [Own](ownership.rs) finds the deepest [guard region](../guards/intent.md) enclosing the reads.
  A nested loop reads its inputs at its reduction.
- [Demand](demand.rs) combines sibling requests whose predicates are available and whose other readers permit it.
  A nested use contributes the first mask below its owner. Deeper predicates can depend on
  skipped work. A direct use or opposing arms of the same predicate require the value.
- [Coordinate induction](half/induction.rs) needs a bound origin and [exact index differences](../../../../pixelflow/src/search/representation/indices.rs).
  Keep the original layout eligible. Charge every step and restore ordinary readers before crediting conversion work.
- [Mixed-width columns](half.rs) prove integer bounds and enumerate layouts for
  complete groups. [Projection composition](half/route.rs) uses the [packed
  matrix compiler](../packed.rs) to verify order and high bits, including
  constant output bits. The [precision extractor](../../../../pixelflow/src/search/runtime/precision.rs)
  prices every legal layout and keeps its actual schedule. Narrow products
  retain all carries up to the proven shift. Partial output uses the original store.
- [Counter pricing](counters.rs) runs after guard joining. Native, SIMD128 and shader selectors all implement integer latches.
  It compares exact index and sample counters for nonempty unit-step reductions
  with literal bounds. The [selector](../selection.rs) consumes that choice.
  [Layout](layout.rs) groups work before each select, true arm first, preserving blend and fold order.
- [JoinGuards](join.rs) can append a later sibling on the same edge to an earlier one.
  Predicate inputs, nested reads and effects constrain placement before the
  [two schedule prices](../../../../pixelflow/src/search/egraph/decision.rs) compare the saved test
  and possible lifetime extension. Ties retain the original placement.

## Never
- No physical registers, instruction encodings or device commands enter this schedule.
  [Native code](../emit/intent.md), [SIMD128](../web/intent.md) and [shaders](../shader.rs) consume the result.
- [Search alternatives](../../../../pixelflow/src/search/runtime/alternatives.rs) can change the selected expression.
  Placement here cannot infer a new equation or assume a mask is usually true.
- A table access can trap. Reads, folds and ordinary conditional arms retain their guards.

## Contract
- `Def` carries `ScheduledOp` and variance. A constant keeps its typed [literal](../../../../pixelflow/src/ir/lit.rs). `operands`, `pointer_operand` and `all_operands` expose reads.
  Value bounds of `Reduce` are operands. The lower endpoint seeds its loop and the upper endpoint controls its latch.
- `Nest`, `Own` and `Layout` produce `ScopedSchedule<()>`, `ScopedSchedule<Ownership>` and
  `ScopedSchedule<Flow>` respectively. `ScopeRegion` and `ScopeFold` delimit bindings and `ArmBlock` owns its items.
  `Own` and `Layout` classify each definition's target-agnostic consumer multiplicity (`UseKind::SingleLocal`
  iff read once by an ordinary lane op in the same flat block segment, `UseKind::Shared` otherwise) in the same
  passes without a second walk. No backend reads it now (the e-graph chooses `AbsDiff`); it is due for removal.
- An unresolved reference, coordinate or derivative reaching lowering indicates a bypassed pass.
  A value-bounded fold must have one reachable true-arm reader and lattice-independent bounds.
  Violating these invariants panics. A mask-valued bound returns `BoundSort`.
- `ArmBlock::needs_guard` prices only extra demand unions over pure arithmetic. Work must exceed
  the [latency prior](../../../../pixelflow/src/search/egraph/intent.md) for mask construction plus 16 cycles
  to justify the branch. Selection still blends the arms.

## Enforced by
- `ScopedSchedule::assert_closed` and [lowering refusal tests](lower.rs) check input and scope invariants.
  [Boundary checks](../../../../scripts/check-emit-boundary.sh) protect the schedule from emitter dependencies.
- [Shared values](../../tests/shared_arm_value.rs), [collapse paths](../pipeline/tests/collapse_paths.rs)
  and [value bounds](../pipeline/tests/value_bounds_jit.rs) exercise the emitted result.

## Behind
- Lattice traversal still uses `Write`, `Reduce` and `Seq` definitions. The extra branch charge is fixed.
  It cannot capture divergent runtime masks or a particular GPU's branch cost.

## Decided in
[Variance and scopes](../../../../docs/DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain)
· [Contiguous load addresses](../../../../docs/codegen/2026-12-31-contiguous-load-addresses.md)
· [Schedule design](../../../../docs/codegen/2026-10-15-a-schedule-is-a-factorization.md)
· [Value bounds](../../../../docs/language/2026-10-20-a-bound-is-a-value.md)
· [Guard measurements](../../../../docs/results/2026-12-15-foldlight-demand-unions.md)
