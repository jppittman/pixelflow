# Outlining at a smaller domain

2026-12-21 · CPU experiment · [companion proposal](2026-12-21-a-reference-is-a-call.md)

## What a frame needs

A scene has fixed arguments and changing arguments. At every point a
reduction combines contributions, one per index. Some calculations need
the point. Others need only the index and this frame's arguments. Several
readers can use the same calculation. Moving it changes the caller's work
only when the last reader moves.

| Term | Meaning |
| --- | --- |
| Frame | One assignment to the changing arguments |
| Fixed argument | A parameter whose value is supplied at scene compilation |
| Factor | The part of a function that depends on a projection of its domain |
| Outline | Name a factor and apply it at its original arguments |
| Reader | A use that can observe the factor's value |
| Guard | A necessary condition shared by every reader |

## Laws

Write the point as `p`, the reduction index as `i`, changing arguments as
`u` and fixed arguments as `c`. Specializing `c` has the law
`specialize(F,c)(p,i,u) = F(p,i,u,c)`. Classify arguments by binding
identity. Two parameters with equal defaults can still vary independently.

If `F(p,i,u,c) = G(p,i,u,H(i,u,c))`, the index is an argument of `H`.
Substituting the definition for its application must restore the original
expression, including the binding of every index. Within one frame, a
tabulation on the index domain is an implementation of that application
by [the collapse law](../DENOTATION.md#5-the-lattice-and-evaluation).
A factor depending on a spatial coordinate must keep that coordinate.
The same law applies to a band on the pixel lattice. The producer uses
global pixel centers. Its reader maps those centers to the corresponding
local cells of the band's table.

A guard excludes a producer only if it excludes every reader. Use the
existing [reader analysis](../../pixelflow-search/src/runtime/tiles/domain.rs).
If a guard cannot be proved, the schedule must supply the value.

## What to measure

For an exact cut, count each distinct operation still reachable from the
caller. The difference from the original is the work removed from that
caller. Operations reachable in both programs are duplicated. The producer
also pays for its own domain, and the boundary costs a store and the
actual read expression. A same-domain outline moves work. Only a smaller
domain or cheaper generated code can save runtime.

Compare the original traversal with a matched inline control and a split
traversal. Both controls and the experiment use the same animated scene.
The matched pair also uses the same rows, captured fields and workers.
Validate the substitution inside PixelFlow. Measure the whole frame,
including producer evaluation, with both active and inactive effects.
Keep general register-returning calls separate from the band experiment.

## Ownership

An application supplies ordinary fields and frame values. It has no task
that requires an expression graph. PixelFlow makes the following choices.

1. [Link definitions](../../pixelflow-ir/src/passes.rs) in a shared DAG.
   For u(x) = x², reading its named derivative at the warp x ↦ 2x must
   give d((2x)²)/dx = 8x under the language's substitution law. Taking
   the derivative first would give 4x. An unrelated reader of u may keep
   its name. Substitution followed by differentiation is tested against
   expansion of the full expression, including a reader under a fold.
   [Search](../../pixelflow-search/src/runtime/tiles/applications.rs)
   and demand analysis share a walk through the nested calls. Each time
   an application opens, earlier observations follow the same substitution.
   An argument discarded by a warp adds no roots. The analysis can still
   compare it with a live occurrence. Only the extracted expression and
   the selected producers need the source field's captured values.
2. [Choose factors](../../pixelflow-search/src/runtime/tiles/indices.rs)
   using the remaining work after substitution. Restore each chosen
   factor to its original binder and check root identity in the original
   arena. A failed check aborts compilation.
3. [Bind the chosen producers](../../pixelflow-core/src/lattice/materialize/indices.rs)
   on demand. Every band sees the same immutable snapshot. The execution
   layer accepts kernels, table declarations and reader guards.
4. Lower the reads. For a zero-based table in row zero, the
   [gather pass](../../pixelflow-ir/src/passes.rs) can use an integer
   fold index directly if every path to that read proves it in range.
   The emitter can reuse its conversion inside a basic block.

The normal macro still constructs the written term. Forcing a name on
every macro entry in a separate Rime experiment hid eight derivatives.
Exposing just the dependencies needed for differentiation allowed the
same active scene to use the same index factors. Native calls returning
lane values and a learned price remain separate research questions.
