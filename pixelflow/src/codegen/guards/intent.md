# pixelflow/src/codegen/guards

**Is.** The index of mask decisions that identifies where a use is demanded inside one binding scope of a selected DAG.

[Module map](../../../../docs/MODULES.md) · [Codegen](../intent.md)
· [Region API](mod.rs) · [Schedule ownership](../program/intent.md)

## Owns
- `Guards<M>` interns a true and a false child for each pair of parent region and ordered mask identity.
  Distinct selects under the same path and mask share the same two children.
- The [ancestor index](tree.rs) grows with the paths. Its binary lifting table finds the longest
  common prefix without copying a chain of masks into each use.

## Never
- Do not identify masks by algebra, infer their probabilities or combine regions from separate scopes.
  A region only describes a path. It cannot choose a branch instruction or place a definition.

## Contract
- Start at `Region::SCOPE` in a fresh `Guards::new()`. `split(parent, mask)` returns the true region first.
  Evaluation of the predicate belongs to the parent. `len` includes the root.
- `enclosing(a, b)` gives the deepest region containing both uses. Two siblings can have the same
  enclosing region while leaving some of that region undemanded. [Ownership](../program/ownership.rs)
  records the enclosure and [demand analysis](../program/demand.rs) can retain a more precise union.
- `child_toward(owner, reader)` projects a strict descendant onto the first visible
  arm. A region has no such arm for itself, its ancestors or unrelated branches.

## Enforced by
- [Tree tests](tree.rs) exercise growing and querying ancestors.
  [Schedule tests](../program/layout.rs) cover sibling reuse, later dependencies and opposite polarities.
- [Shader tests](../guard_tests.rs) exercise guard placement in both [Metal](../metal/intent.md)
  and [WGSL](../wgsl.rs) through the shared selector.

## Behind
- `Region` carries an integer local to its tree. The caller must keep trees separate because the handle
  carries no scope identity. The schedule constructs a fresh index for each binding scope.

## Decided in
[Mask semantics](../../../../docs/DENOTATION.md#4-mask-and-the-conditional)
· [Demand on a DAG](../../../../docs/compiler/2026-09-07-demand-is-a-dag-property.md)
· [Sibling union measurements](../../../../docs/results/2026-12-15-foldlight-demand-unions.md)
