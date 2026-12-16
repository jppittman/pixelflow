# Conditional demand

**Is.** A guard is the path of mask identities and polarities from the
current binding scope to a use in the selected DAG.

## Owns
- Intern two child regions for each parent and mask in `mod.rs`.
- Find the longest common prefix of two paths through the incremental
  ancestor index in `tree.rs`.

## Never
- Never equate a mask with another expression by algebra or interval analysis.
- Never merge paths from separate binding scopes, choose a branch instruction
  or schedule a definition.

## Contract
`Guards::split` returns the true region followed by the false region.
`Guards::enclosing` returns the deepest region containing both uses.
Every region belongs to the instance that created it.

## Enforced by
The ancestor tests in `tree.rs` and the sibling, nesting and polarity
tests in `../program/layout.rs` cover the relation and its shared consumer.
The [shader tests](../guard_tests.rs) check placement and reuse in Metal and WGSL.

## Behind
The shared ownership pass supplies schedule value IDs. It combines sibling
demands in [demand.rs](../program/demand.rs) after finding their common region.

## Decided in
[Denotation §4](../../../docs/DENOTATION.md).
