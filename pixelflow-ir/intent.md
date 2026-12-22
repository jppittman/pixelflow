# pixelflow-ir

**Is.** A kernel is an arrow represented by a rooted term, a `Dag<ExprData>`
(DENOTATION §1). This crate defines the arena, operations, folds, content keys
and IR passes. Only the reference store and the lazy link signature need `std`.

## Owns
- The representation of a term: one `Dag<ExprData>` in two phases, open
  (`ExprArena`, `ExprId`) and finished (a kernel's layout, read as a `Term`),
  and what reachability means. Nothing else may depend on how a node is stored.
- The meaning of a fold (`Fold`: monoid, binder, stride; `Bound`: a literal or a
  child; NaN unless each bound is a count in `0..=2²⁴`), of a constant (`Lit`: a
  real by its bits, a word by its value, a mask by its truth, never a lane whose
  bits mean one by convention), of a reinterpretation (`Bits`/`Float`: the same
  bits read as the other sort, compiling to nothing), of the bitwise domain
  (`is_bitwise_domain`), of word arithmetic (`IAdd ISub IMul IMin IMax BitXor
  Sar Popcount`, `Lookup` through a 16-byte table row that is an operand,
  monoids `ISUM` and `XOR`: total on every 32-bit pattern, one answer on every
  target), and of a name (`KernelKey`, `Ref`). `legalize_back` writes a word
  op in word arithmetic unless the target's `keep` names it (`passes/words.rs`).
- Composition: `Kernel::at` (substitution into `Var`), `by_ref`, and the linker;
  never evaluates or optimizes. Operations lay out on demand (composition-shares);
  projections slice a shared rooted graph. `KernelStore` keeps weak entries owned
  directly by `KernelRef` values inside `ExprData::Ref`/`Apply`; drop reclaims.
- The folder's exact constant domain (`dyadic`): it cannot contradict a rewrite.

## Never
- No consumer knows the arena's layout. A reader takes a `Node` (`at`,
  `kids`, `children`, `dag().iter()`, `side_table`); an `ExprId` is minted and
  read only by the arena, and a `push_*` is never assumed to return a fresh id.
- No evaluation, no interpreter, no per-batch entry, no vector, no width, no
  memory read: there is no `eval`, `Gather` is not a language op, and a
  table is a discrete kernel evaluated by the backend.
- No optimization of an open term: a `Dwrt`, a `Ref` and a fold survive
  construction unchanged, so the chain rule holds under a warp and a fold's
  shape is extraction's to choose.
- No schedule: the lattice's traversal is the backend's (`pixelflow-codegen`
  writes the loops; a `Write` node is gone). `OpKind::Seq`/`Monoid::SEQ`
  remain, the unit monoid those loops are over (DENOTATION §7). No `std`
  outside `store`.

## Contract
`src/lib.rs` re-exports the surface: `Kernel`, `Uniform`, `Bits`, `Int`, `OpKind`,
`Fold`/`FoldHeader`/`Bound`/`KnownRange`/`Monoid`/`Binder`, `KernelKey`, `KernelRef`/`KernelStore`/`StoreStats`, `Variance`/`LatticeShape`,
`ExprArena`/`ExprId`/`ExprData`, `Dag`/`Node`/`Rooted`/`SideTable`, `Term`,
`Optimize`/`Identity`/`Then`, `passes`, `dyadic`, `library`. Readers take a
`Term`; nothing public maps a `Kernel` to an `ExprArena` (one-term-two-phases).
Only compiler crates depend on it (`pixelflow-codegen`, `pixelflow-search`,
`pixelflow-compiler`, `pixelflow-pipeline`); `pixelflow-core` re-exports
`Kernel` to everyone else.

## Enforced by
- `no_std` build in CI ("pixelflow-ir no_std + pixelflow-search std-feature-off builds").
- `pixelflow-compiler/tests/derivative_under_warp.rs` (a `Dwrt` survives
  composition); `pixelflow-search/tests/ir_insert.rs` (names and folds reach
  the e-graph intact); `tests/node_kids.rs` (`Node` as the read API).
- desloppify `invariant-in-comment` (`overloaded_type`: one lane carrying
  real, integer and mask), `mask-is-not-a-number`, `control-plane-64-bit`.
- `expr.rs`'s `ExprData` size test measures a node; it is not a width to
  design against (CLAUDE.md).
- `pixelflow-ir/src/lit.rs`'s tests, and `pixelflow-search/tests/fold_exactness.rs`
  (`a_mask_and_the_nan_sharing_its_lane_are_two_classes`): a true mask and
  the NaN that shares its lane are two literals, two arena nodes and two
  e-classes; so are the words `0` and `0x8000_0000` (`the_words_of_the_two_zeros_are_two_classes`).

## Behind
- The id width (u32) is against the 64-bit control-plane rule; it is now
  private to the arena and dag, and widening it is an open decision.
- A constant is typed (`Lit`), a node is not: a computed lane is a real, word
  or mask by the op that made it, and only the folder refuses a mixed one. Node
  sorts wait on the arena-is-typed T3 (kernels-evaluate-kernels §2).
- `Var(u8)` means an axis or a binder by range; `Binder` a `u8`, against the
  64-bit control-plane rule.
- `Buffer` and `BoundManifold`'s link tables are in the tree and not concepts (DENOTATION §11).

## Decided in
`docs/DENOTATION.md` §1–§3, `docs/language/2026-09-25-the-language-is-kernel.md`,
`docs/archive/plans/2026-09-09-exprarena-on-dag.md`, `docs/archive/plans/2026-09-09-a-fold-is-a-node.md`,
`docs/language/2026-09-09-composition-is-linking.md`, `docs/language/2026-10-15-kernels-evaluate-kernels.md` §2–§3,
`docs/language/2026-12-14-composition-shares.md`, `docs/compiler/2026-12-14-one-term-two-phases.md`.
