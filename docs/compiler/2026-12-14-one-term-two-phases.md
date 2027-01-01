# One term representation, two phases (Stage D for a kernel's consumers)

**Status:** done through U6 (2026-12-14): `Kernel::{parts, linked_parts}`,
the kernel's arena form and `expr::{to_arena, from_arena}` are gone, and every
reader takes a `Term`. U7 (2026-12-15): `ExprId` is opaque, and
`ExprNode`/`ExprChildren`/`NaryChildren` and the `Ir` trait are deleted; `Node`
is the one read API (§2).
**Date:** 2026-12-14.
**Follows:** `docs/language/2026-12-14-composition-shares.md` ("Stage 1"), and
`docs/archive/plans/2026-09-09-exprarena-on-dag.md` §3–§6 (Stage D).
**Owner's decision:** `Kernel::parts()`, `Kernel::linked_parts()` and the
kernel's arena form all go. *"They can't have it if they do ask for it."* The
optimizer, linker, keys and codegen read the kernel's DAG, and no consumer gets
a `to_arena` shim.

## 1. Denotation

### 1.1 The observation

| | `ExprArena` today | kernel layout today |
|---|---|---|
| graph | `Builder<NodeData>` | `Rooted<ExprData>` (a finished `Builder<ExprData>`) |
| payload | `NodeData`: `Unary/Binary/Ternary/Nary(OpKind)`, leaves, `Reduce` | `ExprData`: `Op(OpKind)`, arity = edge count |
| push policy | `intern` | `push_unique` (sharing by identity, composition-shares L2) |
| declarations | `buffers`, `uniforms` fields | `Environment { buffers, uniforms }` |
| node handle | `ExprId(pub u32)`, a dense position | `Node<'_, ExprData>` |

Only the payload row is a real difference, and it is a defect.
`to_arena_roots` already picks `push_unary/binary/ternary/nary` by child count,
so every key derived from a kernel is already tagged by count. Interning
policy belongs to the builder, not the representation. The two handles are
`dag::Id` (to build) and `Node` (to read).

**There is one representation.** A term graph is a `Dag<ExprData>` plus an
`Environment`. It is **open** while it is being built: an `ExprArena`, whose
nodes are named by `ExprId`. It is **finished** once it is a kernel's layout,
read only through `Node`.

### 1.2 Nouns

- **Term graph** `G = (Dag<ExprData>, Environment)`. `⟦G at n⟧` is the
  function computed by what `n` reaches. A `Buffer(i)`/`Uniform(i)` leaf
  means `env.buffers[i]`/`env.uniforms[i]`.
- **Open phase, `ExprArena`:** `Builder<ExprData>` plus `Environment`.
  `ExprId` is a position in it, meaningful only paired with that arena.
- **Finished phase:** a kernel's `Rooted<ExprData>` plus its `Environment`.
- **`Term<'a>`** (new, public): `(Node<'a, ExprData>, &'a Environment)`. It
  is one rooted term of either phase, borrowed, and it is the only input
  type for readers.

### 1.3 Laws

- **P1, one payload.** Both phases store `ExprData`. `NodeData` is not a
  concept.
- **P2, reading is free.** `arena.term(id)` and `kernel.term()` borrow. A
  reader is a function of a `Term` alone.
- **P3, finishing is the identity on meaning.**
  `⟦Kernel::from_parts(a, r).term()⟧ = ⟦a.term(r)⟧`.
- **P4, splicing is the identity on meaning.**
  `⟦a.term(a.splice_term(t))⟧ = ⟦t⟧`, with equal `canonical`. It is the only
  copy, made when a caller is about to build in `a`.
- **P5, keys are unchanged.** `k.term().canonical()` is byte-identical to
  today's `key::canonical(k.parts())`.
- **P6, a kernel hands out no builder.** No public function maps a `Kernel`
  to an `ExprArena`. A finished graph is reopened as a builder only
  crate-privately.

### 1.4 What is not a concept afterwards

`Kernel::parts`, `Kernel::linked_parts`, the kernel's arena form,
`expr::{to_arena, to_arena_roots, from_arena, from_arena_roots}`, `NodeData`,
the arity-tag distinction, `compute_arena_variance`'s `Vec` indexed by
`ExprId` (now a `SideTable`), `ExprArena::splice(&ExprArena, ExprId)` and
`compact`, and `linked_parts` used to read a fact (ask `k.linked()` instead).

### 1.5 Rejected

- **Making readers generic over `Ir`.** `Ir` projects one node at a time, its
  `Ref: Ord` forces `BTreeMap` memos (canonical measured a general map at 7×
  the walk), a `Dag` cannot lend `Children::Many`, and a finished kernel
  cannot `embed`. It would also keep both encodings alive behind a trait.
- **Deleting `ExprArena`.** Writers in other crates (extraction, macro
  emission, codegen lowering, the corpus) need a public open builder, which
  would mean publishing `Builder` and `Id`. `ExprArena` is `Builder<ExprData>`'s
  public face.

## 2. API (pixelflow-ir unless noted)

**New, additive; nothing is widened.** The public surface as merged, after the
owner's review ("what are we exposing and why?") cut four items: `Term::
composition_key`, `Term::buffer_decl`/`uniform_decl` (`env()` covers them),
`ExprArena::env` (`arena.term(id).env()`), and `ExprArena::finish` (a rewrite
template now holds its arena and roots, `TemplatePattern::new`).

```rust
pub struct Term<'a> { node: Node<'a, ExprData>, env: &'a Environment }  // Copy
impl<'a> Term<'a> {
    pub fn node(self); pub fn env(self);
    pub fn at(self, Node) -> Self;      // another node of the same graph; refuses a foreign one
    pub fn closed(Node) -> Self;        // declares nothing; refuses a leaf that reads a declaration
    pub fn canonical(self) -> key::Canonical;          // was key::canonical(arena, root)
    pub fn key(self) -> KernelKey;                     // was KernelKey::of(arena, root)
    pub fn node_count(self) -> usize;                  // distinct structural nodes
}   // `Term::new` is crate-private: nothing can check a node and an environment belong together
impl Node<'_, ExprData> { free_index, known_range, fold_header, names_a_kernel, variance,
                          kids() -> dag::Kids /* derefs to [Node]: match (*n, &*n.kids()) */ }
impl ExprData { kind(self) -> OpKind }   // was ExprArena::kind(id)
pub fn variance::table(&Dag<ExprData>) -> SideTable<Variance>;   // was compute_arena_variance
pub fn OpKind::takes(self, count) -> bool;   // the one arity rule: its own, or any for Tuple
impl ExprArena { term(id), at(id), id_of(node) /* checks DagIdentity */, dag(),
                 splice_term(Term) -> ExprId /* interns; dag.iter() order, reachable only */ }
pub struct ExprId(u32);   // after U7: field private; only the arena mints or reads one
impl Kernel { term(), env(), #[cfg(feature = "std")] linked() -> Kernel }
```

- **pixelflow-search:** `insert(Term, ..)` and `inserted_class_count(Term)`
  (named `insert_term`/`inserted_class_count_term` until U7 deleted the
  generic ones), `witness::induce(egraph, Term, ..)`,
  `optimize_runtime(Term, shape)`, `pixel_tile_term(target, Term, extent)`.
- **pixelflow-codegen:** `pipeline::{compile_term, legalize_term}`.
- **In U0 these are one-line wrappers:** `splice_term` into a fresh arena,
  then the old entry. Each crate's unit replaces the body.

**What replaces each callee:**

| today | after |
|---|---|
| `key::canonical(a, r)`, `composition_key`, `KernelKey::of` | `t.canonical()`, `t.composition_key()`, `t.key()` |
| `compute_arena_variance(a)` | `variance::table(dag)` |
| `expand_refs_owned`/`linked_parts` for a kernel | `k.linked()` (`Kernel → Kernel`, `⟦link k⟧ = ⟦k⟧`) |
| `lower_dwrt`, `legalize_front/back`, `passes::link`, `close_over`, `warp`, `relink` | Stay open-phase passes on `ExprArena`. A kernel enters them by `splice_term` into the pass's own arena |
| `ExprArena::splice(&ExprArena, ExprId)` | `splice_term(other.term(r))` |
| `ExprArena::compact` | `Kernel::from_parts(arena, root)` (keeps what `root` reaches) |
| `ExprArena::{free_index, known_range, names_a_kernel}` | the `Node` methods |
| e-graph `insert<I: Ir>` from a kernel | `insert(Term)`, reading the kernel's DAG directly |
| `optimize_runtime_arena` | `optimize_runtime(t, shape)`: `Program::of(Term)`, zero-copy when no ref; `Unit` holds `Kernel` |
| `Backend::{compile, schedule}`, `schedule_for`, `pixel_tile` | take `Term` |
| `kernel!` staged `#input.parts()` + `__arena.splice` | `__arena.splice_term(#input.term())`; `from_parts` without `compact` |
| fact readers | `*k.root()`, `Node::subtree_eq`, `k.term().node_count()`, `k.buffers()` |
| owned fixtures | keep the `Kernel` |

**Removed in U6:** `Kernel::{parts, linked_parts}`;
`expr::{to_arena, to_arena_roots, from_arena, from_arena_roots}` (or
crate-private); and the old free functions and entries above, whose `*_term`
replacements are then renamed to the old names.

**Removed in U7:** `ExprNode`, `ExprChildren`, `NaryChildren`,
`ExprArena::{node, nodes, children, kind, known_range, fold_header, rebuild_into}`,
`ExprId`'s public field, `term::{Ir, Shape, Children}`, and in search the generic
`insert<I: Ir>`/`inserted_class_count<I: Ir>` (the `*_term` versions took the
names). `Node` is the one read API.

## 3. Units

The old API lives until U6, so the workspace stays green at every step.

- **U0 Foundation (first, one agent).**
  - `ExprArena` becomes `Builder<ExprData>` plus `Environment`, and
    `NodeData` is deleted. `node()` derives the tag by count, and
    `nary_ranges` covers only `Op` nodes with 4+ children.
  - Adds `Term` and the new methods.
  - Ports the `key.rs` walk and variance to `Term`/`Node`, with the old
    functions becoming one-line wrappers.
  - Makes `Node::depth/has_var/has_degenerate` iterative.
  - Adds a differential `debug_assert` in `link_signature` (`Term` canonical
    against the arena canonical) and a test,
    `term_readers_agree_with_the_arena`.
  - Adds the search and codegen `*_term` wrappers.
  - Bumps the PXCR `SCHEMA` prose so stale corpora are refused.
- **After U0, in parallel worktrees with disjoint files:**
  - **U1, pixelflow-ir internals** (`kernel.rs`, `store.rs`, `passes*`, ir
    tests and benches).
  - **U2, pixelflow-search** (`runtime.rs`, `tiles*`, `egraph/insert.rs`,
    `nnue/factored.rs`, tests).
  - **U3, pixelflow-codegen** (`jit_cache.rs`, `pipeline.rs`, `program/*`,
    `emit/mod.rs`, tests); `xtask isa-matrix --smoke`.
  - **U4, pixelflow-compiler and pixelflow-core** (`emit/staged.rs`,
    `lib.rs` `DwrtFree`, `materialize.rs`, `kernel_fn.rs`, `cell_grid/grid.rs`,
    tests).
  - **U5, leaf crates** (graphics, pipeline, runtime examples, core-term).
- **U6, contract.** Delete what §2 lists and the differential guards, rename
  `*_term`, and update `intent.md`, CLAUDE.md's ExprArena section and the
  plan statuses.

## 4. Risks

1. **Key byte-identity.**
   - Tag-by-count is what `to_arena` already does.
   - **Silent risk:** `ExprArena::push_reduce` turns a `Const` value bound
     into header data, so today's key is computed on the normalized form,
     and a `Term` reader sees the layout as it is. No kernel path builds
     such a node today. U0's differential guard catches one if it appears;
     normalize in the layout's `push_reduce` rather than drop the check.
2. **Node order.** The layout uses `push_unique`, so it may hold duplicates.
   `splice_term` interns and walks `dag.iter()` order, reachable only, which
   reproduces `to_arena`'s positions on a layout with no garbage. Re-derive a
   node-count pin that moves; never loosen it.
3. **no_std.** `Term`, `SideTable`, canonical and variance need only `alloc`.
   `linked` and `composition_key` are `std`-only.
4. **PXCR corpus.** Tag 6 changes meaning, so U0 must change `SCHEMA` so that
   `corpus_identity()` changes and stale corpora are refused loudly.
5. **Meaning that changes silently.**
   - `lower_dwrt`'s refusal becomes "child count ≠ 2".
   - Audit every `ExprNode::Nary(op, _)` match that expected arity ≤3.
   - Whole-arena scans become reachable scans, pinned by
     `derivative_under_warp.rs`.
6. **Stack depth.** Readers now run on 30k-op layouts, so recursive `Node`
   walks become iterative.
7. **Foreign handles.** `id_of` must check `DagIdentity`.
