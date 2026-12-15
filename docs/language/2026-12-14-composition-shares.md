# Composition shares its operands

**Status:** Decided, implementing. **Date:** 2026-12-14.
**Follows** DENOTATION §1 ("two uses of one term are one node") and
`2026-09-09-composition-is-linking.md` §1. **Discharges** the deferred
"shared-store direction" note that `Kernel::sum` carried since 2026-09.

## The observation

Building a kernel cost the square of its size. Every combinator, such as
`a.add(&b)`, copied the whole graph of both operands into a fresh builder and
then put one node on top. Emberwake's HUD blends about thirty layers over a
world, each through a channel-wise `mix`, so its scene took 16 s to *construct*
and under 1 s to optimize and compile. (Until #1541 the result was also
converted to a second, arena form at every step. That conversion was
two-thirds of the cost and is now built on first demand.)

Nothing in the language asked for the copy. DENOTATION §1 already says the
program is a DAG and two uses of one term are one node. The copy was the
representation, not the meaning.

## Pass 1: the problem in plain words

A kernel is built by applying an operation to kernels that already exist.
The new kernel *is* that operation applied to those kernels. It does not
contain copies of them, any more than `f(g(x))` contains a copy of `g`. A
kernel can be used as an operand many times, and every use is the same term.
Someone who builds a kernel and then compiles it needs the whole term laid out
once, as one graph, at the moment of compiling. Anyone composing more kernels
never needs it laid out.

A kernel also declares its arguments (uniforms), in an order that a
positional binding relies on. It carries the tabulations that its discrete
leaves read, keyed by identity. Both travel with the value through every
composition.

**Nouns:** kernel, operation, operand, use, laid-out graph, argument
declaration, tabulation.
**Verbs:** apply (an operation to operands), lay out (a kernel, once),
declare (arguments, in order), carry (tabulations).
**Invariants:** a laid-out kernel means what its term means. Two uses of one
operand are one subterm. The declaration order is the receiver's, then each
operand's in turn. One identity names one tabulation.

## Pass 2: the denotation

**A kernel is a term, and a term's subterms are kernels.**

```
Kernel ::= Piece(G, r, E)               a graph built in one piece: G rooted at r, declaring E
         | Apply(op, [k₁ … kₙ])         an operation over kernels
⟦Piece(G, r, E)⟧    = ⟦G at r⟧ under E
⟦Apply(op, ks)⟧     = op(⟦k₁⟧, …, ⟦kₙ⟧)
```

`Piece` is everything not built by applying an operation to kernels: a leaf
(`X`, a constant, a uniform, a reference), the result of `over`/`over_values`
(closing a binder renames inside one graph, which is a graph operation, not an
application), `at` (substitution rewrites the receiver's leaves), and an
adopted arena (`from_parts`, the macro's entry). `Apply` is `map`, `combine`,
`combine3` and the variadic `fold`.

**Laying out is the one map to a graph,** `layout : Kernel → (Dag, root)`:

- **L1, meaning.** `⟦layout(k)⟧ = ⟦k⟧`. Laying out only changes the
  representation.
- **L2, sharing.** One kernel *value* (one allocation, however many clones of
  its handle) lays out as one subgraph, however many times it is an operand.
  Two equal values built separately may lay out as two subgraphs, because
  sharing is by identity and not by structure. Structure is the arena's and
  the e-graph's to merge; they intern.
- **L3, once.** A kernel is laid out at most once. The graph is kept with the
  value, so a kernel's layout costs O(its distinct nodes), however many
  kernels it was built from.
- **L4, construction is O(1) in the operands' size.** `Apply` stores handles
  and does not walk them. The declaration list and the tabulation table are
  merged eagerly, because they are small and the order is a law. That merge
  costs O(declarations), not O(nodes).

**Declarations.** `E(Apply(op, [k₁ … kₙ]))` is `E(k₁)`, then each later
operand's declarations not already present, in the operand's own order. This
is exactly what `splice` did, so a positional binding is unchanged. Layout
assigns each `Uniform`/`Buffer` leaf its slot in the composite's list by
identity. It never declares anything: a leaf whose identity the composite has
not declared is a bug in the merge, and layout panics on it.

**Tabulations.** The table merge is unchanged: one identity, one `Arc`, and a
disagreement panics.

**Placeholders and binders.** An open fold index is a `Piece` leaf. Sharing it
between the body's uses is exactly right: it is one index. `over` lays its body
out before closing over it, so a binder is still chosen with the whole body in
view.

**`no_std`.** The same lazy path. A layout is published once, by one atomic
compare-and-swap (`once_cell`'s `OnceBox`), which needs atomics and an
allocator but no lock. Two threads racing on an unbuilt layout may both build
it; it is a pure function of the term, so either is the layout. A build that
panics publishes nothing, and the next reader builds again. Laying a layout out
eagerly instead would keep every prefix of a chain alive, Θ(N²) nodes for N
applications.

## What is not a concept

- **A copy of an operand.** No combinator copies a graph.
- **A shared store.** The deferred note proposed one process-global arena that
  every kernel indexes. Sharing by handle gives the same "copies vanish"
  without a global, a lock or a garbage question. The `KernelStore` stays what
  it is: names, which are an optimization boundary (composition-is-linking
  §1), which sharing is not.
- **Structural interning at construction.** Two equal terms built twice are
  not merged when they are built (L2). Hashing at every combinator is the cost
  this removes, and the arena and the e-graph already intern.

## Pass 3: the code

- `KernelData` holds a `Term`, either `Piece(Rooted<ExprData>)` or
  `Apply(Op, Vec<Kernel>)`, beside the merged `Environment` and table. The
  laid-out `Rooted` is a once cell filled by `layout`, which already holds
  the value for a `Piece`.
- `layout` is one iterative post-order walk over handles, memoized by
  allocation. A `Piece` is spliced with its slots remapped, and an `Apply`
  pushes its op over its laid-out operands. It is iterative because a chain
  of thirty thousand `add`s is a valid kernel.
- `Drop` for a term is iterative too. Dropping a deep chain of `Arc`s
  recursively overflows the stack, which a copied graph never had to worry
  about.
- `root()`, `dag()`, `rooted()` and `parts()` read the layout and keep their
  signatures. Their readers are unchanged.

**Tests are the laws:** `an_operand_used_twice_is_laid_out_once` (L2),
`a_kernel_is_laid_out_once` (L3), `composing_walks_no_operand` (L4: a deep
chain builds in linear time, with a node-count bound, not a timing), and
`declarations_keep_the_receiver_then_operand_order`. L1 is the rest of the
suite, which lays kernels out and compares what they compute.

## Stage 1: no arena from a kernel

**Status:** done, as `docs/compiler/2026-12-14-one-term-two-phases.md` U0–U6
(2026-12-14). No public API maps a kernel to an `ExprArena`: a term enters an
arena by `ExprArena::splice_term(k.term())`, a pass's own boundary, and
readers take a `Term`. That plan's optional U7 (an opaque `ExprId`, deleting
`ExprNode`) is not done. The inventory and staging below are the record of
how it was planned.

JP, 2026-12-14: *"please finish removing that api. they can't have it if they
do ask for it."* `Kernel::parts()` and `Kernel::linked_parts()` go, and so does
the `(ExprArena, ExprId)` form a kernel carries for them. A kernel has one
spelling: its term, laid out as `Rooted<ExprData>`, with its declarations and
tables.

### What the readers want (inventory, 2026-12-14)

There are 195 call sites, and 25 of them are production code. They fall into
three groups.

- **55 inspect a fact.** The facts are: the root's kind (a `Ref`, an `Apply`
  and its key, a fold's header); whether any node is a given op; reachable
  node count; `subtree_eq`; `known_range`; `free_index`; `names_a_kernel`;
  and the declarations, `buffers()` and `uniforms()`.
- **129 feed an `ExprArena`-taking function.** The big ones are
  `key::canonical` (31), `optimize_runtime_arena` (24),
  `compute_arena_variance` (13), `ExprArena::splice` (8), `emit::compile`
  and `legalize` (4 each), and `expand_refs_owned`, `link` and
  `KernelKey::of` (3 each).
- **11 take an owned arena** to keep as a fixture or a corpus entry.

### The meaning of each replacement

- **A fact about a kernel is a fact about its term,** so it is asked of
  `rooted()`/`root()`. Every inspection fact above already has a `Dag`/`Node`
  answer except `free_index` and `known_range`, which are read off the
  `Node`'s fold header and its children. They get `Node` methods with the
  arena's meaning, and the arena's versions are what they are checked
  against.
- **Linking is `Kernel → Kernel`.** `⟦link(k)⟧ = ⟦k⟧` with every `Ref` and
  `Apply` resolved. A reader that wanted `linked_parts()` for a fact asks
  the linked kernel for that fact. A name has no derivative and declares no
  buffer, which is why those readers link first.
- **A key is a fact about a kernel.** `canonical`, `composition_key` and
  `KernelKey::of` take the kernel. `link_signature` already computes the
  canonical form once per kernel.
- **A pass over kernels takes a kernel.** `optimize_runtime_arena`,
  `compute_arena_variance`, `legalize`, `emit::compile` and the applications
  pass get an entry that takes `&Kernel`. Each converts the term into its own
  working arena inside the pass, at the pass's own boundary. The arena is the
  optimizer's and the emitter's working representation
  (`2026-09-09-exprarena-on-dag.md`), and it stops being a second spelling
  of a kernel. Retiring it from those stages altogether is that plan's
  Stage D, a separate decision.
- **Splicing a kernel into an arena** (`kernel!`'s `staged` emission,
  `ExprArena::apply`, `Bits::build_word`) is building the arena from the
  term: `ExprArena::splice_rooted(&Rooted, &Environment)`.
- **An owned fixture** keeps the `Kernel`. A kernel is cheap to clone and is
  the thing the fixture describes.

### Staging

Every PR is stacked, and each one leaves `parts()` with fewer readers:

1. **pixelflow-ir:** `Node::free_index`/`known_range`; `Kernel::linked`; keys
   and variance take kernels. The crate's own readers move: `at`, `over`,
   `by_ref`, `admit`, the store, the passes' tests.
2. **pixelflow-search:** an `optimize_runtime(&Kernel, shape)` entry, and the
   applications pass takes kernels.
3. **pixelflow-codegen:** the JIT cache and `compile`/`schedule` take the
   kernel.
4. **pixelflow-core and pixelflow-compiler,** including the macro's splice.
5. **pixelflow-graphics, pixelflow-pipeline, core-term and the runtime
   examples.**
6. **Delete `parts()`, `linked_parts()` and the arena form.**
