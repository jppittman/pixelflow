# Work over a finite support

An axis names a position in a finite domain at a particular lexical site.
The schedule supplies its cardinality. A frame uniform can change the values
in that domain without adding an axis. A coordinate and a reduction index
obey the same support laws.

- A variable reads its singleton support. The support of a pure application
  is the union of the supports of its inputs. Closing an independent fold
  removes its bound index from the value it returns.
- A rectangular support S has one cell for each tuple of its axes. The empty
  product is one. An empty axis contributes zero cells. A missing extent
  or unrepresentable product cannot justify a storage offer.
- Support gives the size of a reusable result. Actual work still depends on
  traversal. An inline reduction pays for all body visits and its combines.
  A table pays for its producer on the projected domain, storage and a
  read at every consumer visit. No candidate earns reuse before lowering.

For a sum of u(x,i) times v(y,i), frame extraction can project either
factor or both. Storing both needs WN and HN cells. An expression that
depends only on i needs N cells. Once any projection is proved, the
extractor removes the inline fold from the frame's choices. Prices rank
the remaining layouts, including storing an enclosing result. The
consumer still traverses the original fold in order.

The restriction applies only to the frame that supplied the proof. A
changing trip count, an unsupported binding domain or a lack of exact
addresses can leave a fold without a projection. That fold stays available
inline. A selected enclosing result can make a projection unreachable.
Only surviving tables are allocated.

The current buffer ABI has two dimensions. A table's first coordinate
is the zero-based ordinal j of the fold. Its optional second coordinate
is the pixel ordinal p. The producer reconstructs the original index as
lo + j * stride and the original coordinate as p + 1/2. Gathering floors
the consumer's pixel center, recovering p exactly under the address limit.
Each recipe is closed before it can become a kernel. Substituting its
inputs back must recover the normalized source. An inner fold remains a
scope boundary. A shadowed slot cannot justify rewriting a different binder.
A fold beneath an unresolved derivative has no projection, even when it is
also read outside it, because a table read cannot be differentiated.

## Compilation and collapse

On the CPU a nonempty lattice bakes a field by compiling it and collapsing
the returned manifold. Compilation selects any one-dimensional product or
index tables. An empty lattice preserves its extent and needs no code.

The frame planner can assume pixel centers. A plain manifold instead learns
the origin at collapse. Its projected table uses integer ordinals on the
first axis. On the second axis the producer starts at zero for index samples
and one half for pixel samples. Each uniform binding keeps a separate lazy
snapshot for each origin. Bands share the snapshot. Arbitrary points and
regions outside the proven rectangle use the unrestricted compiled field.

The compiling thread keeps the last buffer-free reduction plan for the same
immutable kernel, extent and argument layout. Recompilation creates fresh
snapshot slots. Changing bindings cannot reuse the last frame's samples.

See [the operation matrix](2026-12-22-expression-cost-is-a-matrix.md)
and [the compiler paths](../COMPILER_PATHS.md).
