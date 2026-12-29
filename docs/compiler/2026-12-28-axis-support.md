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

For a sum of u(x,i) times v(y,i), frame extraction can keep both factors
inline, project either, or project both. The latter needs WN and HN cells.
The consumer still traverses the original fold in order. These are separate
ordinary frame alternatives, alongside the original index-only projection.

The current buffer ABI has two dimensions. A table's first coordinate
is the zero-based ordinal j of the fold. Its optional second coordinate
is the pixel ordinal p. The producer reconstructs the original index as
lo + j * stride and the original coordinate as p + 1/2. Gathering floors
the consumer's pixel center, recovering p exactly under the address limit.
Each recipe is closed before it can become a kernel. Substituting its
inputs back must recover the normalized source. An inner fold remains a
scope boundary. A shadowed slot cannot justify rewriting a different binder.

See [the operation matrix](2026-12-22-expression-cost-is-a-matrix.md)
and [the compiler paths](../COMPILER_PATHS.md).
