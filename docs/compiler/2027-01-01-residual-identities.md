# Residual identities at construction

Two assignments to bound inputs have the same identity when every completion
of the free inputs gives the same result for every reader. Another reader
refines this partition. An input varies exactly when changing it alone can
cross a block boundary.

At a bitwise gate, compose the children's functions on shared producer IDs.
Each bit position sees the same Boolean function. A reduced ordered decision
diagram names every residual by its two cofactors and its tested variable.
A test disappears when both cofactors agree. At every surviving test their
XOR is a nonzero Boolean derivative under the path to that decision. Reading
the surviving variables therefore finds support in one traversal. This works
before search, including inside a fold endpoint.

The innermost three variables fit in a truth byte. On that byte the subset
transform over GF(2) gives the coefficients of the multilinear polynomial.
Column j has a one in each row whose index contains j as a bit subset.
The compiler evaluates this matrix on all 256 bytes with the existing
`BitMatXor` folder, four bytes per call, once. A variable survives iff a
nonzero coefficient names it. Every further variable adds ordinary decisions.
There is no fixed arity limit. First use keeps independent products together even when their
inputs were declared in separate tables. The packed truth byte retains
a canonical column order. Diagram size can still be exponential. A reader
may spend 256 memoized cofactor pairs plus 16 per source operation on a
proof. Exhausting that allowance declines the rewrite and preserves all
structural ports. A partial diagram never authorizes a substitution.

For a joint cut, visit the free decisions first. The remaining functions of
the bound inputs form an observation tuple shared across readers. Agreement
on this tuple is necessary and sufficient for residual equality. Identical
observations share a wire and a complement carries the same information.
The code may contain redundant bits. Word search tries groups of producers
that share readers. Guards existentially quantify opaque inputs by joining
the two cofactors with OR, and execute only the surviving tests at bind time.

An irrelevant port can be fixed to any value of its sort. Rebuild that
residual before scheduling so every remaining read is in scope. A projection
reuses its producer. Literal-only operations stay with the constant folder.

Outside this finite domain, retain the operator and its ordered producer IDs.
Structural equality is sufficient evidence of equal residuals. Distinct
opaque producers can be correlated, so this quotient may distinguish more
assignments than the semantic minimum. Coordinate masks and captured inputs
describe the surviving program. A mask alone cannot identify a producer.

## Contramap and arithmetic readers

For a reader `f` and input map `g`, the residual of `f.at(g)` observes
`f(g(input))`. Two inputs are equivalent if their images under `g` belong
to the same class of `f`. A coordinate mask cannot reconstruct this relation.
For example, substituting the same producer for both coordinates of
`select(p, exp(x), exp(y))` makes both arms identical and drops `p`.
Substitute producer identities before projecting the remaining ports.

For a comparison mask, an outer select can also compare its arms under
each choice of that mask. When the arms agree on the true side, the false
arm works everywhere. The symmetric rule holds on the false side. This
comparison walks matching arithmetic operations without evaluating them,
changing operand order, or assuming real-number laws for floating point.

When the entire result is bound, a unary reader can stay in the decoder.
For `exp(x+y)` the key is the computed sum. For `exp(x*y)` it is the product.
Equal keys suffice even if rounding maps different keys to the same output.
With only x bound, both readers retain y as a free input.

The same port map carries value and schedule demand back to sources.
A step hides its local binder and accumulator. An endpoint promotes a
value read to a schedule read. A nested endpoint reading the accumulator
also depends on the initial value and prior steps.

## The product observed by a reader

A producer denotes a value computed from the input assignment. Its identity
is the interned term in a single declaration environment. A reader is a
function of a tuple of producer values. Operands can repeat, so the reader
retains the operand order and reads a shared producer through one port.
Constants are part of the reader. A fold distinguishes its seed, its scoped
step and its bounds even when two roles use the same expression.

Composition interns the reduced reader on its actual operands. For any
assignment, replaying the reader on its projected tuple must recover the
original value. Agreement on the tuple implies agreement on the result.
This gives a sufficient quotient. The product can distinguish more classes
than an opaque arithmetic operation can distinguish.

For a chosen set of bound inputs, replace each mixed port by its own
residual, retaining a closed bound producer as a single port. A port
depending only on free inputs supplies no information about the bound
assignment. Rebinding the resulting ports to their producers is the identity.
Projecting the distinct ports onto axes gives placement. Projecting onto
declarations gives captures. The role of a port determines whether it
also contributes to schedule demand. These projections can forget identity,
so none of them can be used to reconstruct the product.
