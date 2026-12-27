# Executable word keys across e-class members

[Runtime search](../../pixelflow-search/src/runtime/alternatives.rs)
offers exact, executable word expressions before ordinary saturation. The
[proof](../../pixelflow-search/src/egraph/quotient/keys.rs) works on
parallel bits of integer words. The existing shared extractor chooses a
complete program with its target prices. Source expressions remain
available. The [joint coordinate proof](2026-12-25-joint-coordinate-classes.md)
addresses spatial storage separately.

## What counts as the same cut

A cut is an eager circuit of integer XOR, AND and OR. Inputs are the
canonical classes of explicit word boundaries or integer literals. Zero
and all-ones literals also have one truth value across all bit positions.
A separate slice per bit would be needed to treat an arbitrary other
literal as a constant, so it stays a free atom here.

One packed word covers every assignment of at most five input bits,
using the same columns as [demand projection](../../pixelflow-search/src/runtime/tiles/cofactor.rs).
The proof ranges over all assignments independently, even when a caller
supplies correlated values. A sampled or restricted equality cannot
justify a new global union. Shifted bits, arithmetic, real addition,
lazy selection, cyclic interiors, ambiguous interior classes and wider
cuts remain opaque or decline the offer. The compiler never builds a
truth table of the whole program.

## Two ways to compose proofs

Write a sufficient key as a matrix of binary rows on the bound inputs.
Equivalent members with identical input classes and identical complete
bit slices can use any chain of invisible translations from either key.
Their common key has the intersection of the two row spaces. For
different demanded outputs, each reader must agree. The joint key spans
both sets of rows. A direct reader of a bound input adds its unit row.
Only readers reachable from the current root enter that demand.

For example, keys `(a XOR b,c)` and `(a,b XOR c)` each have four
values. If they suffice for the same output, the intersection needs only
`a XOR b XOR c`. Adding a live reader of `a` returns the joint key to
four values. Removing that reader makes the two-value key sufficient
again. The implementation also finds invisible translations directly
with packed Boolean differences, including through nonlinear gates.

## From a key to a witness

Reduce the key rows over GF(2). Put each resulting key word in its pivot
input and set every free coordinate to the zero word. The representative
has the same key because the matrix on pivot columns is the identity.
Re-evaluate the original residual on these words. Retain individual and
joint candidates so the ordinary DAG price can account for other live
work. A key with fewer values may require more arithmetic.

[Tests](../../pixelflow-search/src/egraph/quotient/keys/tests.rs) check
all 65,536 Boolean functions of four inputs, the reachability of a second
reader, rejection of unsupported proofs and a 64×64 word expression
whose selected implementation changes with the XOR price. The tests
establish legality and price sensitivity. They give no frame timing.
