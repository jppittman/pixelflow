# Factoring as a projection on ordered ports

The two products in $xy+zx$ already expose everything the matcher needs.
Let $L$ and $R$ have one row per input port and one column per canonical
operand class. Each row is one-hot. With columns ordered $x,y,z$,

$$
L=\begin{bmatrix}1&0&0\\0&1&0\end{bmatrix},\qquad
R=\begin{bmatrix}0&0&1\\1&0&0\end{bmatrix},\qquad
G=LR^\top=\begin{bmatrix}0&1\\0&0\end{bmatrix}.
$$

All matrix operations below are over $\mathbb F_2$. The one at $(0,1)$
identifies $x$ as the common producer. This works because each comparison
has at most one common nonzero column. The implementation stores the column
index, so one dot product lowers to one canonical ID comparison. The four
entries fit in four bits.

## A legal match is a fixed point

Choose an orientation $(i,j)$, and reorder the four ports into the rows

$$
W=\begin{bmatrix}L_i\\ L_{1-i}\\ R_j\\ R_{1-j}\end{bmatrix}.
$$

Factoring is possible for that orientation exactly when
$[1\;0\;1\;0]W=0$, subject to the operator law, types and scopes.
This is the repeated-variable constraint in the left-hand pattern.
For a pair of multiplication nodes under an addition, the examples below
assume the applicable distributive and commutative laws. For a
noncommutative product only orientations justified by the corresponding
left or right law are available.

Define a map that selects the three inputs and a map that duplicates the
common one.

$$
S=\begin{bmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\end{bmatrix},
\qquad
D=\begin{bmatrix}1&0&0\\0&1&0\\1&0&0\\0&0&1\end{bmatrix}.
$$

Then $SD=I_3$, so $P=DS$ satisfies $P^2=P$. Its image is exactly the
subspace with equal first and third rows. Equivalently,

$$
G_{ij}=1 \iff PW=W.
$$

This is an **oblique projection**. It copies the first occurrence into the
second. No averaging or division by two is involved. On a legal match $SW$
retains every independent input and $DSW$ reconstructs the four original
ports. On a failed match $PW$ would change a producer. Reject that match.

For $xy+zx$, $SW$ is the triple $(x,y,z)$. The right-hand template consumes
that triple, making $t=y+z$ and then $x\,t$. The e-graph joins the result
with the original sum. Existing readers of either product keep their
producers. The projection handles the bindings. Distributivity justifies
the change of operators, and the cost model decides whether the result is
worth using.

## All the control bits can stay in the field

Flatten $G$ in row-major order to bits $g_k$. The predicate for any match
and the selector for the first match are

$$
m=1\oplus\prod_k(1\oplus g_k),\qquad
s_k=g_k\prod_{\ell<k}(1\oplus g_\ell).
$$

For $xx+xx$ every entry of $G$ is one. Parity would return zero. These
formulas give $m=1$ and $s=(1,0,0,0)$. A nonzero check and a trailing-zero
count implement the same selector. Let $W_0$ be the unpermuted four ports,
and $Q_k$ the permutation for match $k$. For $m=1$ the three input rows are

$$
B=\bigoplus_k s_k S Q_k W_0.
$$

This is a contraction with a one-hot selector. It uses no dense matrix,
whole-program polynomial expansion, learned features or fractional
programs. With $m=0$ there is no action. Products are specified by their
actual operand classes. This selector implements the default tie order.
For general weights the matcher streams one legal binding for every set
bit of every matched pair. The [exploration matrix](2026-12-22-search-decision-matrices.md#scheduling-legal-bindings)
ranks that stream. The binary selector then identifies the winning edit.
The present ranking uses checked integer arithmetic. The port contraction
uses GF(2).

## Implementation and scope

The reference [Factor](../../pixelflow-search/src/math/algebra.rs) computes the four bits,
selects the matched ports and toggles each port index to select the other
operand. Its unit test covers all 256 assignments of four ordered ports to
four classes, comparing against explicit one-hot products and the prior
orientation order. [The graph](../../pixelflow-search/src/egraph/graph.rs)
uses the same factor shape for preview and commit. A non-product member
rejects that member alone. In particular, a leaf before an equivalent
product must leave the product visible to the matcher. The ordinary
[declaration matcher](2026-12-23-rewrite-declarations-as-matrices.md#dispatch-after-the-extractor-refactor)
tests the four orientations against the repeated-variable constraint and
passes each successful binding to the scheduler. The reference supplies
an independent check in tests. The historical
incremental index subscribed to failed probes as well as successes. That
index has yet to be ported to this search lifecycle.

These matrices encode references. PixelFlow's expression algebra supplies
the distributive law. No property of bitwise XOR is imposed on a shader's
numeric sum. [Lattice factoring](../codegen/2026-10-15-a-schedule-is-a-factorization.md)
uses another projection, from the evaluation domain onto the axes a value
depends on. A rewrite can expose such a value. Whether to share it across
rows or columns is a [schedule cost](2026-12-22-expression-cost-is-a-matrix.md)
question.
