# Rewrite rules are kernels

**Status:** `Proposed` for the compiler (**no rule families in production yet**). The [two-moons experiment](#two-moons-with-no-weight-sweep) runs in Python and [native PixelFlow](#native-packed-training). The wiring matrices below describe per-match port edits for point rules, not matrix rule families over an algebraic normal form; see [Rule families from algebraic normal forms](2027-01-01-rule-families-from-anf.md).

**Created:** 2026-12-23

**Verified against:** `99fb643da7c3411c2d3f490f3258679ed977f4a5`

A rule describes a family of transformations. A match supplies the
parameters. **Treat the legal matches as a finite domain and run a PixelFlow
kernel over it to choose the next rewrite.** Can we make that choice before
building all the replacement expressions?

The query describes the current program and the remaining search budget.
Each key describes a rule and its bindings. The corresponding value is a
factored edit. Hard attention ranks the matches. The e-graph checks and
applies one edit, then the next query sees the new state. The search
driver [runs until the budget or the matches are exhausted](#when-search-ends).
Training changes bits of the selector according to which decisions led
to faster programs.

The proposed scorer, selector, loss and weight update are all circuits
over $\mathbb F_2$. **Keep the circuit factored throughout.** No step
requires floating point, a continuous relaxation or expansion into
algebraic normal form (ANF). The same Boolean difference operation answers
two questions.

- Which prediction bits would change if we rewired these operands?
- Which attention weights would change this pair’s ranking error?

Both answers are exact for the specified circuit. Whether the predictions
track execution time, and whether computing them saves compile time, are
experiments for [bounded saturation](../research-problems/2026-10-15-the-egraph.md).

## Start with the factorization we have

Over Boolean inputs, each output bit of a specified finite function has a
unique multilinear polynomial modulo $x_i^2=x_i$. A typed DAG already
presents a factorization. Retain primitive nodes with their bit semantics,
ordered ports, sharing and scopes. Composing circuits by connecting wires
avoids listing monomials, even for an operation as large as FP32 addition.

Keep three meanings separate.

| Object | What its bits describe |
|---|---|
| Function | The result for each legal input |
| Implementation | A particular DAG computing that function |
| Predictor | A preference among legal moves from this DAG |

Equivalent implementations can run at different speeds. A predictor given
only the function would have to tie them. The dictionary of **actions** is
the actual rule vocabulary instantiated at legal matches. Learned parameters
can change preferences. Only the [optimizer laws](../DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
can justify a rewrite. Encoding FP32 addition as a Boolean circuit gives no
permission to reassociate rounded sums.

**A gate equation defines a result. It leaves the instruction choice to
the compiler.** Keep an unsigned comparison as a comparison in the typed
DAG. Its GF(2) circuit below specifies the answer for every input. The
backend can emit one native integer compare whenever that gives the same
bits. This applies to the training loop as well as the deployed selector.

Follow the [finite arithmetic ruling](../language/2026-12-22-arithmetic-is-finite.md#0-the-rulings).
Here $\oplus$ is XOR and juxtaposition of bits is AND. Use OR of ANDs for
reachability so two paths cannot cancel. The gate $a\lor b$ can itself be
implemented as $a\oplus b\oplus ab$. Scores and counts are unsigned bit
strings. Their ordering comes from a comparator circuit. The field has no
compatible order.

## A family of wiring matrices

Let $W$ have one row per ordered operand port and one column per available
producer. A one identifies the producer wired to that port. Keep the operator,
type and scope of each consumer alongside the matrix. Two uses of the same
producer occupy separate rows.

For $t=a+b$ and $u=t+c$, the rows in order are the left and right inputs
of $t$, then the left and right inputs of $u$. The columns are $a,b,c,t$.

$$
W=
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&0&1\\
0&0&1&0
\end{bmatrix}.
$$

**Commutativity.** An elementary interchange of rows $i,j$ of the identity
gives $P_{ij}=I\oplus dd^\top$ with $d=e_i\oplus e_j$. Left multiplication by $P_{ij}$
swaps the corresponding input ports. The matcher supplies two ports of the
same commutative operation. An arbitrary pair of rows has no such guarantee.

**Associativity.** Select the old rows in order $(2,4,1,3)$. The wiring
changes from $[a,b,t,c]$ to $[b,c,a,t]$. Now $t=b+c$ and $u=a+t$.
This permutation acts on **references**. Reusing the old numerical value of
$t$ would give a wrong answer. If another reader still needs $a+b$, preserve
the old producer and price the new one. This two-node permutation alone is
then insufficient.

**Distributivity.** Replacing $xy+xz$ by $x(y+z)$ can change both operators
and the live node set. In a fixed XOR dictionary of the terms $xy,xz,x(y+z)$,
the vector $(1,1,1)$ is a relation over $\mathbb F_2$. Toggling it takes
$(1,1,0)$ to $(0,0,1)$. That identity says nothing about whether either old
product remains live elsewhere. A structural edit must account for the actual
readers. Use explicit additions, retirements and rewiring when dimensions
change.

For a fixed layout and a linear edit, let $x$ encode the wiring and let
$T_m$ be the transformation at match $m$. Think of the family as a tensor
indexed by match, output coordinate and input coordinate. A one-hot vector
$s$ selects one slice.

$$
T(s)=\bigoplus_m s_m T_m,\qquad x'=T(s)x.
$$

For more general edits the value is a checked edit description. Select
its index and invoke its constructor once. In both cases, the match
identifies the rule, direction, location and bindings. We never need to
store the tensor. For compatible layouts, a sequence acts as
$T_k\cdots T_1x$. Recompute eligibility after each step. A later binding
may only exist because of an earlier rewrite.

## Hard attention over legal matches

Use one attention query per decision. For a search state $S$, define
$q=Q_\theta(S)$ and $k_m=K_\theta(S,m)$ as bit vectors. The query can read
the current witness, target, lattice and remaining budget. A key can read
the rule, its matched producers and their ordered uses. Encode the DAG
directly. A shared encoder can fold over typed nodes in dependency order,
with a separate input for each operand role. Include a constant one in
each vector to permit biases.

For a concrete trainable encoder, concatenate the input bits and a one
into $v$. Each output bit can be a gate
$(a^\top v)(b^\top v)\oplus c^\top v$ with learned bit vectors $a,b,c$.
Stack these layers by wiring their outputs into the next layer. This lets
the encoder learn interactions without enumerating the possible monomials.

A first model learns one bit matrix $A_b$ per score bit. For $B$ bits
numbered from least significant bit zero, compute

$$
h_b=A_b^\top q,\qquad
z_{m,b}=h_b^\top k_m=q^\top A_b k_m,\qquad 0\le b<B.
$$

All three products use XOR reductions of ANDs. Compute $h_b$ once for the
query, then reuse it across matches. Each dot product gives a **parity
bit**. Together the bits form a learned ranking code $z_m$. The model has
to learn the significance of those bits. A parity bit alone cannot tell us
how many features agree.

### Ordering stays inside the circuit

We can totally order the elements of $\mathrm{GF}(2^B)$ by choosing a
basis and comparing their bit encodings as unsigned integers. That choice
is part of the meaning of a cost. The irreducible polynomial used for
field multiplication does not choose a cost order.

Even without overflow, the arithmetic matters. On two bits, `00 < 01`.
Add `01` to both in the field and the result is `01 > 00`. Add it with
integer carries and the result is `01 < 10`. In fact, translating any pair
of distinct field elements by their XOR exchanges them. No total order
can survive every such translation. We can still implement the chosen
comparison, counting and saturation entirely with GF(2) gates.

Compare unsigned codes from the most significant end. One implementation of
the predicate $L(a,b)$ meaning “$a$ is cheaper than $b$” is

$$
L(a,b)=\bigoplus_{i=0}^{B-1}
 (1\oplus a_i)b_i
 \prod_{j>i}(1\oplus a_j\oplus b_j).
$$

Only the highest differing bit can contribute. Share the prefix equalities
or use a comparator primitive with these semantics. To select between two
bit strings $x,y$ given a predicate $p$, use $y\oplus p(x\oplus y)$.
Use these gates to carry the winning score and index through a reduction,
breaking equal scores by a stable action key. Mask eligibility separately
so even a legal maximum score can win against an illegal entry. The
winner produces the one-hot $s$ above.

This is hard attention. The value selected by the query is the **edit**.
The selector can run without constructing each edit's output. It still
pays for matching, key construction and the reduction.

### When search ends

**The learner has no STOP action.** It ranks legal rewrites even when
every score is the worst representable value. The driver counts committed
rewrites and reports one of two normal outcomes.

- **Budget exhausted.** Once the requested number of rewrites has committed,
  return before querying the selector again. A zero budget skips selection.
- **Matches exhausted (quiescence).** Budget remains, but no eligible match
  changes the current graph. Report the number of commits and the unused
  budget. This includes an empty match set.

Revalidate each match before applying it. Record a stale or ineffective
attempt and try the next ranked match without spending a commit. After
a commit, discard the old matches and query the new graph. Surface errors
and safety-limit violations separately from quiescence.

Keep the incumbent available for extraction throughout exploration. A
rewrite can leave the best known program unchanged and still enable a
later improvement.

### Let the compiler choose an implementation

The [primitive contract](../language/2026-12-22-arithmetic-is-finite.md#4-the-primitives)
lets the schedule price equivalent implementations. In every row, keep
the same result type and the same training objective.

| Required output | Possible machine implementation | Condition |
|---|---|---|
| One bit of a dot product over GF(2) | AND, population count, take the low bit | Reduce exactly the contracted dimension |
| Unsigned order | Native integer comparison | Preserve width and unsigned interpretation |
| Number of errors | Population count and integer addition | Count examples for one decision and fit the total |
| Saturating cost sum | Ordinary integer add | Prove overflow impossible, otherwise saturate |
| Independent changes in packed edits | Word XOR and AND | Preserve the mapping of bits to edits |

In particular, a word can hold one unsigned score or one bit from each of
many scores. The latter layout needs independent comparisons across bit
planes. A single integer comparison of those packed words would answer a
different question. Include layout conversions in the schedule cost.

## Score a match without constructing the replacement

There are two ways to supply information to the selector. It can predict
a rank directly from a match key. When a proposed edit has coordinates in
the incumbent's circuit, it can also use the exact change in a predicted
cost word $C(x)$ as input. Keep the two measurements separate.

For a low-rank edit $T=I\oplus UV^\top$, the input change is
$\delta=U(V^\top x)$. At a linear readout with row $g^\top$, the output
change is exactly

$$
g^\top\delta=(U^\top g)^\top(V^\top x).
$$

For example, a swap of ports $i,j$ reading producers $a,b$ toggles the
two old and two new edges. For a linear bit $y=\bigoplus_{p,r}G_{pr}W_{pr}$,
its change costs four lookups and three XORs.

$$
\Delta y=G_{ia}\oplus G_{ib}\oplus G_{ja}\oplus G_{jb}.
$$

This vanishes for repeated operands. The model must answer queries for
absent edges as well as present ones. The coefficients can be generated
on demand. The four lookups are sufficient for this linear stage alone.

### Exact changes through nonlinear gates

Introduce a switch $u$ for the whole match. The path $x(u)=x\oplus u\delta$
has two endpoints. Its Boolean difference gives the bit mask

$$
D_u C=C(x)\oplus C(x\oplus\delta),\qquad
C_{\mathrm{new}}=C(x)\oplus D_u C.
$$

Compare the reconstructed word with the old one using $L$. The mask carries
no sign. For example, toggling the low bit can change two to three or
three to two.

Cache each gate's original output. Propagate changes from the affected
inputs through their consumers, combining all changes at a shared gate
before visiting its readers.

$$
\begin{aligned}
\Delta(a\oplus b)&=\Delta a\oplus\Delta b,\\
\Delta(ab)&=b\Delta a\oplus a\Delta b\oplus\Delta a\Delta b.
\end{aligned}
$$

When both inputs go from zero to one, only the last term detects the
change. These identities follow by substituting the changed inputs into
each gate and XORing the original output. Induction over the DAG gives
the exact result, including reconvergent paths. This is forward propagation
of finite differences. A single reverse pass of linear sensitivities cannot
in general recover those interactions.

For a batch, put one independent edit in each bit position of a packed
word and broadcast the incumbent's gate bits. The same identities evaluate
one change per lane. Thus 64 edits fit in 64 bits per Boolean wire, for
example two 32-bit lanes. Keep separate planes for the bits of a cost word.
Carry propagation and comparisons run **between planes** for each edit.
Keep unrelated edits from carrying into one another.

This avoids adding replacements to the e-graph when the edits share a
circuit layout. The affected region could still cover the entire model.
If a new producer has no coordinate, mark the difference unavailable,
count that case and use an explicit preview when an exact prediction is
required. Never assign zero cost to a missing coordinate.

## Known equalities give sparse coordinates

Work over $\mathbb F_2$. Fix a snapshot with $n$ formal alternatives in
$c$ nonempty e-classes.
Let column $i$ of $Q$ be the unit vector for the class of alternative $i$.
For each class choose a representative $r$ and take the columns
$e_i\oplus e_r$ for its other members. Collect these columns in $N$.

Each column sums to zero within its class. Conversely, any vector whose
coefficients sum to zero in each class is reconstructed by using its
nonrepresentative coefficients as the weights of these columns. That gives
a basis of $\ker Q$ with $n-c$ columns. Equivalently, keep a spanning tree
of equalities per class. Extra proof edges can still be valuable for credit
assignment.

For alternatives with a defined denotation, let $D$ be the formal linear map
whose columns give their meanings in a common encoding. Soundness gives
$\ker Q\subseteq\ker D$. There may be further relations the e-graph has yet
to discover. We never need to build $D$.

For a current member $r$ and a legal replacement $i$, flipping the
coordinate pair $e_r\oplus e_i$ moves the one-hot selection from $r$ to
$i$. Use that pair as the input difference to the same circuit. A sum of
such directions preserves class **parity**. Three selected members have
the same parity as one, so the selector must still enforce exactly one
choice per demanded class. A [witness](../../pixelflow-search/src/egraph/witness.rs)
must also include its dependencies and be acyclic. An e-class may legally
contain a reference to itself even when choosing that member would be cyclic.

## Compile the rule over its matches

One declaration can describe the typed pattern, side conditions, parameter
bindings and structural change. For a fixed snapshot, treat the table of
eligible bindings as the lattice. A candidate index identifies one row.
Reading a score pulls the match inputs and cached gate bits referenced
by that edit.

| Boundary | Responsibility |
|---|---|
| [Rule and matcher](../../pixelflow-search/src/egraph/rewrite.rs) | Establish applicability and bind the parameter slots. Preserve the rule's algebraic preconditions. |
| [Search](../../pixelflow-search/src/egraph/intent.md) | Keep graph identity, detect stale matches, apply admitted actions, restore congruence and validate complete selections. |
| [Cost evaluator](../../pixelflow-pipeline/src/circuit_eval.rs) | Supply the incumbent's circuit state. Screen each binding and rescore shortlisted implementations. |
| [Compiler and schedule](2026-12-22-expression-cost-is-a-matrix.md) | Factor common contractions, choose batching and price setup, packing, reads and reuse. |
| [Training and measurement](../../pixelflow-pipeline/intent.md) | Learn from legal implementations and measured outcomes. Track prediction error and total search expense. |

A consumer can request a single score, a batch, or a reduction that returns
the best eligible match. If canonicalization already identifies two orders,
discard the duplicate before pricing it.

Compile a family once for a supported batch layout, then bind the current
tables. The rule supplies the transformation. The compiler can hoist a
shared factor across matches, reuse producer summaries and vectorize across
candidates. Derive both materialization and screening from the same edit
so that a change in operand order cannot silently change only one path.
Keep effects on the e-graph outside the pure scoring kernel. Applying two
high-ranked actions together may invalidate a premise or change their joint
cost. Revalidate and rescore the combination.

A cached estimate depends on the graph snapshot, incumbent, operand
bindings, model and target context. A new reader can change a query
even when the producer itself has not changed. Reuse an estimate only if
its dependencies still hold. Compile the scorer with a fixed baseline to
avoid recursively invoking the scorer to compile itself.

### What already exists

The [search decision matrices](2026-12-22-search-decision-matrices.md)
expose prices that control exploration and extraction. The following
interfaces are comparison points at the pinned revision. Their existing
real-valued gradients are outside the proposed Boolean learner.

- [The saturation runner](../../pixelflow-search/src/egraph/graph/runner.rs)
  can preview a predicted rewrite without changing the graph. Preview still
  invokes the rule and predicts its action.
- [The circuit model](../../pixelflow-pipeline/src/factor_pgo.rs) exposes
  `circuit_input_gradients`, `grad_a` and `estimate_edge_edits`. Its A/B/C
  channels encode some operand roles. A channel shared by several ports
  can erase the very swap being scored. Test ordered and repeated uses.
- [Circuit edits](../../pixelflow-pipeline/src/circuit_eval.rs) can evaluate
  a proposed replacement's forward embedding. [Global refinement](../../pixelflow-pipeline/src/global_refinement.rs)
  ranks alternatives by $g_c^\top(h_\mathrm{alt}-h_\mathrm{current})$.
  [SelfHostedMoveScreener](../../pixelflow-pipeline/src/self_hosted_engine.rs)
  already compiles a batched version of that dot product in PixelFlow.

The proposed extension derives the edit and its input difference directly
from the bindings. Compare against those existing paths including the cost
of preparing the bit planes.

## Learn which directions to discover

Extraction chooses among known alternatives. Exploration changes what
extraction can reach. Start at cost ten. One move exposes eight. Another
exposes twelve and enables a second move that exposes three. Keep the
ten-cost witness while exploring twelve. With one move left, the best
first action leads to eight. With two, it can be the action that exposes
twelve. The budget belongs in the query.

### Give credit to earlier choices

Record [provenance](../../pixelflow-search/src/egraph/provenance.rs).
From one saved state, try two legal first actions, then run
[matched continuations](../../pixelflow-pipeline/src/action_value/episode.rs)
under the same total budget and fixed continuation policy. Charge each
first action to its own branch. Run both continuations under the same
[exhaustion rules](#when-search-ends). Record the outcome and actual
commit count for each branch. Verify each extracted program and measure
terminal execution in integer ticks under identical conditions. Reject
failed measurements explicitly. Record tied or inconclusive comparisons
separately.

For a resolved pair, call the action with lower measured terminal cost
$w$ and the other $l$. This labels the first decision with the benefit
of its continuation, including any later rewrite it enabled. Sample
branches beyond the current winner so the model sees alternatives. Refresh
pairs when the continuation policy changes. A proof trace identifies
possible causes but can't supply these labels by itself.

### A factored backward pass over GF(2)

Freeze a batch of pairs. For each pair, let $a$ be the predicted score
of the measured winner and $b$ that of the loser. The error bit is
$E=1\oplus L(a,b)$. A predicted tie incurs an error. We want to reduce
the number of errors, so a constant score cannot win by tying.

**Which weights would change this error?** Fix the encoders and let each
entry of $A_p$ be an independent weight for score bit $p$. The two
candidates share a query $q$ and use keys $u,v$. Each plane has two uses.

$$
a_p=q^\top A_p u,\qquad b_p=q^\top A_p v.
$$

Work backward from the comparison. Cache two bits at each position.

- $H_p$ says all bits **above** $p$ are equal.
- $T_p$ says the suffix **below** $p$ of $a$ is smaller than that of $b$.

One scan from each end suffices. Start with $H_{B-1}=1$ and $T_0=0$.
Moving downward, multiply $H_p$ by the equality bit
$1\oplus a_p\oplus b_p$. Moving upward, extend the suffix comparison by
one bit using

$$
F_p=(1\oplus a_p)b_p\oplus(1\oplus a_p\oplus b_p)T_p.
$$

If a higher bit already decides the comparison, the error is insensitive
to changes at $p$. Otherwise $F_p$ decides it. Toggle the pair of input
bits by $d_a,d_b$ and XOR the old and new expressions. The complement
in the error cancels. The result is an exact **joint** response.

$$
\Delta E=H_p\left[
(b_p\oplus T_p)d_a
\oplus(1\oplus a_p\oplus T_p)d_b
\oplus d_a d_b
\right].
$$

For a change to entry $(i,j)$ of $A_p$, substitute $d_a=q_i u_j$ and
$d_b=q_i v_j$. Since $q_i^2=q_i$, the shared query factors out. With
$\odot$ denoting componentwise AND,

$$
\begin{aligned}
r_p&=H_p\left[
 (b_p\oplus T_p)u
 \oplus(1\oplus a_p\oplus T_p)v
 \oplus(u\odot v)\right],\\
D_{A_p}E&=q r_p^\top.
\end{aligned}
$$

Here entry $(i,j)$ of $D_{A_p}E$ is the error bit XOR its value after
toggling that entry alone. **Keep the two masks.** Every intersection
of an active row and an active column changes the error. One pair and
one plane give a matrix of rank at most one. The full batch can have
higher rank. There is no loop over weight flips, no alternative forward
evaluations and no ANF expansion.

#### A case where both paths matter

Take a one-bit score with $q=(1,0,1)$ and keys $u=(1,0,1)$ and
$v=(0,1,1)$. Set just the first row's first weight. Then $a=1,b=0$,
so the measured winner is ranked last. Here $H=1,T=0$. Both linear
terms vanish, leaving $r=u\odot v=(0,0,1)$.

| Active row paired with | New scores $(a,b)$ | Ranking |
|---|---|---|
| First column | $(0,0)$ | Tie |
| Second column | $(1,1)$ | Tie |
| Shared third column | $(0,1)$ | Correct |

The backward pass returns rows one and three crossed with column three.
It finds both correcting directions directly. Dropping the joint term
would say there were none.

### Find a batch improvement without a weight sweep

For example $t$ set $\sigma_t=+1$ for a current error and $-1$ for a
correct ranking. Suppress the plane index. The net number of mistakes
fixed by a single update is

$$
G_{ij}=\sum_t \sigma_t q_{t,i} r_{t,j}.
$$

The factors are over GF(2). **Count** fixes and regressions across
examples. An XOR reduction would lose pairs of votes. For a negative
vote on mask $m$, replace $-m$ with its unsigned complement $1-m$.
This adds one to every active candidate's total and leaves the ordering
unchanged. Use enough count bits and the unsigned comparator above. A
full adder on $x,y,c$ has sum $x\oplus y\oplus c$ and carry
$xy\oplus c(x\oplus y)$. Thus the counting and selection are also
factored Boolean circuits.

The prototype contracts the factors in two orders. It never builds $G$.

1. Project onto rows by summing $\sigma_t |r_t| q_t$, where $|r_t|$
   counts set bits. Select a row $i$ with the highest vote among active
   rows. Then use just the examples with $q_{t,i}=1$ to project
   $\sum_t\sigma_t r_t$ and select an active column.
2. Repeat with row and column roles exchanged. For each proposed
   intersection, count the factors that contain it with their signs.
   Keep the largest strictly positive gain across planes and directions.
3. If both projections stall on every plane, ask one remaining error
   for an intersection from its two masks. The example below chooses
   the finest active intervals. Accept only a strictly positive batch
   gain. Otherwise stop and report the remaining errors.
4. Toggle just the selected bit. With unit vectors $e_i,e_j$, the
   update is $A_p\gets A_p\oplus e_i e_j^\top$. Recompute the factors
   at the new incumbent. Fail if the loss did not fall by the predicted
   amount.

A projection uses bit planes of counters. Starting with the active mask,
visit count bits from most to least significant. Intersect with a plane
whenever the intersection is nonempty. The remaining indices tie for
the largest count. Choose the lowest index. No parameter trials are
packed into those planes.

This gives at most $2B+1$ proposed intersections per step, independent
of matrix area. Reading the factors and reducing votes still depends on
feature widths and batch size. The gains are exact. The search for a
good intersection is heuristic. A row with a poor total can contain the
best entry. Strict improvements terminate on a fixed batch. Stopping
does not certify even a one-bit local optimum.

### How far the factorization extends

For a circuit cut with incumbent values $x$, retain a joint downstream
response $R_x(d)=E(x)\oplus E(x\oplus d)$. Moving the cut backward across
a layer $x=f(y)$ means composing

$$
R_y(d)=R_x\big(f(y)\oplus f(y\oplus d)\big).
$$

Use the gate differences above to build the inner circuit. A shared
wire feeds the **same** change to every use. This backward substitution
is exact for a factored DAG. A compact representation for every possible
cut is an open question. If an encoder parameter changes several score
bits, applying the single-plane formula independently loses interactions.
The prototype trains the attention matrices with fixed encoders. Learning
the encoders and generalizing the factorization to arbitrary shared
circuits remain open. The [Boolean training proposal](../language/2026-12-22-arithmetic-is-finite.md#5-consumers)
gives the underlying difference operation.

### Two moons with no weight sweep

Run the [standard-library prototype](../../scripts/boolean_moons.py) and
its [tests](../../scripts/test_boolean_moons.py) from the workspace root.

```sh
python3 -B scripts/boolean_moons.py
python3 -B -m unittest discover -s scripts -p test_boolean_moons.py
```

This is a synthetic classification experiment. The two possible class
labels stand in for two competing rewrite actions. Sample balanced
integer half-annuli with jitter and quantize each axis into 16 bins.
Give each bin its leaf and ancestors in a binary interval tree. The
query encodes the horizontal position. Each key encodes the vertical
position in a class-specific block and a shared block. The two score
planes have $31\times93$ entries each, or 5,766 trainable bits in all.
Both start at zero. A tied score is a training error. Classification
breaks ties in favor of class zero and reports tie counts separately.

The test covers all 4,096 combinations of two four-bit scores, a bit
position and the two incoming changes. The trainer checks the predicted
loss after every accepted update. It stops on a mismatch.

Each run uses 512 training points and 1,024 test points. In the first
split, test coordinates are new but can fall in familiar cells. In the
second, reserve 51 of 256 cells before sampling and train only on the
remaining cells. Test labels never enter the update. The table pools
seeds 21 through 25, with 5,120 test examples per split. The first
column of results stops at the first projection stall. The second
allows one direction from a mistake at each stall.

| Held out | Projections alone | With the extra direction | Accepted steps per run |
|---|---:|---:|---:|
| Points | 4,687 (91.5%) | 4,977 (97.2%) | 5–20 |
| Entire cells | 4,414 (86.2%) | 4,414 (86.2%) | 7–18 |

For seed 23 on new points, the second step toggles plane 0, row 0,
column 64 using zero-based indices. It fixes 211 rankings and breaks
52. The predicted gain of 159 matches the observed drop from 256 to
97 training errors. At step eight the projections stall with 18 errors.
Five more updates leave one error. Test accuracy rises from 967 to
1,017 correct out of 1,024 over those five steps.

The extra directions can select individual cells. They helped on familiar
regions and added no correct predictions in aggregate on held-out cells.
The weakest held-out-cell run scored 736 of 1,024. These measurements
exercise a fixed representation and a small learned head. They establish
neither a speedup over another trainer nor better PixelFlow extraction.

### Native packed training

The [PixelFlow example](../../pixelflow-core/examples/boolean_moons.rs)
implements the same two-moons experiment with eight compiled word
kernels. The [reference exporter](../../scripts/boolean_moons_reference.py)
supplies raw integer coordinates, labels and expected results. No
reference decisions enter the native fit. Run from the workspace root.

```sh
set -o pipefail
python3 -B scripts/boolean_moons_reference.py |
  cargo run --locked --release -p pixelflow-core --example boolean_moons
python3 -B scripts/boolean_moons_reference.py --coverage
```

Rust packs the two coordinate bins into the low and high nibbles of
each byte. The encoder uses the [split-table lookup](../../pixelflow-core/examples/byte_tables.rs)
on each nibble to construct the interval masks. The backward pass works
directly on bit planes. For each example it stores the ranking error and
three key-block indicators per score bit, including the shared-key
interaction. A class-specific block either contributes the entire
vertical interval mask or contributes zero. Each nonempty interval path
has five memberships, so the marginal comparison can drop the common
factor of five. That simplification depends on this encoding.

The remaining kernels update the cached forward scores by XOR, count
the loss, project and reduce votes, evaluate a correction and count
correct predictions. Rust also binds inputs, routes the selected block
indices, resolves ties, identifies the first sensitive mistake and
controls stopping. A new fit starts with tied scores. The ordered list
of accepted toggles represents the trained model and can be replayed on
new inputs.

#### Which positions are occupied?

- **Sample bits.** Each of the seven output planes uses 16 words of 32
  examples. All 512 bit positions per plane are assigned. A zero bit
  is meaningful. This says nothing about execution-port utilization or
  complete occupancy of every physical register.
- **Other words.** The tally packs affected and corrected counts at
  offsets 0 and 12. Even three blocks together total at most 1,536.
  There is room to spare in a 32-bit word. The feature table includes
  a zero row to disable blocks. The projection has 31 columns, so a
  vector backend may need a partial final group.
- **Weight indices.** The coverage command unions the supports of
  $q(u\lor v)^\top$ across training examples and counts both score
  planes. Per run, 3,060–3,366 of the 5,766 coordinates could influence
  a training score. This is an upper bound on those that can change a
  ranking. Only 5–20 weights ended up set. Removing unseen indices would
  change which inputs a later fit can learn from.

#### Measured training time

Measured on 2026-12-23, Apple M2 Max, arm64 macOS, Rust 1.100.0 release.
Each of seven fresh processes timed 201 fits for each of the ten cases
per condition. The two conditions alternated. Each sample runs from zero
to the final stopping decision, including all backward passes. The table
reports the median of the seven process medians and the median of their
p95s. Input generation, parsing, compilation, reference checks and test
scoring are outside the fit timer.

| Start of fit | Fits per process | Median | p95 |
|---|---:|---:|---:|
| 512 raw integer points, including binning and encoding | 2,010 | 153.125 µs | 193.375 µs |
| Prepared interval masks | 2,010 | 148.500 µs | 188.375 µs |
| Seed 23 on new points, including encoding, 13 updates | 201 | 128.958 µs | 142.125 µs |

Median one-time kernel construction and compilation was 55.838 ms.
The shared machine showed substantial tail variation. A separate
end-to-end command check had a fit median of 167.458 µs and p95 of
643.042 µs. A separate Python 3.14.7 run of `list(fit(train))` on the
same integer points, 11 repetitions per case, took 27.469 ms median.
The roughly 179× ratio compares complete implementations. It cannot
isolate packing from language, data layout or bookkeeping.

All ten traces agreed on every selected coordinate, source, gain, loss
and stopping decision. All 10,240 held-out score pairs matched bit for
bit. The native check also covers all 32 combinations of two two-bit
scores and the label, including all six single-plane key-block responses.

### First experiment on e-graph decisions

Use [Experiment 18](../../pixelflow-pipeline/examples/exp18_action_value_rollouts.rs)
and its [hardware timing path](../../pixelflow-pipeline/examples/support/fork_bench.rs)
to compare sibling first moves from the same snapshot. The
[rollout driver](../../pixelflow-pipeline/src/action_value/episode.rs)
counts its horizon **after** the forced move. A horizon of $B$ therefore
permits $1+B$ applications. Keep the lattice, target and continuation
policy fixed. Train on the first timing window and preserve the other
for evaluation. Separate identical code, rejected results and unresolved
ties from training wins.

Make the query the pre-action graph context and remaining budget. Use
ordered matched operands and rule bindings as keys. Retain these before
converting candidates to the current floating-point move features. Test
the ranker offline first. Freeze extraction to the same production
path for both siblings. Hold out whole shader families and compare
against greedy ordering at equal total compile time, including encoding
and scoring. The current action-value path forces the final move to be
greedy, so a one-move comparison alone cannot test a new policy there.

The joint comparator response transfers to arbitrary fixed bit keys.
The three key blocks and constant path length in the moons kernel are
specific to its inputs. With varying key densities, retain each sample's
actual support counts in both projections. The experiment above has
not trained an e-graph policy or demonstrated a shader speedup.

## How to tell whether it helps

Compare the [production path](../COMPILER_PATHS.md), random legal ordering,
the existing embedding screen, direct Boolean attention and attention
with factored counterfactuals. Keep the actual target, lattice, semantic
contract and starting witness fixed. Use ordered structural inputs.
Hold out entire expression families. Let measured time supervise the
predictor without feeding it counters from an executable it hasn't chosen yet.

- **Screening.** Compare the contraction with explicit sparse edits on tiny
  circuits, including repeated inputs, a shared intermediate and a rejected
  reassociation. Require bit equality with full circuit reevaluation,
  including two changed inputs to one AND. Report how often the best
  candidate survives a fixed shortlist and how many previews were avoided.
- **Extraction.** Freeze the graph and compare the same reachable candidates.
  Include interactions that require coordinated edits. Check that extraction
  can retain the incumbent after exploration discovers more alternatives.
- **Selection.** Check the eligibility mask, one-hot selection and stable
  ties. Give every legal rewrite the maximum score and require the full
  budget whenever enough rewrites apply. Test zero budget, an empty match
  set and a rejected match followed by a successful one. Distinguish
  quiescence from budget exhaustion.
- **Learning.** Test the joint response on every small comparator input.
  Check the predicted batch gain on each accepted update. Exercise shared
  uses, ties and carries. Compare terminal labels against labels from
  immediate improvements alone.
- **Exploration.** Start from identical inputs, allow discovery and include
  the bridge example. Separate the best measured implementation encountered
  from the one selected. Report both gaps when exhaustive enumeration is
  feasible. On large graphs report only the best observed result.
- **End to end.** Sweep deterministic application limits and compare quality
  at matched observed compile times. Include matching, packing, circuit
  evaluation, validation, rebuilding, extraction and emission. Count
  refused and unsupported actions. Verify outputs and time the emitted
  kernels separately. Wall time is an experimental comparison axis. The
  compiler's deterministic budget and fail-loud ceiling remain in force.

A faster contraction only matters if it saves enough work to pay for
itself or buys better programs at the same cost. If most work lies in
matching or congruence closure, a faster scoring kernel alone may have
little effect. The [master plan](../MASTER_PLAN.md#three-different-jobs-for-learning)
keeps discovery, selection and execution as separate questions.
