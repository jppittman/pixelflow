# Rewrite declarations as sparse GF(2) matrices

**Status** The ordinary optimizer compiles each paired declaration once into
per-rule port index vectors (`P = DS`, `RS`). The nine computed runtime rules
retain their actions. All rules use the same proposal, legality, budget and
commit path. **No rule families, no matrix operations on expressions, and no
algebraic normal form exist in production yet** — see
[Rule families from algebraic normal forms](2027-01-01-rule-families-from-anf.md).

[Factoring as a port projection](2026-12-23-factoring-as-a-port-projection.md)
generalizes to every rule with a pair of templates. A template tells us
where each operation sits, which inputs must agree and how uses in the
replacement connect to old inputs. The ordered e-graph already supplies a
sparse representation of each input, namely the ID of its canonical class.

## Derivation

Number the occurrences of metavariables in left-to-right input port order.
A matched expression gives a wiring matrix $W$ with one column per canonical
class and one one-hot row per occurrence. Number distinct variables in order
of first occurrence. Three sparse matrices follow directly from the templates.

| Matrix | One row for each | Column with the one |
|---|---|---|
| $S$ | distinct variable | first input occurrence |
| $D$ | input occurrence | its variable |
| $R$ | output occurrence | its variable |

$SD=I$. The repeated-variable condition and the new external wiring are

$$
P=DS,\qquad P^2=P,\qquad PW=W,\qquad W_{\rm out}=R S W.
$$

A row of $P$ selects a pivot. The check compares canonical producer IDs.
For $RS$ each row is a gather from the old wiring. A literal result has
zero external input rows. It still has a literal producer. Every gate has
its own ordered incidence matrix with one row per port and one column per
producer. Operator labels distinguish a product from a sum. The right side
can create, copy or omit producers, so a single square permutation on the
old ports would be insufficient.

For example, the following rows store just the column index of each one.
Indices begin at zero.

| Rule | $P$ | $RS$ |
|---|---|---|
| Commutativity | [0, 1] | [1, 0] |
| Distribution | [0, 1, 2] | [0, 1, 0, 2] |
| Factoring | [0, 1, 0, 3] | [0, 1, 3] |
| Sine addition | [0, 1] | [0, 1, 0, 1] |
| Pythagorean identity | [0, 0, 0, 0] | [] |

Associativity keeps the variable order. Its internal incidence rows change.
Slot identity matters even when two slots have the same producer. Boolean
existence over candidate bindings uses $1\oplus\prod_i(1\oplus m_i)$,
so two matches cannot annihilate one another. A first-success walk realizes
that test and supplies an ordered witness. No dense matrix or expanded ANF
is required. GF(2) describes the wiring. PixelFlow's typed laws justify the
numeric transformations.

## Implementation

The [generator](../../pixelflow-search/src/egraph/graph/matrices.rs)
reads both sides of a [Rewrite](../../pixelflow-search/src/egraph/rewrite.rs)
in independent arenas. It resolves every input and output use directly
to the first left-hand occurrence. The factors $S$, $D$ and $R$ explain
the derivation. Only the test that checks the inventory constructs them.

The [matcher](../../pixelflow-search/src/egraph/graph/matrices/production.rs)
compiles the left side into operator tests and joins on canonical producers.
Guards and admissible permutations are part of the contract. For example,
commutativity skips equal ports, reciprocal square root admits a division
spelling, and power rules retain their literal predicates. For reverse
angle addition, the [product join](../../pixelflow-search/src/egraph/graph/matrices/production/products.rs)
indexes compatible angles before enumerating bindings. It preserves their
multiplicity and order for the learner. A constant Pythagorean replacement
needs only proof that a shared angle exists.

The [replacement](../../pixelflow-search/src/egraph/graph/matrices/output.rs)
maps supported right-hand shapes to typed edits. Preview and commit see
the same producers in the same allocation order. An unsupported shape
fails explicitly. The graph owns hash-consing, legality and provenance.

## Dispatch after the extractor refactor

The [runtime roster](../../pixelflow-search/src/egraph/rules.rs) includes
[guarded declarations](../../pixelflow-search/src/math/laws.rs) for powers,
roots, cancellation and residuals. Repeated variables must agree before a
predicate checks the canonical bindings. For example, raising an even power
to a fractional exponent needs the magnitude of the base. Only exact integer
literals prove exponent parity. Composition declines a predicate it cannot
transport through substitution.

The [fitted clock](../../pixelflow-search/src/egraph/graph/clock.rs) binds
its original columns by rule identity. The additional declarations have no
rule-specific coefficient in that fit. Their ordered operand paths still
contribute. The training harness checks the ordered vocabulary and collects
new measurements when that vocabulary changes.

The ordinary math and runtime rule sets share compiled programs.
Power recurrence computes a literal. Constant folding, differentiation
and six fold rules also require computed actions. These nine retain their
implementations. Losing a template on a paired rule is an error.

The [binding row](2026-12-22-search-decision-matrices.md#scheduling-legal-bindings)
ranks each eligible product pair and port orientation. The default selects
the first pair with a shared operand. A different ranking can select a
different factor. Discovery, proposal budgeting, extraction and emission
are shared by the ordinary optimizer and the instrumented replay.

The [64×64 replay](../../pixelflow-pipeline/examples/integration_replay.rs)
attaches counters to the same programs via `RuleSet::checked_runtime_matrices()`.
Counts include previews, repeated matches and proposals subsequently declined.
The old second matcher and fallback comparison are gone. Their two audit
columns remain zero for compatibility. The independent [differential tests](../../pixelflow-search/src/egraph/graph/matrices/differential.rs)
exercise the original handwritten callbacks, compare guards and ordered
edits for every paired rule, and compare competing binding keys. They also
cover stale class IDs and multiple witnesses. The historical subscription
index and a learned traversal are separate choices.

## Boolean difference of a bound rule

Use one switch for a complete legal edit. Hold the incoming graph, policy
and budget fixed. For an observable word $C$, use the [exact change through
nonlinear gates](2026-12-23-rewrite-rules-are-kernels.md#exact-changes-through-nonlinear-gates)

$$
D_u C=C(0)\oplus C(1).
$$

Propagate the original value and its change together. A shared producer
changes on both incoming edges of a gate. For example, at $a=b=0$, changing
both bits to one changes $ab$ by one. The two first-order terms vanish.
The interaction $\Delta a\,\Delta b$ supplies the entire answer. The factored
computation already describes these uses. No separate derivative matrix
or expansion into algebraic normal form is required.

Equivalent expressions preserve the value in the declared algebra. A useful
optimization signal comes from changes to the implementation or its cost.
Compare the reconstructed cost words to determine direction. Actual runtime
credit still requires matched downstream measurements. A matching count
alone gives no timing information.

## Composition as a test

The original expand-square template grouped the last two terms. The graph
built $(a^2+2ab)+b^2$. A composition probe explained the difference by a
reverse associativity step. The declaration now agrees directly with the
typed edit. The [composition inventory](../archive/plans/2026-09-01-phase3-round2-registration-v2.md)
records the resulting fingerprint changes. Independent tests check the
replacement DAG as well as the creation order seen by the compiler.
