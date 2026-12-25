# Rewrite declarations as sparse GF(2) matrices

**Status** Experimental, in PixelFlow search. This records what the existing
declarations can express. The production legality check remains in place.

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

The [generator](../../pixelflow-search/src/egraph/graph/matrices.rs) reads
the same [Rewrite](../../pixelflow-search/src/egraph/rewrite.rs) declarations
as the compiler. It retains first-occurrence pivots, sparse port rows, literals
and operator labels. Replacement construction uses the declared arena's
allocation order and the existing [Plan](../../pixelflow-search/src/egraph/fold_rules.rs)
interface. The compiler still owns hash-consing, legality and provenance.
Only gate templates over declared operators, literals and metavariables are
supported. A new unsupported declaration fails explicitly.

## Dispatch after the extractor refactor

The [64×64 replay](../../pixelflow-pipeline/examples/integration_replay.rs)
opts into `RuleSet::checked_runtime_matrices()` through the optimizer's
existing rule-set parameter. The refactored search supplies the same ordered
sites and the same budget to this rule set. Each call first asks the
ordinary rule whether the site is admissible. On success the matrix
matcher looks for an ordered binding, then permits commutative port swaps
if necessary. It constructs a plan from the right side and previews both
edits in the current graph. The matrix plan goes to the caller only if
the predicted root and fresh nodes agree in allocation order.

The [runtime roster](../../pixelflow-search/src/egraph/rules.rs) has 68
instances in this integration. 59 have both templates. Power recurrence
has only the left side because the exponent and new literal require
computation. Constant folding, differentiation and six fold rules supply
root filters alone. The historical 69-rule experiment also included a
guarded select implementation. That separate rule is absent here.

`MatrixAudit` counts successful matcher returns, including previews, repeats
and candidates the caller may later decline. It records ordered plans, plans
requiring a transpose and three reasons for retaining the original action
(missing template pair, missing binding or different edit). A disagreement
can be a choice between valid factorizations. The [binding row](2026-12-22-search-decision-matrices.md#scheduling-legal-bindings)
schedules the legal products and shared ports. Its default takes the first
product pair with any shared port. A declaration probe may prefer a later
ordered pair with a different common producer. The audit preserves the
scheduled edit on disagreement. Changing the binding weights changes the
actual search, including in the ordinary runner with the audit disabled.

Both paths use ordinary saturation and the sharing-aware extractor. The
checked profile deliberately pays for both matchers. It measures wiring
coverage and verifies dispatch. Timing it would include the reference
work. The older incremental index, declaration-only traversal, and the
[learned ordering proposal](2026-12-23-rewrite-rules-are-kernels.md)
are separate experiments. Only the four-bit factor projection runs by
default in this integration.

Even a pair does not describe every guard. The commutativity matcher skips
equal ports. Reciprocal square root admits a division spelling outside its
template. A power law can use the compiler's existing constant predicate.
An ordered declaration is therefore a structural law, with empirical
coverage measured separately from the full match contract.

## Composition as a test

The generated fixtures instantiate distinct inputs and coincident inputs
under every binary commutative port mask. The independent template evaluator
checks the resulting ordered graph up to a bijection on newly allocated IDs.
Handwritten edits are also compared with exact ID order. If they differ,
the test tries one existing law at the replacement root using
[template composition](../../pixelflow-search/src/egraph/template.rs).

For all four expand-square fixtures the search finds
**expand-square followed by reverse-associative(Add)**. This recovers
$(a^2+2ab)+b^2$ from $a^2+(2ab+b^2)$ while keeping the frozen template grid
and the executable rule unchanged. That diagnostic proves this particular
composition on these fixtures. It does not authorize additional rewrites
in the emitting path.
