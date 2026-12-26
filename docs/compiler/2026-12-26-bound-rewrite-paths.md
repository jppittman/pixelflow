# Learning which bound rewrite to commit next

A rewrite changes the set of possible programs. Its value depends on
what becomes reachable, which program the shared extractor selects, and
what that program costs on the target. A rule label alone omits the
operand bindings, other readers and remaining allowance.

[Rewrite kernels](2026-12-23-rewrite-rules-are-kernels.md) ·
[Word cofactors](2026-12-26-word-cofactors.md) ·
[Corpus objective](2026-12-26-corpus-objective.md) ·
[Training commands](../../pixelflow-pipeline/examples/joint/guide.md#train-bound-rewrite-paths)

## One cut, two uses

For a shader, two inputs may share a value when every residual use agrees
on the proved domain. Combine sufficient proofs for one e-class by
closing their union under equivalence. A separate reader adds a
requirement and intersects the permitted relations. A usable offer needs
a representative or executable residual. The word implementation tests
a four-class key reduced to two, then back to four when a second reader
needs another bit.

For search, an additional residual question may be whether a later rule
would match. A legal swap can make two formerly different ordered ports
equal in the positions tested by that rule. Pull each equality through
the earlier edit by looking up the original producers of the tested
ports. The [declaration overlap](../../pixelflow-search/src/egraph/graph/matrices/production/pullback.rs)
handles a fresh right-hand side and repeated-variable tests. Guards,
unknown subtrees, parent congruence and other orientations can expose
more matches. A missing certificate has no bearing on legality.

A body-space cache uses the first proof. The body coordinates can depend
on time while part of the surface depends only on the resulting position.
A time-dependent highlight needs its own residual. An exact discrete
label can be reused by identity. Interpolation of a continuous surface
requires the caller's sampling authorization and a bound that remains
valid after the cut. Keep discrete addresses exact. Materialization,
storage and all live reads compete with direct evaluation. This is a
separate question from whether a trained ranker prefers a proposal.

## What actually competes

The [runner](../../pixelflow-search/src/egraph/graph/runner.rs) scans a
snapshot, binds each proposal using the ordinary matcher, orders it,
checks growth and budget and commits the same proposal. The path head
sees the selected binding. It cannot recover an earlier rejected binding.
No learned stop or replacement rule set is involved.

The budget row `exploration.refresh` prices a frontier from a fixed term,
class count and remaining applications. Zero keeps the previous schedule.
A positive result limits admissions before another sweep across rules.
A refresh consumes ordinary iteration and time limits. It never renews
the application budget. A value of one lets a newly enabled match compete
for the second slot. Two admissions on one snapshot can spend both slots
before that match exists. Compare heads at the same cadence. Older
checkpoints retain their previous schedule.

The [packed head](../../pixelflow-pipeline/examples/joint/train/attention/paths.rs)
uses the remaining allowance and a bias as query. A sparse key describes
the actual bound transformation. Current-only scoring uses ordered edit
atoms. Future-aware scoring also admits the derived later tests. Both
collect the same support. The neutral control runs the head and gives
all proposals equal rank. Stable ties retain scan order. The default
platform policy remains available without a trained callback.

## Evidence and limits

The [fork harness](../../pixelflow-pipeline/examples/joint/train/attention/preunion/path_experiment.rs)
replays a common prefix, checks the same frontier, prioritizes one legal
challenger, verifies the commit and resumes under the same continuation.
Every branch reaches ordinary extraction and native emission. A newly
enabled second step has no second-only timing. Four-corner interactions
require four legal programs. The packed Boolean pullback updates ranking
error from measured preferences. Hardware time is observed externally.

The short test compares one admission, two on one snapshot, and two
with a refresh. A shared subtraction can reach zero through
`canonicalize(Sub)` then `inverse-annihilation(Sub)`. Unequal operands
are the negative control. Success on this test alone cannot establish
that the head used the derived future atoms. Check the actual weights.

The first-action run samples up to two challengers from the tail of the
first frontier. The trajectory run repeats the same intervention at
each subsequent refresh on the neutral path. It verifies the common
prefix and each offered batch through the fork. The remaining trajectory
determines the terminal reward. Both runs validate each sampled image
against its own budgeted emission before starting the clock. Identical archives,
ties, inconclusive windows and missing actions must remain visible.
The full-scene comparison runs through CPU frame compilation, which can
invoke more than one bounded search. Report wall time and overruns
separately from the 768-application limit per search. Keep the heads
frozen on held-out inputs. Neither a changed rank nor a changed archive
establishes an execution gain.

## Delayed credit on measured programs

When a scheduler is installed, the `exploration.refresh` row exposes the
raw count to the scheduler once per sweep. Returning the score keeps the
existing schedule. Returning a different count changes the batch size
within the same hard limits. The observer records both the price and
the applied count. The runner regression uses two slots, admits one edit,
then requests a hundred with one left. It commits exactly two.

The [delayed-credit study](../../pixelflow-pipeline/examples/joint/train/attention/preunion/path_experiment/unlock.rs)
uses the training partition. An edit A exposes a bound action B that was
absent at the original site and remains absent after a control C. No
measurement is assigned to the impossible sequence C then B. Instead
a common legal action D completes both controls. A and C alone, A then D,
C then D and neutral must emit the same machine code. A then B must differ
from every one-step image. This establishes a delayed difference in
emitted code under the sampled bindings. Timing determines its sign.

There are two different training questions.

* Pair training compares A against C and B against D. Each pair carries
  the same measured terminal preference. Report one independent result per
  kernel. Neither comparison prices every other competing match.
* To test capacity, take one measured winning sequence per kernel.
  On each of its frontiers, solve for a Boolean linear head giving the
  selected match priority zero and every earlier match priority one.
  Stable ties allow later matches either priority. The solver reports the
  first inconsistent constraint. The joint fit admits complete paths in
  corpus order and replays every case, including rejected cases. It does
  not estimate the maximum consistent subset.

The [ordered view](../../pixelflow-pipeline/examples/joint/train/attention/preunion/path_experiment/ordered.rs)
uses the bound member and predicted replacement. Edge endpoints use
local encounter order, with one slot per shared producer. It reads a
representative of each input class. Rule identity conditions the addresses.
There is no source name, whole-expression digest or timing in a query.
The offline continuation probe uses observed later rule families and
cannot be loaded as a live policy.

The [word kernel](../../pixelflow-pipeline/examples/joint/train/attention/paths/packed.rs)
computes the GF(2) parity of active coefficients for up to 32 matches
per call. In the [live replay](../../pixelflow-pipeline/examples/joint/train/attention/preunion/path_experiment/check.rs)
the rank hook supplies one match per call. The host gathers membership,
solves the training constraints, maintains the graph, and enforces legality.
One compiled scorer serves both steps and all kernels. Both arms update
after each of the first two commits. Subsequent rounds use neutral scores
and request 192 admissions. The two-bit input is the remaining length of
the taught prefix. A 768-application replay tests whether that prefix
survives further search. It does not train a 768-step policy.

The experiment commands under `joint_credit preunion` use fresh output files.
`paths-mine` produces the inventory. `paths-delay` reads it and measures the
matched continuations. `paths-select` keeps the largest worst-window gain
per source among paths winning by at least 1% in both windows.
`paths-overfit` and `paths-frontier` consume the
same selected `cases.json`. `paths-check` also reads the fitted
`frontier-ordered.json` and verifies the real journal and native image.
Fresh windows test timing repeatability on deliberately selected training
inputs. They provide no held-out estimate.
