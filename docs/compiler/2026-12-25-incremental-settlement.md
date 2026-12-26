# Incremental settlement under an extraction allowance

A frozen expression graph gives each class a finite set of equivalent members.
A selection is a well-founded program for its root. A trial replaces one
selected member. Its price is the cost of the resulting program, counting
each shared producer once in the scope that demands it.

A fixed local policy maps a frozen member and its ordered ports to coefficient
edits. For a fixed graph and policy this map is constant throughout both passes.
A quote additionally depends on the selected operands, evaluation shape,
work and critical path. A ready priority may depend on position and number of
later choices. Removing a ready class must give the same next winner as
reranking the reduced list. Arbitrary observers and batch schedulers keep
their complete ordered input contract.

An accepted change affects the changed member and its selected readers.
The root traversal prefix before the changed outgoing edges stays valid.
Changing downstream demand can alter the value of a previously rejected
trial even when its local quote stays unchanged. Only a proof with current
dependencies may eliminate that trial.

The mandatory dependency sweep produces a finite incumbent. Optional
improvements debit the same deterministic work account across passes.
A budget cut can occur only between complete edits. Report the cut and
return the best complete selection available. A fixed search allowance
denotes a reproducible amount of optimization work, independent of host load.

## Freeze the weights

A checkpoint fixes the ordered questions, the parity of their incidences,
and the coefficient changes attached to each output bit. For each incoming
graph, form the answers X to those questions on its members. The constant
answer is one. The same program evaluates W X over GF(2) on successive
graphs. One output word represents up to 32 heads at one member. A tile
holds 32 members. The final partial tile contributes only valid members.

[The local attention program](../../pixelflow-codegen/src/dag_attention/local/members.rs)
uses the existing contraction prices to choose direct sparse evaluation or a
dense product. For the latter, PixelFlow compiles its own parity kernel
through the ordinary row lattice once for that checkpoint instance. The
initial compiler uses platform prices and has no dependency on the head
being compiled. The weights are immutable buffers. Gathers of ordered graph
paths, scheduling of legal work and selection of a whole DAG stay in the
host. A constant gate can return its edits without reading any ports.

[Per-extraction state](../../pixelflow-search/src/egraph/extract/progress.rs)
keeps reusable member edits until both objective passes finish. Graph-local
identifiers and answers never serve a different graph. A changing callback
still receives its original inputs. Set PF_VERIFY_MEMBERS to cross-check
the compiled edits against the direct predicate on every member.

## Accounting and reuse

The two [budget rows](../../pixelflow-search/src/egraph/decision/coefficients.rs)
are costs.extraction.allowance and costs.extraction.effort. The initial
allowance is 16 times live classes plus 16 times extra members plus 64 times
the resolved application ceiling. An absent ceiling contributes zero.
These coefficients are priors. A logical sweep, trial, class and affected
reader each start at one credit. Equal logical work costs the same across
different packing widths. The initial tree is mandatory. Admission of
optional sharing and subsequent refinements spend from the same account
for that root. The account bounds discretionary work in these units.
There is no whole-scene wall-clock guarantee.

[Ready ordering](../../pixelflow-search/src/egraph/extract/ready.rs)
reuses the fixed part of each score and updates positional terms where
needed. [Settlement](../../pixelflow-search/src/egraph/extract/fixed_point.rs)
keeps valid local rejections and the unaffected discovery prefix across
edits. A changed root can still require a fresh reachability projection.
The [packed trial evaluator](../../pixelflow-search/src/egraph/extract/incremental.rs)
uses changed demand and work where supported. Full pricing handles the
remaining trials and checks accepted edits. A passive recorder replays
eligible rejections without an extra debit. The timing harness measures
ordinary compilation and records the decisions separately. The extractor reports the
allowance, spent credits and exhaustion. Set PF_PATH_AUDIT to record the
objective, cuts, cache use, trials and incremental coverage for each root.
