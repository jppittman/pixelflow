# Finding interacting compiler decisions

A row intervention changes a compiler continuation. In one fixed scene and policy
context let R_j be the Boolean observation that the compiler visited decision j.
D_i R_j = R_j(0) XOR R_j(1) detects whether changing i exposes or hides j.
This is the mixed derivative of the gated observable b_j R_j(i) with respect
to i and an independent probe bit b_j. It measures dependence of exposure.
It never proves a timing win.

Collect both parallel edges of each measured square separately. Never compare
opposite corners to infer an edge. A change in exposure even when the compiled
image stays identical is useful, especially when the hidden decision has
nondefault weights. Visit counts and shared downstream effects give weaker
evidence. Count each input once per pair. Neither timing noise nor extra
repetitions may increase support. Keep sampling beyond observed edges, since
two actions can change the value at a site without changing any visit count.

Use these observations to spend existing pair trials. Keep the context and
compile limits fixed within each trial, recompute all downstream decisions,
and evaluate all four endpoints. For a Boolean time cut B, the interaction
is B00 XOR B10 XOR B01 XOR B11. Signed time contrast is
T11 - T10 - T01 + T00. A nomination carries no reward. The normal timing
comparison owns the update. Validation inputs never decide which pair to test.

The observations are sparse projections of the paths exercised during fitting.
A source intervention retains its scope. A downstream visit identifies a row.
Retain the strongest proposal per unordered row pair and use shuffled inventory
order to break ties. The four actual compiles resolve the proposed target scope.

The [shared implementation](../../pixelflow-pipeline/examples/joint/train/dependency.rs)
prioritizes cases in exhaustive pair training and partners in the
[local and static fits](../../pixelflow-pipeline/examples/joint/guide.md).
Support is an ordered histogram of distinct cases. It counts masked changes
to configured decisions first, then other masked changes in reach, changes in
reach with different programs, changes in visit count and finally shared
downstream observations. Sharing a downstream row in separate observations of
one case only justifies a trial. A timing comparison must still hold everything
outside its two variables fixed. Historical replays keep their original order.

In the exhaustive trainer, `pair_evidence: 1` in `setup.json` records
this sampling protocol. Historical runs without it keep the original
case order. Unknown versions fail before any replay. The matched static
and local policies share one frozen schedule per round and use evidence
only from completed rounds. The separate conditional platform experiment
continues to vary price and graph probes in ordinary rewrite order.
