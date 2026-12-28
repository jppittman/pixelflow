# Do eight GF(2) updates beat fixed prices on held-out producers?

**Yes for the total workload, by about 1%.** The fixed matrix still wins
on the mean percentage change across kernels. Keeping the document check
gave the lowest total, with little separation between the attention fits.

## Hardware result

Run the 59 held-out producers on Apple silicon at the same quarter-scale
grids used for the earlier study. Each arm pays one setup and 1,024 complete
timed fills per kernel. Rotate execution order across all five arms after
one untimed warm fill each. Times include real binding and compilation in
the producer driver. Fresh row searches each consumed 768 applications.
A grid can require multiple edge searches. This is a producer stress test.
An immutable plane read does not incur another fill.

| Policy | Recompiled | Setup | Fills | Total | Time vs static |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always reuse | 0 | 0.007 s | 67.811 s | 67.818 s | +0.83% |
| Always fresh | 59 | 2.780 s | 65.489 s | 68.269 s | +1.50% |
| Static matrix | 9 | 0.457 s | 66.804 s | 67.261 s | baseline |
| Eight with document check | 27 | 1.142 s | 65.372 s | 66.514 s | −1.11% |
| Eight without check | 25 | 1.035 s | 65.711 s | 66.746 s | −0.77% |

The guarded model spent an additional 685 ms on setup and saved 1,431 ms
in execution. Its mean percentage change per kernel was **+1.09%** versus
static. The unguarded model averaged **+1.06%**. Elapsed time weights large
grids more heavily. The net benefit comes from several expensive wins.

## Separate timing noise from action selection

Every emitted program matched the corresponding control within the process
in both tile shapes and executable bytes. Assign each choice the timing
of that same control. This gives identical programs the same price and
excludes incremental scorer overhead. It also supports a replay on the
earlier independent 1,024-fill measurements.

| Control times | Static | Guarded | Unguarded | Two updates |
| --- | ---: | ---: | ---: | ---: |
| New | 67.473 s | 66.748 s | 66.775 s | 67.642 s |
| Earlier | 67.795 s | 67.135 s | 67.175 s | 68.436 s |

The guarded and unguarded decisions agree on 55 of 59 held-out kernels.
Charging common timings reduces their gap to 27 ms on the new series and
40 ms on the earlier series. The document check has a small edge here.
This is weak evidence for a general advantage.

Against static, guarded changes 22 decisions with 12 wins and ten losses.
Emberqueen and Weaver each save about 423 ms. Bell costs an extra 130 ms.
Removing any one of the eight source documents still leaves the guarded
model 0.51–1.75% ahead in total time. Removing both Emberqueen and Weaver
together reverses the result. The unguarded model changes 20 decisions,
with 11 wins. All controls retain the measured outputs. No floating-point
comparison filtered training or validation.

A secondary 256-fill check uses separately fitted checkpoints and the first
256 samples of the same control timings. The guarded fit saved 0.72%
over the reuse-only static policy. Removing both document checks cost
1.16%. Disabling just the gate-update check produced the guarded model
at that horizon. All three 256-fill fits stopped after one accepted update.

## Design

Start with the [paired producer measurements](2026-12-24-reuse-attention.md).
Keep 110 training kernels from 28 source documents, including nine
whose preferred action differed between training windows. The 59
reserved kernels come from eight other documents with disjoint expanded
keys. This is repeated development validation on the original split.

The [memorization control](2026-12-24-reuse-overfit.md) used selected clear
winners. Here every training example contributes. The two-update default,
eight-update guarded fit and eight-update unguarded fit share the same
quarter-size grids, two timing windows, ordered DAGs, price candidates,
application allowance and paired Boolean update rule. The task is to
choose between compatible resident code and a fresh compile on the two
image rows. The 414 distinct supports have GF(2) rank 98 on the 110
training cases.

Both eight-update fits used all eight steps and retained 16 operand probes.
The guarded fit removes the strongest training document from each
candidate's gain in each window. The unguarded fit removes that check
from both updates and final profile selection. Disabling it only for
updates produced the same 1,024-fill checkpoint as disabling it entirely.
All settings keep test documents out of training. The fixed matrix was
identical in all primary fits. It recompiles when padded positions reach
108 times the fresh tile count.

## Training

| Fit | Recompiled | Errors on 101 consistent cases | Mean training saving vs reuse |
| --- | ---: | ---: | ---: |
| Static matrix | 15 | 29 | 1.57% |
| Two updates | 24 | 27 | 1.70% |
| Eight with document check | 43 | 12 | 2.81% |
| Eight without check | 42 | 14 | 2.83% |

Savings average the two windows with equal weight per producer. The
objective uses relative cost. Absolute time puts more weight on the
expensive grids. All 413 held-out decisions in seven tested policies
matched independent evaluations of the saved DAGs and frozen gates.

[Trainer and reproduction commands](../../pixelflow-pipeline/examples/joint/guide.md#transfer-with-more-updates) ·
[Image price selection](../../pixelflow-search/src/egraph/decision/image.rs)

The measurement binary uses the 49f26a582 compiler. No learned checkpoint
was installed as a default. The later linked band scheduler was outside
this run. No game frame rate or browser claim follows from these times.
