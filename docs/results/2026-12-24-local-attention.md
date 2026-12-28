# What made Rime faster?

**Index factoring accounts for most of the improvement.** In one native
executable the ordinary read price kept 40 tables and a high read price
removed all 40. With the tables, median bind and render fell from 31.60 to
15.90 ms. Every one of the 100 matched frames got faster and all 100
captured images matched byte for byte. The newly fitted loop policy
selected its alternative zero times on Rime.

## Where the previous comparison hid the effect

The [previous experiment](2026-12-24-frame-policy.md) compared two
policies on the compiler that already included index projection. The
old learned frame selector retained 35 tables containing 1,134 values.
The prior kept 40 containing 1,164. The difference was a single short
reduction with five producers of length six. The five effects of lengths
14, 40, 64, 26 and 18 each retained seven producers in both arms.

[The projection pass](../../pixelflow-search/src/runtime/tiles/indices.rs)
finds subexpressions that depend on the reduction index and frame inputs
but have no spatial dependence. For an accepted offer it computes an
index vector at binding and the residual loop reads it at every pixel.
[The shared frame extractor](../../pixelflow-search/src/egraph/extract/storage.rs)
compares that producer, its reads and the residual with direct computation.
This is the work ported in `a83b34f1c` from `e00995ec8`.

## Measured Rime comparisons

The saved Vesper fixture runs a seeded Mage duel at 960×540 on an Apple
Silicon Mac with 12 CPU workers. Each process prepared one scene. The
harness warmed each phase three times, then interleaved 25 distinct
consecutive frames per phase with rotating order. Timing covers binding
and rendering, excluding presentation, capture and hashing. Median and
nearest-rank p95 are in milliseconds. The aggregate gives each phase equal
weight. It does not predict the distribution over a play session.

### Six-way comparison

| Phase | Pinned main median | Local median | Main p95 | Local p95 | Local wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flight | 12.24 | 9.89 | 29.09 | 27.99 | 23/25 |
| Impact | 35.90 | 15.99 | 75.95 | 27.07 | 25/25 |
| Aftermath | 45.61 | 17.55 | 86.57 | 40.67 | 25/25 |
| Frost | 30.29 | 14.25 | 49.72 | 49.09 | 24/25 |
| All | 34.75 | 15.85 | 66.20 | 30.36 | 97/100 |

The ratio of pooled medians is 2.19×. The median paired time reduction
was 53.45%. The local build and pinned main differed at 5,340 of
51,840,000 pixel positions. All frames counted. Both fitted policies and
the prior agreed byte for byte across the 100 outputs. The separate
historical pre-projection and post-projection builds also agreed on all
100 outputs, going from 31.24 to 15.44 ms overall and 40.96 to 17.19 ms
in aftermath. Historical builds use their original limits.

| Build | Median | p95 | Scene preparation in seconds |
| --- | ---: | ---: | ---: |
| Pinned main `d49fe65d0` with application limit | 34.75 | 66.20 | 7.64 |
| Historical direct `9f55ac7c5` | 31.24 | 62.57 | 73.11 |
| Historical projection `e00995ec8` | 15.44 | 32.20 | 64.22 |
| Frozen prior with packed ranks and 43 operand weights | 15.78 | 40.35 | 85.23 |
| Previous whole-frame selector | 15.66 | 29.77 | 89.67 |
| Local selector | 15.85 | 30.36 | 118.27 |

Main is the pinned upstream used for these experiments. The four
nonhistorical builds used 768 applications per saturation. Presets for
main were verified from the built search library. The integrated compiler
logged 282 focused searches and 216,576 applications, each stopping
on its application cap. Other compilation outside that instrumentation
may add work. That budget is per graph. It gives no guarantee of equal
compile wall time. Explicit policy paths preserve names, skip incompatible
cache entries and run a different search and placement pipeline from main.

Scene preparation numbers are single observations with auditing enabled,
on-demand SVG compilation and a shared compatibility fixture. Other builds
and applications were active. In particular the local build overlapped a
second set of preparations. In the second group local and neutral each
took 91.67 s. Avoid attributing the compile gap to the selector from these
observations. Preparation remains expensive and p95 varied considerably
between timing windows. No claim of sustained game FPS or web performance.

### Same-binary controls at 768 applications

Each control here loads a different checkpoint in the same executable.
The four-way run isolates the gate and the ordinary alternative price.

| Control | Tables | Median | p95 |
| --- | ---: | ---: | ---: |
| No local gates | 40 | 15.74 | 18.09 |
| Fitted gate | 40 | 15.69 | 18.43 |
| Fitted row always enabled | 40 | 15.55 | 18.24 |
| Fitted gate and alternate materialization row on index offers | 35 | 15.69 | 18.28 |

The fitted gate won 52 of 100 frames against neutral, a median paired
change of −0.13%. Forcing it on gave 4,740 true evaluations and changed
the subsequent checks. It won 50 of 100 against neutral. All images
agreed. The experiment folder called `noindex` is the 35-table control.
Only the next control actually removed all tables.

For the separate two-way run the only changed effective coefficient was
`calls.materialize.read` at index offers, from 1 to 1,000,000. All six
projections remained available. The shared extractor chose zero at that
price. Both processes spent 216,576 applications in the instrumented
searches. The comparison includes all downstream consequences of choosing
those tables.

| Phase | Zero tables median | 40 tables median | Zero tables p95 | 40 tables p95 |
| --- | ---: | ---: | ---: | ---: |
| Flight | 11.64 | 10.27 | 12.74 | 11.41 |
| Impact | 33.80 | 16.33 | 35.93 | 18.09 |
| Aftermath | 41.58 | 17.70 | 44.78 | 19.31 |
| Frost | 27.66 | 14.69 | 31.28 | 18.04 |
| All | 31.60 | 15.90 | 42.68 | 18.44 |

The median paired improvement was 48.83%. Outputs agreed exactly at all
51,840,000 positions. No timing comparisons span separate windows.

## What was learned

The old query recorded 128 opcode bits and 384 structural bits once for
the whole source to amortize inference. Rime set 381 structural bits.
It could no longer tell two uses of one reduction apart. The new
[selector](../../pixelflow-codegen/src/dag_attention/local.rs) contracts
a sparse Boolean column with exact ordered path and opcode indicators
from the current decision. Inference reads the selected paths directly.
It never builds the full feature vector or expands a polynomial. A missing
port fails the corresponding equality. The frozen packed rewrite ranks and
named operand weights remain fixed. The model is opt-in.

[The training protocol](../../pixelflow-pipeline/examples/joint/intent.md#decision-local-frame-training)
used eight larger synthetic packed scenes with 229–281 linked nodes, four
uniform bindings, a 64×32 lattice and one worker. Two additional profiles and
Rime were held out. These inputs still fall far short of Rime's 112,155-node
frame graph. The trainer searched six pairs in eight distinct rows spanning
interleaving, table placement, peel, eviction, retie and guards. Some stages
still inherit the enclosing kernel's policy. The 94-row schema includes
13 constrained rows. This experiment does not fit all 94 or condition every
individual matcher and extractor comparison.

The run compiled 670 plans. Of 282 intervention and replay groups, 66
were identical. The other 216 produced 21,824 timed samples of four binds
and renders. Of 240 factorial training groups, 50 contained four distinct
plans and five had a nonzero mixed Boolean difference at the 2% threshold.
That threshold is sensitive to noise. The retained change was one gate,
with no confirmed cross-stage pair. Both confirmation runs exceeded the
0.5% acceptance threshold, at 2.00% and 1.97%. A proposed allocator update
lost both repeats and was rejected.

The learned gate changed `exploration.peel.skip` when the first operand of
the matched fold was a multiply. On fresh replay its mean time reduction
was 1.20% on training and 1.53% on the two held-out profiles. Enabling
the row unconditionally gave 1.57% and 1.64%. On Rime the gate matched
zero of 5,064 evaluations, including repeats and both price lookups.
This is direct evidence of a transfer problem. A better next training
set would span the reductions and their users in several independently
authored full scenes. Keep structural coverage, accepted rewrites, selected
plans and timing gains separate when evaluating it.

## Verification

The search and codegen library suites passed 533 and 252 tests with
11 and 9 ignored. All 23 joint training tests passed, including two
device-backed Metal checks run separately. The sibling reduction test
changes only one site's price and asserts that a strict subset of tables
survives. Separate tests change a committed peel under a single application
and the allocated FMA encoding by changing an operand path. The experimental
checkpoint is kept with the measurement package and is never loaded by
default.
