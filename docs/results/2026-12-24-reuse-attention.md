# When does recompiling a producer pay for itself?

**Keep reuse as the default.** On 59 held-out Vesper producers, fresh code
lost every single-fill comparison. At 256 executions the GF(2) policy
saved 107 ms summed over all producers. At 1,024 executions the simpler
fitted price matrix saved 659 ms and attention saved 18 ms. There is no
convincing Rime frame improvement.

## What changed

The [existing image scheduler](../../pixelflow-search/src/egraph/decision/image.rs)
chooses between a compatible compiled tile with possible edge waste and
fresh code for the requested shapes. The [offline trainer](../../pixelflow-pipeline/examples/joint/frames/reuse.py)
fits only the row-scope `calls.materialize` and `calls.reuse` prices.
The compiler owns legality, capture rebinding and emission. Every fresh
search used 768 applications. Edge shapes can require several searches.
The total compile time varies and counts against each decision.

The data are real SVG channel producers from Vesper art. Exclude every
source document containing an expanded key seen in the [Rime ledger](2026-12-24-rime-search-inventory.md).
Deduplicate structures across documents and sample one channel per
represented piece. The 110 training cases from 28 documents have 305 to
39,257 nodes, with median 2,652.5. The 59 held-out cases come from eight
other documents. They share no expanded keys with training. These documents
were measured in several experiments. Treat this as development validation.

An initial native-size structural fit had poor transfer. At 1,024 fills
just one of 12 fresh choices paid in both timing windows. The stress test
uses a quarter of each dimension, rounded up, to expose more edge waste.
Use identical extents and capture values for both actions. A complete
warm pass stabilizes each split's image inventory before forward and
reverse timing windows. Use one setup and 14 complete fills per training
window and 20 fills per validation window. Every execution covers the grid
on one CPU thread. Repeated fills deliberately repeat production work.
Reading a previously computed immutable plane incurs no new fill.

## How credit works

For each assumed execution count H, price each action by median setup
plus H times median fill time. Score the saving relative to reuse in
integer parts per million so one huge kernel cannot dominate the fit.
Pool execution samples when the resulting programs coincide. Retain
separate setup costs. No sample is removed for floating-point differences.

The fixed model searches 662 distinct decisions from the breakpoints of
one fresh coefficient against one reuse coefficient. The conditioned
model tries the 16 strongest matrices and an all-eligible control, starting
with each gate polarity. It queries exact ordered operand paths, traversing
shared nodes together. There are 14,136 distinct traversal states and
414 different supports. Fitting probes up to depth 64. Deployment reads
only the chosen keys.

For a coordinate that toggles sample set A, let g(A) sum the signed gains
at the current gate. A joint edit of A and B has gain
`g(A) + g(B) − 2 g(A ∩ B)`. The last term captures the overlap cancelled
by XOR. Verify each proposed pair by direct evaluation. Shortlist 24 high
and eight low marginal directions. Take at most two single or paired
steps. Require improvement in both windows even after removing each
window's most helpful document. A conditional subset can still win when
no unconditional matrix beats reuse. This computes exact changes to a
measured binary objective. Exploration and allocation stay fixed.

## Held-out executions

The table sums one setup and the first H timed fills per producer from
one complete run alternating resident and fresh code. Both received an
untimed warm fill. The compiler selected the actual program in separate
runs. Charge the corresponding measured control to each policy, so that
identical choices share one time. This isolates the choices and omits
incremental scorer overhead. Each horizon has a separately fitted
checkpoint. The learner does not estimate the future fill count.

| Fills | Reuse | Fresh | Fixed matrix | GF(2) | GF(2) paid / recompiled |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.078 s | 3.417 s | 0.078 s | 0.078 s | 0 / 0 |
| 64 | 4.541 s | 7.754 s | 4.541 s | 4.541 s | 0 / 0 |
| 256 | 17.502 s | 20.087 s | 17.502 s | 17.396 s | 2 / 3 |
| 1,024 | 68.454 s | 68.814 s | 67.795 s | 68.436 s | 6 / 14 |

At 256 fills a three-port path gates a comparison between linked nodes
and resident calls. Three additional direct timings per changed kernel,
including the actual policy, saw Weaver 12.3–12.5% faster, Emberqueen
6.1–7.3% faster and Bramble 31.8–32.4% slower. The expensive wins
outweighed the small producer's loss. Equal weighting per kernel gave
a 0.22% **increase** in mean relative cost on the full run.

At 1,024 fills the fixed policy compiles fresh when padded positions
reach 108 times the fresh tile call count. Seven of nine paid in the
full run. GF(2) chose three paths of lengths 13, 32 and 61. Its price
pair makes every gated site eligible and it chose the same programs as
the structure-only model. The fixed matrix reduced mean relative cost
by 1.32% and GF(2) increased it by 0.33%. Hindsight choices would have
saved 3.21% of total time. A separate 1,024-fill check of the 22 changed
cases gave eight of nine fixed wins and seven of 14 GF(2) wins. The
variation argues against a claim of robust attention gains.

All 660 training decisions in two deployment windows matched the
predictions of the three 1,024-fill models. The harness checked tile
shapes and executable bytes against the selected control in-process.
All 59 held-out outputs differed between physical actions at some
floating-point positions. Peak absolute channel difference was 0.00002045.

## Rime transfer

One arm64 executable, 960×540, 12 workers, diagnostic tracing enabled.
One setup per arm followed by 12 warmups and 400 timed bind and render
observations per arm. Each of 100 phase samples occupied every arm order
position once. Use the 1,024-fill fits as a transfer stress test. All
arms retained six index projections and 40 tables. This uses the image
pricing base at 49f26a582 before the separate prepared-size AOT work.

| Policy | Searches | Setup | Median | p95 | Different captures / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reuse | 26 | 19.96 s | 16.24 ms | 19.31 ms | 0 |
| GF(2) | 30 | 19.89 s | 16.20 ms | 19.36 ms | 1 |
| Fixed matrix | 30 | 19.88 s | 16.17 ms | 19.30 ms | 0 |
| Force fresh | 282 | 25.44 s | 16.26 ms | 19.54 ms | 72 |

The two fits each declined four compatible tiles. The fixed model chose
four single-call grids. GF(2) chose three nine-call grids and one 289-call
grid with 14,506 nodes. Both retained 124 local hits. Reuse retained all
112 padded tiles. The measured differences in setup between the three
reuse-capable policies are small relative to the single-run uncertainty.

[Reproduction and data contract](../../pixelflow-pipeline/examples/joint/guide.md#code-reuse-on-large-producers)
