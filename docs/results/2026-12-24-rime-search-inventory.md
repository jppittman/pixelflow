# Rime search inventory and priced code reuse

## What the 282 counted

A 960×540 Rime scene with 12 CPU workers, the explicit local policy and 768
applications per searched row went through the following requests at setup.
The trace starts from `0ee95edf7`. The original study used on-demand SVG code.
A second fixture linked the full SVG inventory. Both ran the same 282 searches.

| Original request | Searches | Distinct code keys | Time in row compiler | Same-key repeats |
| --- | ---: | ---: | ---: | ---: |
| 148 exact spatial producers | 148 | 24 | 0.909 s | 124 |
| 112 filtered producers and 20 partial edges | 132 | 124 | 2.948 s | 8 |
| 960×8 and 960×4 residual bands | 2 | 2 | 47.872 s | 0 |
| Total | 282 | 150 | 51.730 s | 132 |

The original timed run spent 0.889 s on repeated code keys. All 132 repeats
had different capture bindings and emitted identical bytes to the first
request with that key. The full AOT control had 127 registered entries at
the first request. Sixteen requests had exact linked entries. A bounded
producer could also use a linked tile of a different size by cropping its
published rectangle. Raw counts of exact hits miss that option.

An ordered traversal of the reachable classes after saturation in the
incremental probe gave 124 groups, the same partition as the input jobs.
Eighteen groups generated multiple executable shapes. Different request
shapes can require different extraction prices even on a common graph.
Both bands had 44,889 reachable classes and the same chosen expression.
They produced distinct binaries. These measurements only compare one
fixed search configuration. A diagnostic hash cannot authorize reuse.

The frame storage extraction, 40 index emissions, one traversal decision
and six unrelated setup extractions sit outside the 282. All six index
offers won. The index producers already had their selected expressions.
No new row search was required for those 40 entries.

## Where the time went

In the instrumented original run, 1.223 s of the 51.730 s went to saturation.
Extraction took 47.894 s, including 47.438 s of whole-root refinement.
The separate frame storage extraction took 34.535 s. Do not add nested
timers to their parent totals. With the packed incremental extractor alone
the frame storage stage took 0.466 s and the two residual row compilations
took 15.729 s together. These individual diagnostic runs included tracing
and concurrent activity. The graph fingerprint pass ran only on the packed
probe. The original, AOT and incremental traces matched on all 282 input
structures, selected DAGs and emitted code hashes.

## What chooses reuse

[FrameImages](../../pixelflow-codegen/src/jit_cache/images.rs) enumerates
compatible binaries. [SearchModel::choose_image](../../pixelflow-search/src/egraph/decision/image.rs)
compares one fresh alternative with those offers before incurring search.
It uses [the cache matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs)
and the existing local row, tile or producer focus. The scheduler sees one
aligned batch and observers see inputs, weights and priorities. Fresh wins
a tie. The default linear prices assign one setup unit to compilation and
zero to compatible image reuse. These are prior weights, not fitted timings.

| Alternative | Active inputs |
| --- | --- |
| `calls.materialize` | One setup, one program, source nodes and call count |
| `calls.reuse` | Code bytes, call count and duplicate samples outside the grid |

The decision is a physical implementation choice in the e-graph policy.
No code address or cached pixel is inserted as an algebraic equality.
Full canonical structure, composition, checkpoint, slot kind and extent
govern compatibility. Only bounded producers permit padded coverage.
Source rows, selected expressions and optional traversal tiles have separate
ABIs or different search obligations. A cached negative traversal answer
cannot veto an explicit policy. Each winner binds the current request's
inputs. Sharing computed samples also requires equal data. A callback can
vary across trials, so freshly scheduled code remains local to its planning
context. Explicit searches still bypass persistent saturation memoization.

## Reproducing the control

Build with `PF_PRICING=learned`, keep the same executable, fixture, 768
applications and 12 workers, and set `PF_PATH_AUDIT=1`. With the local
checkpoint, change only the active `calls.reuse.bytes` coefficient from
zero to one at row scope. The forced-fresh policy uses an always-on local
gate with all other reuse coefficients set to their priors. Check for
`IMAGE_CHOICE`, `IMAGE_HIT`, `IMAGE_FRESH` and `LOCAL_SEARCH` before
`SERVER_READY`. Each search still commits 768 applications. A reuse hit
emits no hypothetical downstream choices. Count setup separately from
bind and render. The benchmark includes a shared compatibility adapter
for the existing Vesper fixture. No game or art changes ship here.

## Final intervention

This pair used a single executable including the packed panel shared with the
host multiplication path. It ran once per policy in separate processes.
Every fresh search exhausted its 768 applications. All six index offers
survived in both cases and both emitted 40 already-selected index entries.

| Row image price | Searches | Applications | Scene setup | Median bind + render | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Force fresh | 282 | 216,576 | 22.47 s | 16.15 ms | 21.35 ms |
| Allow reuse | 26 | 19,968 | 19.58 s | 16.14 ms | 21.00 ms |

Twenty-four exact rows compiled once and satisfied another 124 requests
with different bindings. The 112 filtered planes each took a linked tile
that covered the whole grid including the 20 edge requests. Both residual
bands still ran search. The observed setup reduction was 2.89 s. The setup
difference also appeared in two preliminary pairs on the preceding build.
These process timings include audit logging. System load varied.

After 12 warmups, four passes over 100 frames alternated policy order.
Reuse won 205 of 400 pairs. The median paired ratio changed by −0.09%.
Rendering was effectively flat. In the captured 100-frame pass, 2,590 of
51,840,000 pixel positions differed, at most one level per channel. The
forced-fresh control reproduced the original AOT capture on 100 of 100
frames. The selected algebraic terms in the earlier incremental control
matched independently of this image comparison.

The remaining large cost is residual extraction. Reusing the row image
cannot combine the two extents. Any cross-extent optimization needs to
preserve the common graph and re-evaluate the shape-dependent price.
