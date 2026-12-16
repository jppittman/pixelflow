# Foldlight with sibling demand unions

On an Apple M2 Max, the [shared ownership pass](../../pixelflow-codegen/src/program/demand.rs) guarded 39 more definitions at each resolution. Metal source gained 19 conditional blocks. Foldlight became slightly slower. Some blocks skip only one absolute value or fused multiply-add, and building their masks can take several operations.

## Frame time

Local release measurements on December 15, 2026. Both configurations use the shared selector from [the previous comparison](2026-12-15-foldlight-metal.md). The baseline is `b23950015`. The paired harness was a local experiment that switched the union refinement off and on. Times are medians of run medians in milliseconds. The last column takes the median of the percentage changes **within** pairs because GPU clocks varied across runs.

| Drawable | Metric | Before | After | Paired change |
|---|---|---:|---:|---:|
| 960 × 540 | CPU wall | 0.8404 | 0.8477 | +0.5% |
| 960 × 540 | Metal wall | 0.2447 | 0.2474 | +1.2% |
| 960 × 540 | GPU execution | 0.0695 | 0.0712 | +2.3% |
| 1920 × 1080 | CPU wall | 3.1361 | 3.1782 | +1.0% |
| 1920 × 1080 | Metal wall | 0.4734 | 0.4772 | +0.7% |
| 1920 × 1080 | GPU execution | 0.2894 | 0.2966 | +1.3% |

CPU runs alternated two processes with 12 render workers each, one process rendering at a time. Each rendered one warmup trace and 12 measured traces of 300 frames per resolution. CPU results overlapped. All eight paired Metal runs had higher median GPU execution time with unions. Metal runs alternated order every frame, with four runs of 30 warmup and 900 measured frames per variant per resolution. GPU execution is included in synchronous Metal wall time. Neither timing includes presentation or vsync.

The two Metal programs agreed within one byte per channel every 50 trace frames. The [standard benchmark](../../pixelflow-runtime/examples/foldlight/bench.rs) also ran with separate release binaries for the base commit and working tree, four runs each. CPU/Metal comparisons passed, including the separate surface test at 1000 × 640.

## Metal setup

Six fresh compilations per configuration per size, in alternating ABBA groups. A different out-of-bounds X coordinate in the dispatch check made each source unique. Source sizes exclude the extra check. Setup includes table preparation and the Metal bridge. The bridge accounts for most of the added time.

| Drawable | Source bytes before → after | Bridge ms before → after | Setup ms before → after |
|---|---:|---:|---:|
| 960 × 540 | 87,854 → 89,343 | 118.66 → 123.81 | 198.04 → 203.66 |
| 1920 × 1080 | 88,102 → 89,599 | 117.16 → 122.88 | 229.54 → 234.98 |

The Wasm SIMD test in [web/mod.rs](../../pixelflow-codegen/src/web/mod.rs) verifies a different property. A shared gather skips an inaccessible table when both predicates reject the batch and traps when a lane needs it. Foldlight timings alone cannot establish that property. Browser frame times were not measured.

## Pricing union guards

The follow-up uses [the search latency prior](../../pixelflow-search/src/egraph/cost.rs) to sum the arithmetic in each coalesced block. Selection emits an extra branch only when that work exceeds the historical 16-cycle allowance plus the mask operations it would emit. The allowance came from the CPU selector before `90aa57cc5`. It is a heuristic on Metal. Both choices still emit the final blends. Ordinary arms and unions containing table accesses or folds keep their guards.

At both sizes the priced shader kept 7 of 19 additional branches. At 1080p, source size moved from 88,102 bytes originally to 89,599 with every union guarded and 88,588 with pricing. At 540p those sizes were 87,854, 89,343 and 88,338.

These are new paired comparisons on the same M2 Max using the protocol above. Each Metal baseline ran against the priced version in a separate process. Both comparisons produced byte-identical priced shader source at each size. Each CPU trace ran in all three configurations with the order rotated and reversed across rounds. The table gives median within-pair changes in time. Negative values mean faster.

| Priced relative to | Drawable | CPU wall | Metal wall | GPU execution |
|---|---|---:|---:|---:|
| Every union guarded | 960 × 540 | −0.74% | −0.74% | −3.26% |
| Every union guarded | 1920 × 1080 | +0.20% | −1.08% | −1.88% |
| Original selector | 960 × 540 | −0.10% | +0.24% | −1.16% |
| Original selector | 1920 × 1080 | +0.44% | +0.07% | −0.13% |

At 1080p, median GPU execution fell from 0.1997 to 0.1959 ms against full guarding. In the original selector comparison it went from 0.1956 to 0.1953 ms. CPU and Metal wall times remain close to the original selector.

| Baseline | Drawable | Fresh Metal setup, baseline → priced (ms) |
|---|---|---:|
| Every union guarded | 960 × 540 | 201.81 → 200.15 |
| Every union guarded | 1920 × 1080 | 235.77 → 232.87 |
| Original selector | 960 × 540 | 202.01 → 200.87 |
| Original selector | 1920 × 1080 | 231.14 → 234.34 |

The 1080p comparison still shows about 3.2 ms of additional fresh setup against the original. Six compilations per variant give limited precision. These timings cover CPU and Metal only.
