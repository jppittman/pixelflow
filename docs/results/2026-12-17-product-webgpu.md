# WebGPU prices for finite demands

I ran a release WASI worker through the [shared browser driver](../../pixelflow-runtime/src/platform/web/runtime.js)
in headless Chrome on Apple Metal 3. The field sums the entries up to
and including each index of an immutable table with value `i % 19 - 9`.
I compiled it with `grid.compile` and `grid.prepare_product` on the
same [WebGPU lattice](../../pixelflow-core/src/lattice/backend/webgpu.rs).
The direct path visits the original domain for each output.

Each pull column is a median of eleven full pulls in milliseconds after
one warm-up. I alternated which program ran first and checked every
output against an independent integer running total outside the timer.
Pull times include the worker bridge, dispatch and final readback.
Compilation columns show one setup measurement per program after device
creation. Both programs use the same captured table.

| Points | Factors | Direct setup | Staged setup | Direct pull | Staged pull |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | 64 × 128 | 8.120 | 28.224 | 3.515 | 0.459 |
| 44,100 | 21 × 30 × 70 | 2.314 | 28.505 | 13.699 | 0.449 |
| 65,537 | 32 × 32 × 128 | 2.479 | 29.125 | 23.960 | 0.475 |

The last shape includes identity padding. The initial device prices
charge 1.3 billion relative units per cold stage and five million per
launch. This keeps 44,100 direct on a single use and allows prepared
products to amortize compilation. Prices are estimates for this adapter.
During a larger run including a forced 262,144-point direct comparison,
Metal stopped the command buffer for interactivity. No timing from that
run is included. Automatic selection at 262,144 used a staged product and
passed the pointwise check.

A separate browser run checked the [input binding contract](../../pixelflow-core/src/lattice/backend/webgpu.rs)
with dynamic inputs and retained results at 67, 44,100, 65,537 and
4,194,305 points. The last grid crossed the workgroup limit on one
axis. The driver submitted one command buffer per pull and read only
the final result. Hardware tests require a WebGPU-capable browser.
Host tests in [the shader emitter](../../pixelflow-codegen/src/wgsl.rs)
cover the grid bounds and binding layout without a device.
