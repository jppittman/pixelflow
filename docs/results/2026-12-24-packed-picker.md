# Packed GF(2) schedule selection on Apple M2 Max

Run the following twice, keeping the second run for validation.

```sh
cargo run --release -p pixelflow-codegen --example packed_picker > timings.csv
python3 scripts/packed_picker.py < timings.csv
```

Each run checks all 423 plans against an independent reference on 40 dense shapes. Each shape contributes equally. Medians use 11 rotating rounds (7 above four billion scalar products). Inputs and outputs are native row words throughout. Timings include output initialization, set-bit iteration, panel passes, all Strassen sums and reconstruction. They exclude allocation, conversion from external formats and compilation. Scratch is reused across executions.

The grid search minimizes geometric mean time relative to the fastest measured plan per training shape. It chooses weights (16, 1, 1, 1, 0.05, 0, 1) for scans, traffic, updates, sums, traffic above 64 KiB, traffic above 128 KiB and panel count. Both runs independently fit the same weights on the same 24 training shapes. The 16 held-out shapes never enter the fit.

| Run and split | Exact | Within 5% | Geometric time ratio | Worst |
| --- | ---: | ---: | ---: | ---: |
| First, tuned offline, train | 17/24 | 22/24 | 1.016 | 1.163 |
| First, tuned offline, held | 7/16 | 8/16 | 1.280 | 3.764 |
| Repeat, compiled, train | 18/24 | 21/24 | 1.013 | 1.183 |
| Repeat, compiled, held | 9/16 | 12/16 | 1.031 | 1.181 |
| Repeat, unit weights, held | 0/16 | 2/16 | 1.893 | 5.203 |

On the repeat at 4096 square, direct traversal took 79.98 ms, best blocked traversal 36.44 ms and one Strassen level with 256-row panels 30.86 ms using 1.5 MiB scratch. The first run favored flat 64-row panels. These results indicate substantial variation across runs. Treat the prices as a dense host prior. They do not measure sparse operands, other CPUs, WebAssembly or GPU dispatch. The GPU path uses the portable indexed reduction, with no recursive host scheduling or readback between terms.

## Choosing a CPU schedule for a memory budget

For one-off calls, use `packed::Program::compile(product)`. For a repeated workload, profile representative data once. Each candidate gets a warmup and seven timed executions. The retained frontier stores plans and measurements only.

```rust
use pixelflow_codegen::packed::Program;
use std::time::Duration;

let limit = 2 * 1024 * 1024;
let frontier = Program::profile(product, [&a, &b], limit)?;
let choice = frontier.pick(limit, Duration::from_millis(2));
let mut code = Program::from_plan(choice.plan);
code.execute([&a, &b], &mut out)?;
```

The limit is temporary payload bytes, excluding inputs, output and allocator overhead. Profiling never allocates a candidate above its limit. A later larger limit cannot recover omitted plans. A price of zero selects minimum measured latency under the cap. At equal cost the smaller workspace wins. Inspect `points()` to see all nondominated choices, including points skipped by every linear price. The frontier is exact for the measured medians within this candidate set. Reprofile after changes to the host or workload.

On the 4096 repeat, 1.5 MiB saved 5.577 ms over zero scratch. Below about 3.72 ms/MiB the measured choice is one split. Above it, or with a 1 MiB cap, the blocked flat plan wins.
