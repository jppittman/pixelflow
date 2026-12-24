# Offline packed CPU schedule prediction on M2 Max

Use a known or estimated fraction of set bits in A. No timing or matrix scan happens at prediction time. All AArch64 targets use the NEON fit. Other targets and invalid densities return None. The timings below were measured on an M2 Max. Prediction error on other NEON processors is unmeasured.

```rust
use pixelflow_codegen::packed::{Calibration, Program};
use std::time::Duration;

let frontier = Calibration::PlatformLocal.predict(product, 0.35)?;
let point = frontier.pick(2 * 1024 * 1024, Duration::from_millis(2));
let mut code = Program::from_plan(point.plan);
code.execute([&a, &b], &mut out).unwrap();
```

The example caps temporary storage at 2 MiB and charges 2 ms/MiB. Scratch bytes are exact. Time is an estimate for a warm single-threaded multiply of already packed rows, excluding allocation. An M2 Max release microbenchmark of prediction plus picking for M=1024, K=N=4096, density 0.55, with 19 candidates took 1.99 µs median across 11 batches of 10,000 calls.

## Protocol

```sh
python3 scripts/packed_lhs.py > cases.txt
cargo run --release -p pixelflow-codegen --example packed_picker -- --lhs < cases.txt > times.csv
cargo run --quiet -p pixelflow-search --example fit_rows < times.csv > scored.csv
python3 scripts/score_rows.py < scored.csv
```

The generator uses independently shuffled Latin strata in five dimensions. Project M onto multiples of 128 through 1024 and K onto multiples of 256 through 4096. For N, sample powers of two from 256 to 4096 (96 training, 32 held out), then other multiples of 128 from 384 through 3968 (64 training, 24 held out). The initial experiment ran these two batches in separate processes. Use independent Bernoulli rates from 1% to 99% for A and B. Shapes and nominal density values are disjoint across splits. The repeat reruns only held-out cases with identical input seeds, keeping all training rows fixed.

All candidates were checked against a reference before timing. Fit 32 coefficients by ridge regression on log time relative to estimated leaf work, using 1,808 training medians. Estimate effective A density from the distribution of XOR operand counts at each recursion level. B density varies as a control because selected rows are consumed whole. Structured sparsity, very small problems, other CPUs and cold-cache behavior remain unvalidated.

## Held-out results

Each sweep timed 614 plans across 56 cases. Exact frontier equality requires matching every depth and panel. The 136 budget comparisons use every distinct scratch size for each case. Slowdowns are geometric means relative to that case's measured optimum.

| Metric | Initial | Repeat |
| --- | ---: | ---: |
| Entire frontier correct | 31/56 | 32/56 |
| Correct depth set | 53/56 | 53/56 |
| Correct points / predicted / actual | 42/72/69 | 44/72/69 |
| Median absolute latency error | 5.48% | 5.17% |
| Fastest exact | 32/56 | 33/56 |
| Fastest within 5% | 51/56 | 53/56 |
| Budgeted within 5% | 128/136 | 131/136 |
| Budgeted overhead | 1.38% | 1.38% |
| Previous picker budgeted overhead | 10.61% | 10.55% |
| Worst budgeted overhead | 13.49% | 18.35% |

Measured frontiers themselves agreed on 45/56 cases. In the repeat, exact recovery was 27/32 on power-of-two widths and 5/24 on irregular widths. The largest miss in both was M=640, K=4096, N=3328, A density 3.52%. The model chose 256-row panels where 128 won.

| Time penalty per MiB | Initial objective overhead | Repeat objective overhead |
| --- | ---: | ---: |
| 0 ms | 1.49% | 1.49% |
| 0.25 ms | 1.58% | 1.59% |
| 1 ms | 1.43% | 1.41% |
| 4 ms | 1.26% | 1.23% |
| 16 ms | 1.34% | 1.34% |
