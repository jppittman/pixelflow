# Joint terminal timing credit on 12 held-out shaders

On an M2 Max, the best experimental checkpoint reduced execution time by **2.04%** against upstream across the suite. It lost on seven shaders and on validation. The largest improvement required two decisions in different compiler stages. Production defaults remain unchanged.

## Design

The [joint trainer](../../pixelflow-pipeline/examples/joint/intent.md) runs on the local integration based at `5d9ad2a42`. Upstream was fetched and pinned at `8f10d92ea`. The Rust version was 1.100.0. A single seeded fit used 31 training inputs, including three Metal workloads, and seven CPU validation inputs. The twelve 64×64 evaluation shaders never entered the fit or checkpoint selection.

The policy samples binary selectors for alternative row vectors across the compiler. Each pair changes one selector and holds the rest fixed through the entire compilation. The conditional derivative is the difference between the two terminal costs. Median execution time per output supplies those costs. Compilation is measured separately. This is a stochastic estimate for row selectors, with one proposed vector per row per epoch. It does not yield an independent gradient for every coefficient, rule match or call site.

Four epochs at seed 20261224, up to six contexts per row and 16 interleaved rounds per distinct pair produced the following counts.

| Observation | Pairs | Rows |
|---|---:|---:|
| Tried a different row vector | 1,680 | 94 |
| Target actually evaluated in both arms | 1,496 | 94 |
| Different executable or GPU schedule and nonzero timing delta | 280 | 48 |
| Updated at least once | 15 updates | 14 |

Of the 280 informative pairs, 277 ran on CPU and three on Metal. The stock register-reuse policy elides move ordering. A second census set the register home weight to 2 in both arms for that conditional comparison. Guided examples permit 24 applications. A smaller sampled class budget can be exhausted on insertion. Fourteen guided arms reported that stop. The measurement included their actual residuals. A concurrent-build pilot failed clock calibration and an initial fit exposed an incorrect assumption that every guided compilation must fire a rule. Both incomplete runs were discarded.

The best learned checkpoint, zero-based epoch 1, was **1.21% slower** on the seven validation cases by mean relative change. The trainer selected stock for deployment. Following the experiment protocol, the best learned checkpoint was separately frozen for comparison. It changed 15 coefficients across nine rows. Its SHA-256 digest was `b9b37dabd6ecc9061994557328d85536a4730194f3942ea71784d810dce18589`.

## Matched comparison

The first comparison stopped at PBR. The same source file had produced different input expressions under the two Rust macro compilers. The [paired build](../../pixelflow-pipeline/examples/joint_eval/build_paired.py) uses upstream's macro for the fixture declarations in both builds. Runtime search and emission use each revision's actual implementation. Comparisons require identical serialized source and uniform values. The measurement starts at fresh runtime selection and ends after emission for compilation. Separate warmed calls measure execution. Rust compilation is outside both intervals.

Each comparison used all six orders of three fresh processes per shader, 31 timed batches of 32 calls per process. Percentages below use the geometric mean of the 12 within-shader median paired time ratios against upstream. Negative values mean less time. The last three rows are diagnostic controls. The weights remained frozen.

| Policy | Execution | Compile | Caps below upstream |
|---|---:|---:|---:|
| Integration defaults | −0.95% | +192.10% | 0 |
| Joint candidate | −2.04% | −48.94% | 9 |
| Joint candidate with original budget rows | −2.14% | +9.99% | 0 |
| Budget rows alone | −0.58% | +30.47% | 9 |
| Shared-pass gate alone | +0.35% | +10.95% | 0 |

The joint candidate used **0.97% less execution time** than the untrained integration. Its median shader was 0.84% slower than upstream. Leaving out one paired repeat at a time yielded aggregate changes of −2.24% to −1.88%. Leaving out just `rime_lace` reversed the result to **1.43% slower**. The gain is sensitive to workload composition. The experiments matched hard caps or used smaller ones. Actual compile wall times differed.

The candidate changed 11 of 12 native images and 10 extracted expressions versus upstream. A total of 10,649 of 49,152 output words differed, with no mismatched nonfinite values. Maximum absolute difference was 0.022783 on `rime_frost_crystals`. These are diagnostics under PixelFlow's algebraic contract. No pixel tolerance was used to train, reject or select a candidate.

## Which decisions mattered

[Single-row removals](../../pixelflow-pipeline/examples/joint_eval/influence.py) changed images for six of the nine changed rows. Restoring the shared-pass gate changed the expression on eight shaders. The learned `run_shared.repeated` weight of 3 makes the compiler skip the shared pass whenever the tree and shared cost differ by at least one unit in the positive direction. Only one of six sampled training pairs changed code when this update was accepted. Skipping that pass alone did not explain the speedup.

A subsequent [eight-way diagnostic](../../pixelflow-pipeline/examples/joint_eval/interaction.py) varied the gate, guard placement and eviction prices on `rime_lace`. Every combination ran in every position over eight blocks. The table gives median nanoseconds per output with the stock shared-pass gate. Each program retained the same expression in this slice.

| Guard placement | Stock eviction | Learned eviction |
|---|---:|---:|
| Stock | 6.479 | 6.463 |
| Learned | 6.487 | 4.328 |

All eight variants returned identical outputs. The learned guard policy keeps repeated tests separate. Eviction then prices nearness, rematerialization and prior storage differently. Together they cut execution time by 33.2%, even though allocated frame slots rose from 24 to 27. This is a post-evaluation diagnosis. The fit did not explicitly identify this interaction. No weights were changed based on the test results.

## Reproduction

Use separate target directories for the pinned upstream checkout and the integration. In the following commands `MAIN` points to a clean detached checkout of `8f10d92ea`. Run from the integration root on a Mac with Metal. Set `RUSTC_WRAPPER=` and use fresh output paths.

```sh
set -eu
export RUSTC_WRAPPER=
OUT="$(mktemp -d)"
E=pixelflow-pipeline/examples
J="$E/joint_eval"
export CARGO_TARGET_DIR="$OUT/integration"
cargo run --locked --release -p pixelflow-pipeline --features metal-schedule-bench \
  --example joint_credit -- "$OUT/fit" 20261224 4 6 16
python3 -B "$E/joint/audit.py" "$OUT/fit" "$OUT/coverage.tsv"
mkdir -p "$MAIN/$J"
cp "$E/joint_eval.rs" "$MAIN/$E/"
cp "$J/main_backend.rs" "$MAIN/$J/backend.rs"
(cd "$MAIN" && CARGO_TARGET_DIR="$OUT/upstream" cargo build --locked --release \
  -p pixelflow-pipeline --example joint_eval)
MACRO="$(find "$OUT/upstream" -name 'libpixelflow_compiler-*.dylib')"
python3 -B "$J/build_paired.py" "$MACRO"
python3 -B "$J/compare.py" "$OUT/fit/epoch-1.tsv" "$OUT/comparison" \
  --main "$OUT/upstream/release/examples/joint_eval" \
  --integrated "$OUT/integration/release/examples/paired_eval"
python3 -B "$J/verify.py" "$OUT/comparison"
```

Training uses hardware measurements. New fits can choose a different epoch and produce a different matrix. To replay this exact comparison, supply the archived `epoch-1.tsv` in place of the newly generated candidate. The optional Metal suite observes only run height. The CPU comparison cannot establish GPU or full-frame performance.
