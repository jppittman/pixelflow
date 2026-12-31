# Post-submit quality pipeline

Three workflows run against every push to `main`. Together they answer: did
this commit break tests, make them flaky, or slow the hot paths — and if it
broke them, who backs it out?

```
push to main
  ├── Postsubmit Flake Detection ──(conclusion: failure)──▶ Automatic Revert
  │     test:       5× per (OS, suite); flaky ⇒ issue, consistent ⇒ fail
  │                 then the postsubmit tier, 1× on Linux; any failure ⇒ fail
  │     isa-matrix: 1× per ISA level; any failure ⇒ fail, no flaky path
  └── Benchmark Regression Check
        Path filter → Criterion vs gh-pages → same-runner A/B >25% ⇒ deduped issue
```

## Flake detection (`postsubmit-flake-detection.yaml`)

Two independent jobs, two different policies, because they're answering "is
this failure real?" at different granularities.

### `test`: 5 iterations, flaky vs. consistent

Each (OS × suite) job builds the tests once, then runs the suite **5 times**
with nextest (per-test 30-second cap from `.config/nextest.toml`). The five
iterations classify the commit:

| Result | Meaning | Action |
|---|---|---|
| 5/5 pass | healthy | nothing |
| 1–4/5 fail | **flaky** | file/update a `flaky-test` issue; workflow stays green |
| 0/5 pass (or build fails) | **consistently broken** | workflow fails → automatic revert |

The distinction is the point: a flake reverted is a lie recorded (the next
commit "fixes" it by luck), and a hard breakage merely issue-filed rots on
main. The `flake-report` job runs with `continue-on-error` so an issue-filing
hiccup can never masquerade as a postsubmit failure and trigger a revert.

After the loop, the Linux `other-crates` job runs the **postsubmit tier** once:
the `#[ignore]`d tests in modules named `postsubmit`, which no presubmit job
runs ([`TESTING.md`](TESTING.md)). They are deterministic, so one failure is a
failure.

### `isa-matrix`: single run, no flaky path

Builds and lints once, then runs `cargo test --workspace` once per x86-64 ISA
tier (AVX2, AVX-512) this host's CPU supports — deliberately no retry, no
5-iteration classification. A test that only fails at one ISA level is
exactly as real a break as one that fails everywhere; retrying it would hide
the nondeterminism or ISA-specific bug it's surfacing, not resolve it. Any
failure fails the job outright, which fails the workflow and triggers the
automatic revert — including on a run where `test` above was merely flaky:
`flake-report`'s issue then says the revert was triggered/proposed because of
`isa-matrix`, not the flake, so it never claims a commit "was not reverted"
when it may in fact be reverted (or the revert PR may conflict or go
unmerged -- `automatic-revert.yaml` hasn't even run yet when this issue is
filed, since it only starts once this whole workflow concludes).

## Automatic revert (`automatic-revert.yaml`)

Fires on a failed flake-detection run. Creates a tracking issue and a revert
PR (branch `revert-failed-postsubmit-<sha7>`), with guards:

- **Dedup** — one revert branch per failing SHA, however many runs report it.
- **Loop guard** — if the failing commit is itself an automated revert,
  re-reverting would re-land the original bad commit; it escalates to an
  issue instead.
- **Merge commits** — reverted against the first parent (`-m 1`).
- **Conflicts** — a revert that doesn't apply cleanly becomes an issue
  asking for a manual revert, not a broken branch.

macOS is not part of this for now. It runs once per commit in `macos.yaml`,
which nothing follows, because a shortage of macOS runners failed the workflow
that proposes reverts.

Reverts are proposed as PRs, not pushed to `main` directly: presubmit still
gets to check that the revert itself builds.

## Benchmark regression (`benchmark_regression.yaml`)

At job start, `scripts/benchmark_regression.py classify-changes` diffs the push
range (`github.event.before..HEAD`). Pushes that touch only tests, documentation
(`docs/` or `*.md`), or `.github/workflows/` skip benchmark execution and
regression gating and finish green immediately. If `github.event.before` is
missing, all-zeros (e.g. a new branch), or absent from local git history, the
classifier conservatively runs benchmarks rather than falling back to `HEAD~1`.

For all other commits, the job runs
`cargo bench --workspace --benches -- --output-format bencher` and feeds the
result to `benchmark-action/github-action-benchmark` to publish trend data to
the `gh-pages` branch (`fail-on-alert: false`, `comment-on-alert: false`). Runs
are serialized by a concurrency group (`cancel-in-progress: false`) so
baselines land in commit order.

Because shared `ubuntu-latest` runners exhibit cross-host variance that easily
trips a 25% threshold on a single sample, `scripts/benchmark_regression.py
confirm-regressions` compares `benchmark_results/output.txt` against the
previous distinct commit in `gh-pages` to find candidate regressions above
**125%**, and then sorts each candidate into one of three groups:

- **Not this push's.** A benchmark is attributed to a push only when the push
  changes a file its package is built from: the package itself, a path
  dependency it reaches (`cargo metadata`), or a workspace-wide build input
  (the root `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.cargo/`).
  Tests and documentation do not count. Anything else is dropped before the
  A/B run.
- **Report-only.** The benchmarks in `REPORT_ONLY` time an OS thread handoff,
  which on a shared runner is mostly the host's scheduler. They are A/B tested
  and a slowdown above 25% goes to the job summary and to the
  `performance-regression` issue, headed as report-only; it never fails the
  job. Three paired rounds could not tell their noise from
  code: run 52241479064 measured +51% and +28% on two of them for a push that
  changed nothing they are built from. The per-round samples are logged so a
  statistic that could gate them can be chosen from recorded data.
- **Gated.** The rest.

The cap of 10 candidates is applied after that, one bench target at a time, and
gated candidates take their slots before report-only ones, so the noisiest
target cannot use every slot.

Every candidate that ends with no measurement is logged as
`not measured: <name> (<ratio>): <reason>` and listed in the job summary and in
any issue report. Some have no comparison to make: not this push's, over the
cap, or absent from the base commit. For the others the measurement failed: a
target could not be listed or built, `cargo bench` failed, or the time budget
ran out. One such failure makes the job red, with an error that calls it an
infrastructure failure. It files no issue and is not a verdict on the commit.
If the push cannot be diffed or `cargo metadata` fails, no candidate can be
attributed, and the confirmation step itself fails.

The survivors get a **same-runner paired A/B run** within a 20-minute budget:
`HEAD` and the push's `before` commit (`github.event.before`, falling back to
`HEAD~1` if `before` is unavailable in history, in a detached `git worktree`
with its own `CARGO_TARGET_DIR`) are benchmarked back-to-back across 3 paired
rounds on the same VM. Each round contributes log(HEAD time / base time).
The workflow publishes the count, mean and sample standard deviation of those
log ratios by package, target, benchmark and commit in
`gh-pages:dev/bench/paired-log-ratios-v1.json`. This includes candidates
that did not reproduce. Retrying a commit replaces its entry. A single valid
pair is recorded with null deviation and reported as a measurement failure.

The model assumes independent normal log ratios with a separate flat prior
on each push's mean and a common noise variance. A scaled inverse chi-square
prior with two degrees of freedom and scale log(1.05) supplies a starting
noise estimate even for identical rounded timings. The 5% scale is a modeling
choice. Each of the last nine eligible observations and the current push adds
n − 1 degrees of freedom and (n − 1) times the sample variance to the residual
sum of squares. The current mean has a Student t posterior centered on the
current sample mean, with scale sqrt(residual sum / total df / current n).
Past slowdowns do not shift that center. Pairing cancels shared machine speed.
Correlated rounds and systematic ordering effects can still bias the result.

Both gated and report-only benchmarks require at least **95% posterior
probability** that the current mean log ratio exceeds log(1.25) to trigger
an issue. This probability is conditional on the model. Only a gated
regression fails the job for performance. The workflow reports to the single
open `performance-regression` issue (creating one if none is open). Each report
embeds an HTML comment marker (`<!-- benchmark-regression-sha:<full-sha> -->`);
before commenting, the workflow queries the open issue body and all paginated
comments for that marker so retrying a failed run for the same commit posts at
most one report. A report-only slowdown goes to the same issue under its own
marker (`benchmark-report-only-sha`).

Perf regressions do **not** auto-revert: hosted-runner noise makes a
threshold breach evidence, not proof. The issue is the escalation path.

For the same reason this job is **postsubmit-only** and deliberately does not
run on pull requests. Even with same-runner A/B confirmation, postsubmit
attribution to a specific `main` commit and the deduplicated tracking issue are
what make the signal actionable.

`--benches` only works because every `[lib]` in the workspace sets
`bench = false` and every `[[bench]]` target is Criterion with
`harness = false` — the libtest harness rejects `--output-format bencher`.
Keep new crates on that convention or the benchmark job will fail at
flag-parse time.
