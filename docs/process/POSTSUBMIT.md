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
**125%**, then confirms only the flagged benchmark targets (capped at 10
candidates and a 20-minute budget) with a **same-runner paired A/B run**:
`HEAD` and the push's `before` commit (`github.event.before`, falling back to
`HEAD~1` if `before` is unavailable in history, in a detached `git worktree`
with its own `CARGO_TARGET_DIR`) are benchmarked back-to-back across 3 paired
rounds on the same VM. If every candidate's paired median stays within **25%**,
the job concludes `success` and posts no alert.

When the same-runner paired median reproduces a slowdown above **25%**, the job
fails and reports the affected benchmark names and paired timings to the single
open `performance-regression` issue (creating one if none is open). Each report
embeds an HTML comment marker (`<!-- benchmark-regression-sha:<full-sha> -->`);
before commenting, the workflow queries the open issue body and all paginated
comments for that marker so retrying a failed run for the same commit posts at
most one report.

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
