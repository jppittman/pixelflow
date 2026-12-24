# Which tests run where

**Status:** plan of record (2026-12-23). What a test asserts is
[the as-if contract](2026-10-13-tests-check-the-as-if-contract.md)'s subject.
This page is about when it runs. What each slow test costs and is worth is
measured in [the test-suite sweep](../results/2026-12-23-test-suite-value.md).

## Four tiers

| Tier | Command | When | Wait |
|---|---|---|---|
| **Edit** | `cargo test -p <crate>` | after each change, on the crate changed | seconds |
| **Push** | `cargo test --workspace` | once, before pushing | about a minute, plus the build |
| **Presubmit** | `rust.yaml` | every PR | CI |
| **Postsubmit** | `postsubmit-flake-detection.yaml` | every commit on `main` | nobody |

Nobody, person or agent, runs a wider tier by hand to check a change. Each adds
something a machine at a desk does not have:

- **Presubmit** adds `--all-features`, the tests inside examples (`--examples`;
  Cargo builds an example by default and never runs its tests), macOS (informational for now,
  `macos.yaml`), doctests under every feature, the
  smoke set at each x86-64 ISA tier, a real X server and Node.
- **Postsubmit** adds the workspace at each ISA tier, five repetitions to tell a
  flaky test from a broken commit, and the postsubmit tests below.

Run a wider one locally only to reproduce a failure CI reported.

## The budget

A test has **30 seconds**, and nextest kills it and names it at that point
(`.config/nextest.toml`). It is reported as slow at 10. Most tests take
milliseconds; on 2026-12-23 ten of 3,791 took over two seconds.

When a test is over, in this order:

1. **Buy the same check for less.** Nearly every slow test here was slow by
   accident: compiling a kernel for each point rather than once, or measuring
   the same thing in three processes. nextest runs each `#[test]` in a process
   of its own, so a `OnceLock` shared by three tests is computed three times.
2. **Move it to postsubmit**, if something cheaper in presubmit already covers
   the behavior and this is the exhaustive form.
3. **Delete it**, if nobody would act on its failure.

Raising the budget is not on the list.

## A postsubmit test

Put it in a module named `postsubmit` and ignore it, with the reason:

```rust
mod postsubmit {
    #[test]
    #[ignore = "postsubmit: 50 CPU-seconds, and the sampled round trips cover every binade"]
    fn exhaustive_round_trip_over_all_f32_bit_patterns() { /* ... */ }
}
```

The module name is what the workflow selects on. An ignored test anywhere else
is one that needs something no runner has (a Metal device, a dump directory) or
is a benchmark; if it is a correctness check, no job runs it. To run the tier:

```sh
cargo nextest run --workspace --all-features --run-ignored only \
  -E 'test(/(^|::)postsubmit::/)'
```

A postsubmit failure proposes a revert, so a test belongs there only if a
failure of it alone would justify one. A pin that a correct change moves, such as
a golden or a fingerprint, stays in presubmit, where its author can update it.

## Why the compiler is optimized in the dev profile

The suite's time is the e-graph and the JIT, running as debug code. The dev
profile builds `pixelflow-ir`, `pixelflow-search` and `pixelflow-codegen` at
`opt-level = 1`, which took the workspace run from 5m23s to 1m02s before any
test changed. The price is 30 seconds on a cold build and 35 on a rebuild after
editing `pixelflow-ir`. Optimizing every crate saved one more second of running
and cost five more minutes of building.
