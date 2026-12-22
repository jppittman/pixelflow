# desloppify/src/review

**Is.** The [reviewer's](../../intent.md) orchestration of rules and
evidence into an ordered report, named concerns and optional synthesis.

## Owns
- [Planning](plan.rs) groups [rules](../rule/intent.md) by unit and
  context on each file, sharing [snippets](../snippet/intent.md). Crate
  groups gather files under path headers once per rule and crate.
- [Module lookup](module.rs) shows an implementation's local root outline
  when requested. `module_intent` also reads the nearest `intent.md`,
  checking each directory through the first Cargo manifest inclusive.
  A root file gets no duplicate root outline.
- [Execution](run.rs) asks [System One](../decide/intent.md) about a
  unit's rules together. A known outcome at the minimum confidence or
  higher settles that rule. Otherwise [Ask](../agent/intent.md) starts
  at the rule's decision level. `unsure` climbs the [ladder](../model/intent.md)
  up to its explanation level. Only a violation triggers explanation.
- [Identification](identify.rs) groups at least three findings from two
  or more rules in one module. Fast calls name concerns, then describe
  them without code. [Synthesis](synthesize.rs) asks Frontier once if
  there are findings, relating diagnoses and proposed fixes to evidence.

## Never
- No provider IDs, service credentials or rule-specific verdict logic.
  A System One outage goes into the report and sends all questions on.
  Retain independent findings when one call fails.
- Validate [model replies](reply.rs) and resolve [positions](numbering.rs)
  against the exact list shown. Reject out-of-range references. Sort
  findings by path, line, rule, outcome and message before numbering.

## Contract
[Public API](mod.rs) exposes `plan`, `Call` and `Session::new`.
`settling_at` checks a threshold from zero to one. `review` produces
`Report`, `identify` adds `Thing` values and `synthesize` returns optional
`Synthesis` containing review, diagnoses and roots. `FindingIx`, `ThingIx`
and `DiagnosisIx` distinguish references to different collections.

## Enforced by
[Scripted reviews](../../tests/review.rs) check concurrency, confidence,
unknown references, nearest intent, root selection and escalation.
[Transcript tests](../../tests/transcript.rs) compare prompts, schemas,
levels and report data to the [recording](../../tests/golden/transcript.txt).

## Behind
December 2026. Crate groups currently omit root and intent. `root_outline`
checks the local directory and its sibling Rust file. `containing` climbs
for a directory with a root file. These can disagree. `shape` only removes
adjacent duplicate outlines. Source line numbers are unchecked even though
references to numbered findings are checked.

## Decided in
[Review stages](../../README.md#how-a-review-runs) ·
[Local intent](../../../docs/process/2026-10-15-intent-lives-with-the-module.md) ·
[Target design proposal](../../../docs/process/2026-10-31-a-call-is-about-a-target.md) ·
[Module index](../../../docs/MODULES.md)
