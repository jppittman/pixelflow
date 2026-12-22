# desloppify/src/snippet

**Is.** The [reviewer's](../../intent.md) conversion from source text to
numbered evidence for a [rule](../rule/intent.md).

## Owns
- [Capture](capture.rs) returns whole files, outlines or parts selected
  by a compiled [language query](../language/intent.md). Parts start at
  `@target`, end at `@cut` when present and retain one-based line numbers.
- Skip parts inside recognized test modules and sort by first line.
  `Group::Each` keeps separate snippets. `File` and `Crate` join matching
  parts within a file, separating them with a visible gap.
- An outline elides outermost function bodies as `{ … }`. It omits body
  lines and keeps source numbers on the remaining lines so a finding
  can name its original location.

## Never
- No filesystem reads, rule-specific queries, model calls or judgments.
  [Planning](../review/plan.rs) reads files and joins crate-wide snippets
  under path headers. [Module lookup](../review/module.rs) requests an
  outline when a rule needs the surrounding interface.
- No invented snippet when no query or part matches. Grammar setup
  failure, no parse tree or a body query without a target returns an
  error. A recovered tree may still contain syntax errors.

## Contract
[Private module surface](mod.rs) provides `snippets(rule, language, source)`
and `outline(language, source)`. A `Snippet` contains `first_line` and
`numbered`. The implementation is private to the module.

## Enforced by
- [Shipped rules](../../tests/shipped_rules.rs) check joined signatures,
  individual types and functions, test-module filtering, root outlines
  and source numbers using the planned prompts.
- [Review tests](../../tests/review.rs) check that a crate call can
  still report the correct file for each finding.

## Behind
December 2026. Test filtering applies to parts. Outlines still contain
test-module signatures and full-file units include the source verbatim.
The line-based outline writer stops after the first elided body on a
line, so another item on that line can disappear with it.

## Decided in
[Review stages](../../README.md#how-a-review-runs) ·
[Module layout](../../README.md#layout) ·
[Module index](../../../docs/MODULES.md)
