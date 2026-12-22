# desloppify/src/rule

**Is.** The [reviewer's](../../intent.md) validated representation of
one question, the code it applies to and a closed set of outcomes.

## Owns
- [File loader](file.rs) reads JSON, derives each ID from its file stem,
  resolves [skills](../skills/intent.md) in declared order and sorts the
  loaded collection by ID. An error aborts the load with file context.
- Each decision has fine and violation outcomes. Reserve `unsure` for
  uncertainty, reject overlap and require `explain >= decide` within
  the [model level range](../model/intent.md).
- [Path matching](files.rs) strips current-directory components, treats
  an empty include list as unrestricted, uses literal separators for
  globs and gives exclusions precedence.
- Whole files and outlines need no grouping. Part units specify what to
  extract and how to group it. Compile the [language](../language/intent.md)
  queries once, requiring `@target` and recording an optional `@cut`.

## Never
- No reading code under review, calling agents or hard-coding a shipped
  rule's judgment. [Snippets](../snippet/intent.md) supply evidence.
  [Review](../review/intent.md) applies the outcome and context policy.
- Reject unknown fields, missing skills, invalid globs, unsupported
  levels and grouping on a whole-file unit before scheduling calls.

## Contract
[Module API](mod.rs) exposes `load_dir`, `Rule` and `Levels`. Only `id`
and `levels` are public fields of a rule. `Decision`, `Verdict`, `Files`,
`Part`, `Unit`, `Group` and `Surroundings` are crate-private. See [the module contract rule](../../rules/mod-rs-is-a-contract.json)
for a file decision that requests module intent.

## Enforced by
- [Loader tests](../../tests/rule.rs) check both accepted records and
  individual refusal paths. `deny_unknown_fields` guards the schema.
- [Shipped rule tests](../../tests/shipped_rules.rs) load the entire set
  and inspect the selected text and repository-relative path filters.

## Behind
December 2026. `BTreeMap` orders each set of outcomes by name, despite
a file-order comment. Duplicate keys inside one JSON object can be
overwritten before cross-set validation. A crate group can request module
context, but the [planner](../review/plan.rs) sets both fields to `None`.

## Decided in
[Review design and rule format](../../README.md) ·
[Intent as review context](../../../docs/process/2026-10-15-intent-lives-with-the-module.md) ·
[Module index](../../../docs/MODULES.md)
