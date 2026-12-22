# desloppify/src/model

**Is.** The [reviewer's](../../intent.md) mapping from a requested level
and provider to a concrete model identifier.

## Owns
- [ModelLevel](mod.rs) orders `Lite`, `Fast`, `Strong` and `Frontier`.
  Rule files encode them as 1 through 4. `TryFrom<u64>` rejects other
  values. `above` moves one level and returns `None` at Frontier.
- `Provider::model` maps each combination of Anthropic or Gemini and
  level to one name. The exhaustive match requires an explicit mapping
  for every added provider or level.

## Never
- [Rules](../rule/intent.md) select decision and explanation levels.
  [Review](../review/intent.md) controls escalation, naming and synthesis.
  Model lookup has no default arm, retry policy or access to a rule.
- [Agents](../agent/intent.md) own request formatting, token limits,
  concurrency and CLI effort. [System One](../decide/intent.md) chooses
  its own service model outside this ladder.

## Contract
[Module API](mod.rs) exposes `Provider`, `ModelLevel` and
`LevelOutOfRange`. Only crate code can ask for a concrete model or the
next level. [Rig](../agent/rig.rs) uses the selected provider and
[Claude Code](../agent/claude_code.rs) uses the Anthropic mapping.

## Enforced by
- [Rule validation](../rule/file.rs) compares the ordered levels and
  refuses an explanation below its decision. [Loader tests](../../tests/rule.rs)
  exercise the range and ordering errors.
- [Review tests](../../tests/review.rs) exercise the `unsure` ladder and
  explanation ceiling. [Transcript tests](../../tests/transcript.rs)
  pin the levels used at each stage through a scripted agent.

## Behind
December 2026. The tests check requested levels without contacting a
provider, so they cannot show whether a configured identifier is served.
CLI thinking effort is a second level-indexed table. Recheck that table
alongside the identifier mapping when revising the ladder.

## Decided in
[Backends](../../README.md#backends) ·
[Review stages](../../README.md#how-a-review-runs) ·
[Module index](../../../docs/MODULES.md)
