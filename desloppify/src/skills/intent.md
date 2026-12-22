# desloppify/src/skills

**Is.** The [reviewer's](../../intent.md) read-only lookup of named,
shared instructions for [rule loading](../rule/intent.md).

## Owns
- [Directory loading](load.rs) checks each direct child for `SKILL.md`
  and uses the child's UTF-8 name as its key. It stores the complete
  text in a sorted map. A missing root yields an empty set and entries
  without a matching file are skipped.
- Opening a present directory, decoding a skill name and reading the
  selected text can return errors. The loader supplies path context
  for the directory and file reads.

## Never
- No interpretation, trimming, prompt composition or default skills.
  The [rule reader](../rule/file.rs) resolves every requested name,
  rejects unknown names and appends each text in rule order.
- No rule decisions, source files under review, model selection or
  post-load public mutation. A module's [local intent](../review/module.rs)
  is separate context chosen from the file being reviewed.

## Contract
[Module API](mod.rs) exposes `load(dir) -> Result<Skills>` and
`Skills::get(name) -> Option<&str>`. [CLI startup](../main.rs) loads
this directory before loading rules. The shipped texts cover [behavioral
contracts](../../skills/behavioral-contracts/SKILL.md), [architecture](../../skills/pixelflow-architecture/SKILL.md)
and [style](../../skills/style-guide/SKILL.md).

## Enforced by
- [Rule tests](../../tests/rule.rs) reject unknown skill names before a
  call is made. [Shipped rules](../../tests/shipped_rules.rs) load against
  the checked-in skills, exercising the same lookup as the CLI.
- [Transcript tests](../../tests/transcript.rs) expose changes in the
  text assembled for the scripted review.

## Behind
December 2026. Architecture and style are short, separately maintained
texts. Compare them to [agent instructions](../../../AGENTS.md) and
[style guidance](../../../docs/process/STYLE.md) after changes. The
[ontology](../../../.claude/skills/ontology/SKILL.md) is linked instead.
`exists` and `is_file` can conflate inaccessible paths with absence.

## Decided in
[Review rules and skills](../../README.md) ·
[Location of review knowledge](../../../docs/process/2026-10-15-intent-lives-with-the-module.md) ·
[Module index](../../../docs/MODULES.md)
