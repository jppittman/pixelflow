# Intent lives with the module

**Plan of record.** JP chose one `intent.md` per module directory on
2026-10-15. The December 2026 update extends coverage to test and example
modules and connects the notes through the [module map](../MODULES.md).

## 0. The decision

A reader should be able to open a module and learn what it means, what
decisions belong there, which invariants its callers rely on and how to
check them. Keep that explanation beside the contract. Use the
[master plan](../MASTER_PLAN.md) to place it in the larger system and
[Denotation](../DENOTATION.md) for the meaning of a kernel.

For example, the [register allocator](../../pixelflow-codegen/src/emit/regalloc/intent.md)
explains which component owns a register lease. The [native emitter](../../pixelflow-codegen/src/emit/intent.md)
explains how a target states its constraints. Each should send readers to
the other for decisions across that boundary. The [compiler path audit](../COMPILER_PATHS.md)
compares entry points that share an implementation or could converge.

## 1. The file

```markdown
# <module path>

**Is.** State the abstraction in one sentence.

## Owns
Explain the resource, representation or decision the module controls.

## Never
State the exclusions a reviewer can check and link to the responsible owner.

## Contract
Link to the module entry. Describe the public API, obligations and failure modes.

## Enforced by
Connect invariants to the types, rules, tests or scripts that enforce them.

## Behind
Date concrete gaps between intent and implementation. Link a plan if one exists.

## Decided in
Link the design notes and rulings behind this contract.
```

Aim for fewer than sixty lines. The check permits up to eighty. Keep the
headings in this order, each exactly once. If the entry already states
the contract, point to it and summarize what callers need to know.
Distinguish an implemented guarantee from an experiment or proposal.

## 2. Where

| Scope | Note | Links to include |
| --- | --- | --- |
| Each [workspace member](../../Cargo.toml) | Beside its manifest | Module map, crate entry and major collaborators |
| Each directory with `mod.rs` | Beside that file | Module map, its own `mod.rs` and nearest enclosing module or crate note |

The same rule covers [test support](../../core-term/tests/support/intent.md),
[internal tests](../../pixelflow-compiler/src/tests/intent.md) and
[examples](../../pixelflow-runtime/examples/foldlight/native/intent.md).
A crate whose entry itself uses `src/mod.rs` has both a
[crate note](../../pixelflow-codegen/intent.md) and a [source note](../../pixelflow-codegen/src/intent.md).
Flat implementation files share their enclosing note. Skip intervening
directories without a module when finding the parent.

Add a descriptive link from the [map](../MODULES.md) to each note. Link
to relevant children, peers, design documents and executable checks from
the note itself. Describe the handoff so someone following the link knows
which question the other module answers.

## 3. The personas fold in

The former crate-specific agent roles supplied purpose, invariants,
anti-patterns and public entries for the local notes. Cross-cutting
[review roles](../../.claude/agents/) remain separate. The local note
explains the module to everyone who works on it.

## 4. Machine-actionable

[Review context](../../desloppify/src/review/intent.md) and the CI check
use the same notes for different purposes.

- A rule requesting `module_intent` reads the nearest note up to and
  including the crate root. [Lookup](../../desloppify/src/review/module.rs)
  numbers its lines for the reviewer. [Crate-wide groups](../../desloppify/src/review/plan.rs)
  currently omit that context. The [module contract](../../desloppify/rules/mod-rs-is-a-contract.json)
  and [allocator ownership](../../desloppify/rules/registers-come-from-the-allocator.json)
  rules show which questions use it.
- Run `bash scripts/check-intent.sh` at the repository root. This [CI entry](../../scripts/check-intent.sh)
  runs [isolated regression cases](../../scripts/test_check_intent.py) and
  [the checker](../../scripts/check_intent.py). It uses Git and Python 3.11+
  with the standard library. Git supplies tracked files and untracked,
  non-ignored files so a new module is visible before staging.
- The checker enforces the template, map membership and backlinks, plus
  each `mod.rs` link and the nearest required parent link. It checks
  inline local Markdown destinations from both map pages and every
  required note relative to the containing file. Use ordinary Markdown
  headings for fragments and `#L12` or `#L12-L16` for source lines.
  A line reference must lie within the file. External URLs are left alone.
- In backticks a bare filename may name a file elsewhere in the tree.
  Paths with directories resolve from the note or repository root.
  A historical mention may explain a removal. An actual local Markdown
  link always needs a destination.

A passing check establishes reachability. Review must verify that the
linked source still enforces the stated contract, the API names still
exist and each cited test exercises the claimed behavior.

## 5. What shrinks

[Workspace instructions](../../AGENTS.md) cover shared constraints and
point to the local notes. The [review skills](../../desloppify/src/skills/intent.md)
provide shorter architecture and style guidance to rules that request it.
Keep those summaries consistent with the [style guide](STYLE.md).
The [ontology](../../.claude/skills/ontology/SKILL.md) is shared by symlink.

## 6. Order

When moving or adding a module, update the contract, adjacent note,
parent and peer links, and map entry together. Trace one caller through
the change. If two paths implement the same decision, record the common
obligation, legitimate differences and a parity test in the
[path audit](../COMPILER_PATHS.md). Run the check before submitting.
