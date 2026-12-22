# desloppify/src/language

**Is.** The [reviewer's](../../intent.md) private mapping between a source
language, its tree-sitter grammar and the syntactic units a rule can request.

## Owns
- [Language](mod.rs) recognizes the `rs` extension as Rust. The planner
  skips paths for which `Language::of` returns `None`.
- `query` selects whole function items, function signatures including
  bodyless declarations, or individual structs, enums, unions, traits
  and type aliases. A captured `@target` identifies the item. An optional
  `@cut` gives the start of a body to omit from a signature.
- `bodies` identifies function bodies for outlines. `is_test_module`
  inspects a Rust module's immediately preceding attributes to identify
  its test-only contents.

## Never
- No file reads, parsing loop, source numbering or prompt construction.
  [Snippets](../snippet/intent.md) apply the grammar to supplied text.
  [Planning](../review/plan.rs) chooses files and groups.
- No rule-specific paths, application identifiers or verdicts in a query.
  [Rules](../rule/intent.md) decide which unit to show. A match simply
  locates that unit.

## Contract
[mod.rs](mod.rs) is the implementation. `ALL` enumerates variants for
[query compilation](../rule/file.rs). `of`, `grammar`, `query`, `bodies`
and `is_test_module` are internal through [crate visibility](../lib.rs).
[Module lookup](../review/module.rs) uses the same language selection
when requesting a root outline.

## Enforced by
Exhaustive matches require grammar and query decisions for each variant.
Loading a rule compiles part queries and requires `@target`. [Shipped
rule tests](../../tests/shipped_rules.rs) inspect the actual unit text
for functions, signatures, types, outlines and test-module exclusion.

## Behind
December 2026. Test detection strips spaces and looks for the literal
`cfg(test)`. It does not evaluate combined predicates such as
`cfg(all(test, feature = "x"))`. A new language also needs a manual
entry in `ALL` for its queries to be compiled.

## Decided in
[Review stages](../../README.md#how-a-review-runs) ·
[Module layout](../../README.md#layout) ·
[Module index](../../../docs/MODULES.md)
