# pixelflow/src/frontend/ast

**Is.** The [front end's](../intent.md) shared vocabulary for declarations, expressions, identifiers and lexical bindings in a kernel block.

[Module map](../../../../docs/MODULES.md) · [Vocabulary and exports](mod.rs)
· [Parser](../parser/intent.md) · [Semantic analysis](../sema/intent.md)

## Owns
- [Definitions](def.rs) represent either a closure or a block of items in `KernelDef`.
  `Callable` gives both forms one view of parameters and body. Visibility distinguishes entry and helper.
  `RecordId`, `NumberId` and `EnumId` index declarations within the block.
- [Names](name.rs) compare identifiers after removing the raw prefix. `Method::resolve` uses name and arity.
  `Projection` identifies a value or derivative. [Type spellings](types.rs) recognize bare names and function types.
- [Expressions](expr.rs) preserve spans, operator identities, fold reductions, record fields, lexical `with`
  coordinates and literal information. [Scopes](scopes.rs) defines lookup for any type of binding.

## Never
- No parser recursion, call-graph traversal, arena construction or host token emission belongs here.
  The AST records a method once. Later consumers cannot reinterpret its spelling by target.
- A raw identifier cannot introduce a second spelling of the same binding.
  A local binding shadows only within the scope that introduced it.

## Contract
- `FnItem` identifies kernel parameters, word results, named library fields and eligibility for an `Args` record.
  [Lowering](../lower/intent.md) and [host emission](../emit/intent.md) use the same classification.
- A float literal is rounded once. An unsuffixed integer stays a `u128` until its use is known.
  `f32_value` requires exact significant bits and `usize_value` checks a count.
  `LiteralLift` records a word or named library-field interpretation chosen by analysis.
- `Scopes<V>` resolves the innermost binding first. `Name` also identifies the two coordinate names.
  `PLAN` gives diagnostics a shared reference to the language design.

## Enforced by
- [Vocabulary tests](../tests/ast.rs) check grouped type names and shadowing.
  [Parser tests](../tests/parser.rs) check expression forms and resolution.
- [Word entries](../../../../pixelflow-compiler/tests/word_entry.rs), [library fields](../../../../pixelflow-compiler/tests/library_field.rs) [enums](../../../../pixelflow-compiler/tests/enums.rs) and
  [number types](../../../../pixelflow-compiler/tests/number_types.rs) exercise literal and type distinctions through generated code.

## Behind
- `LiteralExpr` shares its lift via `Rc<OnceCell<_>>`. The lift is set during analysis and read in lowering.
  The rest of the expression's inferred type stays private to analysis.

## Decided in
[Front-end vocabulary](../../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Kernel language](../../../../docs/language/2026-09-25-the-language-is-kernel.md)
· [Product types](../../../../docs/language/2026-12-15-product-types.md)
