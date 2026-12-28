# pixelflow-frontend/src/parser

**Is.** The stage that maps kernel syntax into the [front end's](../../intent.md) vocabulary while preserving source spans.

[Module map](../../../docs/MODULES.md) · [Grammar and stage boundary](mod.rs)
· [AST](../ast/intent.md) · [Analysis](../sema/intent.md)

## Owns
- [Item parsing](items.rs) accepts a closure or declarations of number types, enums, records, constants and functions.
  [Coordinate syntax](with.rs) rewrites `with` into an internal sentinel before `syn` parses the block.
  Conversion restores a `WithExpr` with a coordinate pair or record expression.
- [Expression conversion](expr.rs) handles each nesting level. It resolves methods with arity,
  projections by name and operators into their AST variants.
- [Fold grammar](fold.rs) recognizes sum, product, minimum, maximum, any and all over a range.
  [Block conversion](block.rs) handles plain and tuple `let`, a result expression and literal spelling.

## Never
- No lookup of a value's binding, evaluation of a constant, checking of branch types or traversal of calls.
  Those decisions need [semantic analysis](../sema/intent.md).
- Unsupported syntax such as indexing or iteration over a collection gets a diagnostic at the construct.
  No arbitrary Rust expression passes through for evaluation by a later stage.

## Contract
- `parse` is the stage entry point. It returns `syn::Result<KernelDef>`.
  The [grammar](mod.rs) lists syntax errors separately from forms that require type information.
- `Nesting` follows the current conversion path by value. A sibling resumes its parent's depth.
  `MAX_NESTING` limits expression chains to 1,024 terms and the error points to the offending chain.

## Enforced by
- [Parser contract tests](../tests/parser.rs) cover accepted trees, refused syntax and the nesting boundary.
  [Item blocks](../../../pixelflow-compiler/tests/items_block.rs), [lexical coordinates](../../../pixelflow-compiler/tests/with_is_lexical_scope.rs)
  and [fold comparisons](../../../pixelflow-compiler/tests/fold_is_kernel_over.rs) exercise the grammar through the public macros.

## Behind
- The conversion depth check runs after `syn` has parsed nested delimiters.
  The [limit discussion](mod.rs) records that deeply nested groups can exhaust the parser stack earlier.

## Decided in
[Stage ownership and refusals](../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Surface grammar](../../../docs/language/2026-09-25-the-language-is-kernel.md)
· [Rectangular folds](../../../docs/language/2026-10-25-kernel-staging-and-rectangular-folds.md)
