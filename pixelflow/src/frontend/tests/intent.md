# pixelflow/src/frontend/tests

**Is.** The [front end's](../intent.md) unit-test suite that exercises stages from their callers' side of the module boundary.

[Module map](../../../../docs/MODULES.md) · [Test modules](mod.rs) · [Integration test helpers](../../../../pixelflow-compiler/tests/common/program.rs)

## Owns
- [Vocabulary cases](ast.rs) check the [AST](../ast/intent.md) rules for grouped names and lexical shadowing.
  [Grammar cases](parser.rs) feed tokens to the [parser](../parser/intent.md) and inspect accepted trees and errors.
- [Type cases](sema.rs) require successful parsing before testing an [analysis](../sema/intent.md) refusal.
  [Walk cases](lower.rs) lower checked entries through [Expansion](../lower/intent.md), including
  helpers nested inside a fold and restoration of coordinates after `with`.
- [Whole-front-end cases](front_end.rs) feed the [macro pipeline](../../lib.rs) an optimizer and observe
  the [generated tokens](../emit/intent.md) and which roots were offered.

## Never
- Tests live beside the production stages as their sibling. They cannot reach a child's `pub(super)` details.
  A test of a later stage must establish that each prerequisite stage accepted its input.
- Do not use machine code, rendered output or a private optimizer decision to diagnose a grammar failure.

## Contract
- [The crate root](../../lib.rs) includes this module under `cfg(test)`. It exports no application API.
  A test constructs source tokens, enters at the relevant contract and checks a result or diagnostic.
- Record demand and reachable derivatives affect the opportunity to optimize. The test optimizer records
  those opportunities independently of the search algorithm's choice of an equivalent term.

## Enforced by
- The [module layout](mod.rs) supplies visibility checks. [Expansion tests](front_end.rs) cover deferred
  record optimization, reachable derivatives, count guards and ambiguous selector diagnostics.
  [Entry calls](../../../../pixelflow-compiler/tests/entry_calls.rs) separately compile generated items as a client would.

## Behind
- A token comparison cannot prove the generated Rust type-checks or evaluates correctly.
  [Rust value comparisons](../../../../pixelflow-compiler/tests/rustc_is_the_oracle.rs) and [builder parity](../../../../pixelflow-compiler/tests/the_library_is_the_builders.rs)
  cover those concerns in integration binaries.

## Decided in
[Front-end test boundaries](../../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Observable contracts](../../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md)
