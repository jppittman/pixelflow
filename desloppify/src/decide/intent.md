# desloppify/src/decide

**Is.** The first stage of a [review](../review/intent.md), asking
several closed-choice questions about the same piece of code at once.

## Owns
- A `Choice` has a unique name within its request, instructions and
  labels with meanings. `Decisions` maps answered names to a `Decided`
  label and confidence and carries [usage](../agent/intent.md).
  An absent name is an unanswered question.
- [Jev](jev.rs) owns its wire format, environment configuration, jobs
  semaphore and retry schedule. It retries HTTP 408, 429 and server
  errors up to twice, respecting numeric server waits when present.
- [Dry run](dry_run.rs) chooses the first available label at confidence
  one and estimates usage. [None](none.rs) returns an empty answer set
  with no calls. This deliberately sends every question on for review.

## Never
- No source path lookup, rule interpretation, confidence cutoff, model
  escalation or findings here. The [session](../review/run.rs) decides
  which answers settle rules and which need a model.
- Keep an unavailable service distinct from a decider with no answers.
  Return errors to the session so it can report the failure and route
  outstanding questions on.

## Contract
[Decide](mod.rs) accepts state and a slice of `Choice` concurrently.
`jev(JevConfig)`, `dry_run` and `none` each return an implementation
of that trait. `JevConfig::from_env` loads the service configuration
for the [review CLI](../main.rs).

## Enforced by
[Decider tests](../../tests/decide.rs) exercise request serialization,
retries and their limit, refused requests, malformed answers and both
local implementations. [Review tests](../../tests/review.rs) check the
threshold boundary, model escalation and reported System One failure.

## Behind
December 2026. Jev passes through label strings and confidence. A label
outside the rule's outcomes remains unsettled in the session. Unique
question names are a caller invariant. `JevConfig` derives `Debug` with
a credential field, so do not log the entire config.

## Decided in
[Review stages](../../README.md#how-a-review-runs) ·
[Crate boundary](../../intent.md) · [Module index](../../../docs/MODULES.md)
