# desloppify/src/agent

**Is.** The [reviewer's](../../intent.md) adapter from a model question
to reply text and usage, with optional journal replay.

## Owns
- [Rig](rig.rs) translates a [provider and model level](../model/intent.md)
  into a request, selects reply limits and consults the [rate limiter](../rate_limit/intent.md)
  before every attempt. Retryable failures return to that loop. Permanent
  errors propagate. `classify` distinguishes throttling from other failures.
- [Claude Code](claude_code.rs) invokes the CLI in a scratch directory
  with tool access, settings sources and session persistence disabled.
  It sets effort by level and counts cache reads and writes in input usage.
  Both live implementations bound in-flight calls with a semaphore.
- [Dry run](dry_run.rs) fills an object from the first enum values,
  empty arrays or empty strings and estimates input usage locally.
- [Journal](journal.rs) loads answers at open. The key includes level,
  system text, user prompt and serialized schema. On a miss, append and
  flush an eligible reply with usage. Malformed journal lines emit a
  diagnostic with path and line before replay continues.

## Never
- No rule interpretation, confidence thresholds or finding parsing.
  [Review](../review/intent.md) validates the answer against its step.
  [System One](../decide/intent.md) has a separate closed-choice API.
- No retry for a provider error classified as permanent. Propagate
  failures to open, write or flush the journal.

## Contract
[Ask](mod.rs) accepts a borrowed `Question` asynchronously and returns
`Result<Answer>`. `Usage` accumulates calls, input and output. Constructors
`from_env`, `claude_code`, `dry_run` and `journaled` hide the backend.
The [CLI](../main.rs) wires those implementations into a session.

## Enforced by
[Agent tests](../../tests/agent.rs) cover 429 classification, retry headers,
outages, replay and torn lines. [Rule tests](../../tests/rule.rs) exercise
the dry backend through a real plan. [Transcript](../../tests/transcript.rs)
records prompts and schemas through a scripted `Ask`.

## Behind
December 2026. For a schema-bearing question the journal checks JSON
syntax only. A well-formed value with the wrong fields can be replayed.
New entries become replayable on reopening. The key omits provider and
model identity, so keep separate journals when comparing backends.

## Decided in
[Backends](../../README.md#backends) · [Review layout](../../README.md#layout) ·
[Module index](../../../docs/MODULES.md)
