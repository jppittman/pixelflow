# actor-scheduler-web/src

**Is.** The Rust side of callback scheduling.

## Owns
WebWaker coalesces notifications. WebWorkers starts WASI threads.

## Never
Do not reenter dispatch from a wake.

## Contract
Clear the pending bit before the drain so concurrent sends can queue a later callback.

## Enforced by
The callback and shared probes in actor-scheduler-web/tests/run.mjs.

## Behind
Shared workers require a cross-origin isolated host.

## Decided in
[PixelFlow architecture](../../docs/MASTER_PLAN.md).
