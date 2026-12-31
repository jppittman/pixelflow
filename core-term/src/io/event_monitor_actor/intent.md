# core-term/src/io/event_monitor_actor

**Is.** The three actors between the [PTY](../intent.md) and the
[application](../../../intent.md), with a fixed pool of read buffers and a
control path for resize.

## Owns
- [Construction](mod.rs) breaks the cycle between an app that needs its
  writer and PTY actors that need the app. Obtain `writer_handle`, build the
  app, then `spawn`. What the app sends the writer before that waits in its lanes.
- [Reader](reader.rs) has a thread. It owns a read clone and eight 4096-byte
  buffers. Running out stops reads, propagating pressure to the child. EOF
  and a failed read are reported to the app as the child's exit.
- [Parser](parser.rs) is a mailbox on the shared run queue. Its state is one
  [ANSI processor](../../ansi/intent.md). It returns the drained buffer for
  the reader and a nonempty batch for the app.
- [Writer](writer.rs) has a thread. It owns the primary PTY, queues writes in
  order and resumes partial writes from a byte cursor.
- Dropping `PtyTroupeHandle` stops the writer and the reader, wakes blocked
  polls, joins both threads, then evicts the parser.

## Never
- No grid interpretation or rendering. Move bytes on Data. Keep priority
  lanes for control.
- Nothing in the parser waits. Only the reader and the writer block, and only
  in `handle_os` with [FdWaker](../waker.rs) armed. Leave backpressure, wake
  coalescing and priority to the [scheduler](../../../../actor-scheduler/intent.md).
- The app and the parser never leave before the reader. A parser that leaves
  the queue tells the reader. If the reader is still running, or finds the app
  gone, it panics, and the handle passes that on when it drops.

## Contract
[Public handles](mod.rs) are `PtyTroupe`, `PtyTroupeHandle` and
`PtyWriterHandle`. `spawn` takes the parser's and the reader's ways to the
app, in that order. Each is a `PortTarget` for an [`AppMessage`](../../messages.rs).

## Enforced by
[In-module integration tests](mod.rs) run child output and exit,
round-trip data, early resize and writes, blocked-reader shutdown, a crashed
app, and the parser leaving the queue.
[Actor probes](../../../tests/actor_roundtrip_tests.rs) assert resize
priority and multi-producer delivery. See the [lane rule](../../../../desloppify/rules/actor-lane-choice.json).

## Behind
December 2026. Shutdown is immediate and can leave writes undelivered.
A fatal write logs once, clears pending bytes and latches `broken`.
Later writes return success without informing the app. Writes the shell does
not read wait in memory without a bound.

## Decided in
[PTY lifecycle design](../../../../docs/archive/designs/pty-actor-troupe.md) ·
[Module index](../../../../docs/MODULES.md)
