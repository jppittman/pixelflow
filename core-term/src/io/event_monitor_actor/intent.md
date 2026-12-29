# core-term/src/io/event_monitor_actor

**Is.** The three-actor bridge between the [PTY](../intent.md) and the
[application](../../../intent.md), with bounded reader buffers and a
control path for resize.

## Owns
- [Construction](mod.rs) breaks the cycle between an app needing its
  writer and a troupe needing its app sinks. `new` creates channels and
  wakers. Obtain `writer_handle` before `spawn` consumes the builder.
  Management `Bind` supplies the resources before the troupe runs.
- [Reader](reader.rs) owns a read clone and eight 4096-byte buffers.
  Running out stops reads, propagating pressure to the child. EOF is
  reported through a separate app sink.
- [Parser](parser.rs) runs one [ANSI processor](../../ansi/intent.md),
  recycles each buffer on Data, then forwards nonempty batches. Reader
  exit and parsed output have separate producers.
- [Writer](writer.rs) owns the primary PTY, queues writes in order and
  resumes partial writes from a byte cursor. Control `Resize` can arrive
  before Bind. Keep the latest such size and apply it before flushing.
  A hangup (`EIO`) drops what is queued. Any other write or resize failure
  is a handler error, and so is a parsed batch the app does not take.
- Dropping `PtyTroupeHandle` requests shutdown of writer, reader and
  parser, wakes blocked polls and joins the troupe thread.

## Never
- No grid interpretation or rendering. Move bytes on Data. Keep priority
  lanes for resource delivery and control.
- Poll only in `handle_os` with [FdWaker](../waker.rs) armed. Leave
  backpressure, wake coalescing and priority to the [scheduler](../../../../actor-scheduler/intent.md).
  Reader and writer have separate poll wakers.

## Contract
[Topology and public handles](mod.rs) expose `PtyTroupe`,
`PtyTroupeHandle` and `PtyWriterHandle`. `spawn` takes parser and reader
[`PtySender`](../traits.rs) sinks in that order. The [troupe macro](../../../../actor-scheduler-macros/intent.md)
generates directories and exposed handles. The reader drives the troupe's
main actor on a dedicated thread.

## Enforced by
[In-module integration tests](mod.rs) run child output and exit,
round-trip data, pre-bind resize and writes, and blocked-reader shutdown.
[Actor probes](../../../tests/actor_roundtrip_tests.rs) assert resize
priority and multi-producer delivery.

## Behind
December 2026. Shutdown is immediate and can leave writes undelivered.
The reader still treats any read error as child exit, and warns instead of
failing when the parser or the app's exit sink is gone. `ParserControl::Reset`
has a handler but the current troupe has no restart protocol.

## Decided in
[PTY lifecycle design](../../../../docs/archive/designs/pty-actor-troupe.md) ·
[Module index](../../../../docs/MODULES.md)
