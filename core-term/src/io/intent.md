# core-term/src/io

**Is.** The [terminal application's](../../intent.md) operating-system
boundary for starting a shell, moving bytes, resizing the PTY and
interrupting blocked descriptor polls.

## Owns
- [NixPty](pty.rs) wraps a nonblocking master in `Arc<OwnedFd>`.
  The original retains the child pid, signals `SIGWINCH` on resize and
  checks for a live child to hang up on drop. Read clones share the
  descriptor without taking over child management.
- [HeldChild](held_child.rs) prepares the session, slave, arguments,
  environment and signal dispositions for `posix_spawnp`. It consumes
  the parent's slave descriptor and closes it before releasing the pid.
  [macOS](spawn_macos.rs) holds the child until then to protect unread
  output. On [Linux](spawn_linux.rs) the child can already be running.
- [Platform selection](mod.rs) exposes `EventMonitor`, `Event` and
  `EventFlags` over [epoll](epoll.rs) or [kqueue](kqueue.rs).
  [FdWaker](waker.rs) bridges the [scheduler](../../../actor-scheduler/intent.md)
  to those polls with a self-pipe and ordered pending and polling flags.

## Never
- Keep platform spawn flags and poll syscalls inside the selected files.
  No `fork`, `forkpty` or arbitrary child-side setup after a fork.
  Serialize PTY creation. The macOS `openpty` call requires it.
- No blocking poll unless `arm` succeeds. A pending wake makes it fail,
  so return `Busy`. On return from a poll, `disarm` drains the pipe and
  the scheduler must get another chance to process messages.
- [Syntax](../ansi/intent.md) and [terminal state](../term/intent.md)
  stay outside the descriptor and process code.

## Contract
Use `NixPty::spawn_with_config` with `PtyConfig` and `PtyChannel` for
size and pid operations. [Traits](traits.rs) defines `EventSource` and
`PtySender`. The [PTY troupe](event_monitor_actor/intent.md) carries
`Resize`, byte buffers, parsed batches and child-exit notification.

## Enforced by
- `HeldChild::release(self)` consumes the owner. Dropping an unreleased
  child attempts to kill and reap it. [PTY cases](pty_tests.rs) check
  controlling terminal, default SIGPIPE, working directory and failure
  paths. [Delayed release test](pty.rs) checks output survives.
- [Wake tests](waker.rs) exercise armed, disarmed and full-pipe cases.
  [Platform check](../../../scripts/check-cfg-encapsulation.sh) tracks
  exceptions in its [baseline](../../../scripts/cfg_encapsulation_baseline.txt).

## Behind
December 2026. The [entry point](../main.rs) serializes startup by
construction. `spawn_with_config` itself permits concurrent callers.
`FdWaker::drain` treats any read error as the end of pending bytes.

## Decided in
[PTY troupe design](../../../docs/archive/designs/pty-actor-troupe.md) ·
[Module index](../../../docs/MODULES.md)
