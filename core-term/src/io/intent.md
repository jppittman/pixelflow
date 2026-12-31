# core-term/src/io

**Is.** The [terminal application's](../../intent.md) operating-system
boundary for starting a shell, moving bytes and resizing the PTY.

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
- [Reader](reader.rs) is a mailbox on the shared run queue. One turn reads and
  parses at most 4096 bytes. A full app stops it, which stops the child. EOF
  and a failed read are the child's exit, told once and after its output.
- [Writer](writer.rs) is a mailbox that owns the primary PTY. One turn writes at
  most 4096 bytes and keeps the rest in order. A hangup (`EIO`) drops them. Any
  other write or resize failure is a handler error.
- [Mailbox](mailbox.rs) is what the two share. `Again` says when a mailbox wants
  its next `Ready`: after everybody waiting now, or when the descriptor is
  ready. Dropping `Running` evicts a mailbox and waits until it has left.
- [Poller](poller.rs) is the one thread that waits on descriptors, over the
  [platform's](mod.rs)
  [epoll](epoll.rs) or [kqueue](kqueue.rs). Arming is one-shot and any thread
  may do it. A dropped registration is never answered.

## Never
- Keep platform spawn flags and poll syscalls inside the selected files.
  No `fork`, `forkpty` or arbitrary child-side setup after a fork.
  No `openpty` or `ttyname`: both fail while another PTY on the machine
  opens or closes. Open through the master and ask the kernel its name.
- Nothing in a mailbox waits. A descriptor that would block is armed.
- One `Ready` at a time is on its way to a mailbox.
- [Syntax](../ansi/intent.md) and [terminal state](../term/intent.md)
  stay outside the descriptor and process code.

## Contract
Use `NixPty::spawn_with_config` with `PtyConfig`, then `writer::start` and
`reader::start`. The reader's app is a `PortTarget` for an
[`AppMessage`](../messages.rs) and must outlive it. The writer handle takes
bytes on Data and `Resize` on Control, which goes first.

## Enforced by
- `HeldChild::release(self)` consumes the owner. Dropping an unreleased
  child attempts to kill and reap it. [PTY cases](pty_tests.rs) check
  controlling terminal, default SIGPIPE, working directory and failure
  paths. [Delayed release test](pty.rs) checks output survives.
- [Pipeline tests](reader.rs) run children that print, echo, exit and fall
  behind. [Writer tests](writer.rs) and [poller tests](poller.rs) cover what no
  live child can bring about.

## Behind
December 2026. On macOS an open of a PTY master can collide with another
PTY's open or close in any process. [The open](spawn_macos.rs) is made
again; nothing orders the other processes. Shutdown is immediate and can leave
writes undelivered. The reader treats any read error as the child's exit.
Writes the shell does not read wait in memory without a bound.

## Decided in
[One run queue](../../../docs/runtime/2026-12-24-one-run-queue.md) ·
[Module index](../../../docs/MODULES.md)
