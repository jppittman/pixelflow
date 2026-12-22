# core-term/tests/support

**Is.** The integration fixture for observing [terminal state](../../src/term/intent.md)
after a sequence of text runs and already-parsed ANSI commands.

## Owns
- [MinimalTestHarness](minimal_test_harness.rs) constructs an independent
  `TerminalEmulator` for each case. `new` uses 80 columns and 24 rows.
  `with_dimensions(cols, rows)` passes the requested size to the emulator.
- `inject_ansi` wraps a command in `EmulatorInput::Ansi`. `print_text`
  uses the emulator's run path. `get_snapshot` returns the real optional
  snapshot, including synchronized-output suppression.
- `compute_grid_checksum` hashes each visible cell's `display_char()`
  in iteration order with `DefaultHasher`. Restrict comparisons to the
  same test run. Use snapshot assertions for coordinates and cursor state.

## Never
- Keep [byte parsing](../../src/ansi/intent.md), a shell, actors, font
  sampling and rendering out of this fixture. Exercise the real
  [application](../../intent.md) for delivery and effect assertions.
- A checksum does not establish equality of styles, cursor, damage or
  geometry. Reading a snapshot, including through the checksum helper,
  advances the emulator's damage bookkeeping.

## Contract
[mod.rs](mod.rs) exposes `support::minimal_test_harness::MinimalTestHarness`
to integration targets declaring `mod support`. Its emulator is available
for direct inspection. The stored default `Config` is separate from the
emulator and changing it does not reconfigure the grid.

## Enforced by
[ANSI-to-grid cases](../ansi_to_grid_integration.rs) check cursor advance,
line feeds, cursor addressing, successive characters and checksum stability.
[Text equivalence](../print_text_equivalence.rs) separately compares
batched printing with individual characters.

## Behind
December 2026. `inject_ansi` ignores returned actions. No assertion here can
detect an unexpected PTY reply. `compute_grid_checksum` maps a suppressed
snapshot to zero. Assert `get_snapshot` directly when testing absence.

## Decided in
[Behavioral tests](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Emulator contract](../../src/term/emulator/intent.md) ·
[Module index](../../../docs/MODULES.md)
