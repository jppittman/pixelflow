# core-term/src/term

**Is.** The [terminal's](../../intent.md) state and input vocabulary,
returning requested effects and a snapshot of the visible grid.

## Owns
- [Screen](screen.rs) owns primary and alternate grids, scrollback,
  selection and dirty rows. [Cursor](cursor.rs), [modes](modes.rs) and
  [character sets](charset.rs) determine how the [emulator](emulator/intent.md)
  applies the next input.
- [Actions](action.rs) describes user and control inputs, clipboard and
  PTY replies, title, bell, redraw and other effects. [Layout](layout.rs)
  defines cell geometry and zoom. [Width](unicode.rs) uses the system's
  character width function. [Base64](base64.rs) supports OSC 52.
- [Snapshot](snapshot.rs) carries shared row data, per-row damage,
  dimensions, cursor, selection and cell metrics. Existing snapshots keep
  their cells as the running terminal changes through copy-on-write.

## Never
- No PTY reads, clipboard writes, title changes, actor sends or frame
  rendering. Return effects to [TerminalApp](../terminal_app.rs).
- Consume [parsed commands and runs](../ansi/intent.md). Keep byte
  recognition upstream and pixel packing downstream. Display input
  types are vocabulary, without a dependency on a display driver.

## Contract
[Module API](mod.rs) pairs `TerminalInterface::interpret_input` with
`get_render_snapshot`. `EmulatorInput` selects `Ansi`, `User` or
`Control`, returning at most one `EmulatorAction`. `TerminalEmulator`
also accepts printable runs through `print_text`. A snapshot request
returns `None` while synchronized output is active. A delivered snapshot
advances the damage state. Selection, cursor, layout and mouse types
are re-exported for callers.

## Enforced by
- [State tests](tests.rs) cover viewport and selection, scrollback,
  clearing and cursor damage. [Core cases](core_tests.rs) and [grid
  integration](../../tests/ansi_to_grid_integration.rs) exercise input.
- [Run equivalence](../../tests/print_text_equivalence.rs) checks batching.
  [Returned-effects rule](../../../desloppify/rules/effects-are-returned.json)
  describes the application boundary.

## Behind
December 2026. `TerminalInterface` forwards to inherent methods.
The app uses the concrete emulator for printing, selection and mouse
operations outside that trait. The width helper initializes process-wide
locale through `setlocale`, so character width has a host dependency.

## Decided in
[Behavioral contracts](../../../desloppify/skills/behavioral-contracts/SKILL.md) ·
[As-if tests](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Module index](../../../docs/MODULES.md)
