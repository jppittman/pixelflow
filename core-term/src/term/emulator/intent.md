# core-term/src/term/emulator

**Is.** The implementation of the [terminal state machine](../intent.md)
that interprets inputs, returns actions and reports changed rows.

## Owns
- [TerminalEmulator](mod.rs) holds the screen, cursor, layout, modes,
  character sets, focus, viewport and marks from the preceding snapshot.
  PTY commands and printable runs both return the viewport to live output.
- [ANSI dispatch](ansi_handler.rs) coordinates [cursor](cursor_handler.rs),
  [mode](mode_handler.rs), [screen](screen_ops.rs) and [OSC](osc_handler.rs)
  operations. [Printing](char_processor.rs) accounts for width, overwrite,
  pending wrap and scroll when consuming a run.
- [Input handling](input_handler.rs) turns user and control events into
  state changes and optional [effects](../action.rs). [Key translation](key_translator.rs)
  and [mouse encoding](mouse.rs) use the current modes.
- `get_render_snapshot` compares scrollback generation and clamped offset
  to detect a different view. It combines that change with screen damage
  and marks both old and new cursor rows on a move or restyle. Returned
  [lines](../snapshot.rs) retain their cells after screen dirt clears.

## Never
- No tokenizing the [byte stream](../../ansi/intent.md), writing the PTY,
  sending a message, sampling a font or painting pixels. The [app](../../terminal_app.rs)
  owns effect delivery and reads damage from the delivered snapshot.
- No snapshot or damage consumption under synchronized output (DEC 2026).
  Hide the cursor in scrollback. Preserve the effect of printing characters
  one by one, including a deferred wrap at the final column.

## Contract
[Parent exports](../mod.rs) expose `TerminalEmulator::new`,
`interpret_input`, `print_text`, `get_render_snapshot`, cell lookup,
viewport scrolling and reset, selection operations, mouse reporting
queries and encoding. `Screen` and `DecPrivateModes` stay within `term`.

## Enforced by
- [Behavioral tests](../tests.rs) check a clean idle viewport, growth
  under a fixed offset, return to the live screen and cursor-only damage.
- [Text equivalence](../../../tests/print_text_equivalence.rs) probes the next
  print after a run, including wrapping, wide characters and character
  sets. [Grid fixture](../../../tests/support/intent.md) isolates cell state.

## Behind
December 2026. Snapshot construction in [the entry file](mod.rs)
combines [screen damage](../screen.rs) with view and cursor marks.
Scrollback mutations must maintain a generation manually. CSI 3J in
[screen operations](screen_ops.rs) increments it outside the screen type.
Changes here need both idle and changed-view tests.

## Decided in
[Application boundary](../../../intent.md) ·
[Returned-effects rule](../../../../desloppify/rules/effects-are-returned.json) ·
[As-if tests](../../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Module index](../../../../docs/MODULES.md)
