# core-term/src/ansi

**Is.** The incremental recognizer that turns one [PTY stream](../io/event_monitor_actor/intent.md)
into ordered printable runs and terminal commands.

## Owns
- [Lexer](lexer.rs) decodes bytes and controls. [Parser](parser.rs)
  recognizes ESC, CSI, OSC, DCS, PM and APC. Pending escape and string
  state survives calls. Each call finalizes pending UTF-8, emitting a
  replacement character for an unfinished code point.
- Malformed CSI can emit `AnsiCommand::Error` and enter `CsiIgnore` to
  keep the remaining parameters out of printable text. Limit parameters
  to 16, intermediates to 2 and string payloads to 1024 bytes.
- [Batch](batch.rs) stores one UTF-8 buffer and nondecreasing command
  offsets at character boundaries. Consecutive commands can share an
  offset. `drain_into` delivers only nonempty runs, empties the batch
  and leaves its allocations available.
- Printable ASCII bypasses token processing only when the lexer is idle
  and the parser is in its ground state.

## Never
- Keep screen, cursor, character set, mode, title and clipboard effects
  in the [emulator](../term/emulator/intent.md) and [app](../../intent.md).
  String commands carry payloads for interpretation downstream.
- No clock, PTY reads, actor sends or command per printable character.
  Callers consume batches through the sink, without lexer states or tokens.

## Contract
[Module API](mod.rs) exposes `AnsiProcessor::new` and
`AnsiParser::process_bytes(&mut self, &[u8]) -> AnsiBatch`. Reuse the
processor for one stream. Use `is_empty` or drain through `AnsiSink::text`
and `command`. [Commands](commands.rs) defines `AnsiCommand`, `C0Control`,
`CsiCommand`, `EscCommand`, attributes and SGR constants.

## Enforced by
- Private batch storage and restricted writers protect ordering.
  [Parser tests](tests.rs) cover split escapes, malformed CSI recovery
  and fragmented UTF-8. [Pairwise SGR cases](pict_sgr_tests.rs) check
  combinations of attributes.
- [Public parser cases](../../tests/ansi_parser_message_tests.rs) and
  [run equivalence](../../tests/print_text_equivalence.rs) check what the
  consumer observes.

## Behind
December 2026. The module comment promises partial UTF-8 buffering between
chunks. `lexer.finalize` and the fragmented-input test pin the opposite
behavior. A PTY read can split a character. Overlong strings warn but
their delivered payload does not identify truncation.

## Decided in
[Behavioral contracts](../../../desloppify/skills/behavioral-contracts/SKILL.md) ·
[As-if tests](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Module index](../../../docs/MODULES.md)
