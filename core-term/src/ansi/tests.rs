// src/ansi/tests.rs

//! Tests for the ANSI parser and lexer integration.

// Use the AnsiProcessor, which combines lexer and parser
// Corrected imports using commands submodule path
use super::{
    commands::{AnsiCommand, Attribute, C0Control, CsiCommand, EscCommand},
    AnsiParser, AnsiProcessor, AnsiSink,
};
use crate::color::{Color, NamedColor};
use test_log::test; // Ensure test_log is a dev-dependency for log capturing in tests

/// One element of what a batch delivers: a character of its text, or a
/// command. Text arrives in runs; recording it per character keeps the
/// expectations independent of where runs are split.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Parsed {
    Char(char),
    Command(AnsiCommand),
}

pub(super) use Parsed::{Char, Command};

/// Reads a batch the way the emulator does — through `AnsiSink`.
struct Record(Vec<Parsed>);

impl AnsiSink for Record {
    fn text(&mut self, run: &str) {
        self.0.extend(run.chars().map(Char));
    }

    fn command(&mut self, command: AnsiCommand) {
        self.0.push(Command(command));
    }
}

/// Feeds `bytes` to `processor` and returns what the emulator would receive.
pub(super) fn parse(processor: &mut AnsiProcessor, bytes: &[u8]) -> Vec<Parsed> {
    let mut sink = Record(Vec::new());
    processor.process_bytes(bytes).drain_into(&mut sink);
    sink.0
}

// Helper function to process bytes and get commands
fn process_bytes(bytes: &[u8]) -> Vec<Parsed> {
    parse(&mut AnsiProcessor::new(), bytes)
}

#[test]
fn it_should_process_a_simple_printable_string() {
    let bytes = b"Hello, world!";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Char('H'),
            Char('e'),
            Char('l'),
            Char('l'),
            Char('o'),
            Char(','),
            Char(' '),
            Char('w'),
            Char('o'),
            Char('r'),
            Char('l'),
            Char('d'),
            Char('!'),
        ]
    );
}

#[test]
fn it_should_process_c0_bel() {
    let bytes = b"\x07"; // BEL
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::C0Control(C0Control::BEL))]
    );
}

#[test]
fn it_should_accept_only_the_documented_control_range_as_a_c0_control() {
    // Valid C0 range (0x00..=0x1F) except ESC, which is handled separately,
    // plus DEL (0x7F). `from_byte` transmutes the byte into `C0Control`, so
    // any byte outside this exact set must return `None` rather than
    // reinterpreting an arbitrary byte as an enum discriminant.
    for byte in 0u8..=0xFF {
        let expected_valid = (byte <= 0x1F && byte != 0x1B) || byte == 0x7F;
        assert_eq!(
            C0Control::from_byte(byte).is_some(),
            expected_valid,
            "byte {:#04x} validity mismatch",
            byte
        );
    }

    assert_eq!(
        C0Control::from_byte(0x1B),
        None,
        "ESC is handled separately"
    );
    assert_eq!(C0Control::from_byte(0x7F), Some(C0Control::DEL));
    assert_eq!(
        C0Control::from_byte(b'A'),
        None,
        "printable ASCII is not a C0 control"
    );
}

#[test]
fn it_should_display_every_c0_control_as_its_mnemonic() {
    let expected: &[(C0Control, &str)] = &[
        (C0Control::NUL, "NUL"),
        (C0Control::SOH, "SOH"),
        (C0Control::STX, "STX"),
        (C0Control::ETX, "ETX"),
        (C0Control::EOT, "EOT"),
        (C0Control::ENQ, "ENQ"),
        (C0Control::ACK, "ACK"),
        (C0Control::BEL, "BEL"),
        (C0Control::BS, "BS"),
        (C0Control::HT, "HT"),
        (C0Control::LF, "LF"),
        (C0Control::VT, "VT"),
        (C0Control::FF, "FF"),
        (C0Control::CR, "CR"),
        (C0Control::SO, "SO"),
        (C0Control::SI, "SI"),
        (C0Control::DLE, "DLE"),
        (C0Control::DC1, "DC1"),
        (C0Control::DC2, "DC2"),
        (C0Control::DC3, "DC3"),
        (C0Control::DC4, "DC4"),
        (C0Control::NAK, "NAK"),
        (C0Control::SYN, "SYN"),
        (C0Control::ETB, "ETB"),
        (C0Control::CAN, "CAN"),
        (C0Control::EM, "EM"),
        (C0Control::SUB, "SUB"),
        (C0Control::ESC, "ESC"),
        (C0Control::FS, "FS"),
        (C0Control::GS, "GS"),
        (C0Control::RS, "RS"),
        (C0Control::US, "US"),
        (C0Control::DEL, "DEL"),
    ];
    for (control, mnemonic) in expected {
        assert_eq!(&control.to_string(), mnemonic);
    }
}

#[test]
fn it_should_process_csi_h_as_cup_1_1() {
    let bytes = b"\x1B[H"; // CSI H -> CUP (1, 1)
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(1, 1)))]
    );
}

#[test]
fn it_should_process_csi_sgr_reset() {
    let bytes = b"\x1B[0m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
            vec![Attribute::Reset]
        )))]
    );
}

#[test]
fn it_should_process_csi_sgr_set_foreground() {
    let bytes = b"\x1B[34m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
            vec![Attribute::Foreground(Color::Named(NamedColor::Blue))]
        )))]
    );
}

#[test]
fn it_should_process_dec_private_mode_reset_12_att610_cursor_blink() {
    let bytes = b"\x1b[?12l";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(12)))],
        "Expected ResetModePrivate(12) for CSI ?12l"
    );
}

#[test]
fn it_should_process_dec_private_mode_set_25_text_cursor_enable() {
    let bytes = b"\x1b[?25h";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetModePrivate(25)))],
        "Expected SetModePrivate(25) for CSI ?25h"
    );
}

#[test]
fn it_should_process_dec_private_mode_reset_25_text_cursor_enable() {
    let bytes = b"\x1b[?25l";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(25)))],
        "Expected ResetModePrivate(25) for CSI ?25l"
    );
}

#[test]
fn it_should_process_various_dec_private_mouse_modes() {
    let modes_to_test = vec![
        (1000, b"\x1b[?1000h", b"\x1b[?1000l", "XTERM_MOUSE_CLICK"),
        (
            1002,
            b"\x1b[?1002h",
            b"\x1b[?1002l",
            "XTERM_MOUSE_BTN_MOTION",
        ),
        (
            1003,
            b"\x1b[?1003h",
            b"\x1b[?1003l",
            "XTERM_MOUSE_ANY_MOTION",
        ),
        (1005, b"\x1b[?1005h", b"\x1b[?1005l", "XTERM_MOUSE_UTF8"),
        (1006, b"\x1b[?1006h", b"\x1b[?1006l", "XTERM_MOUSE_SGR"),
    ];
    for (mode_num, set_seq, reset_seq, _name) in modes_to_test {
        let set_commands = process_bytes(set_seq);
        assert_eq!(
            set_commands,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetModePrivate(
                mode_num
            )))],
            "Expected SetModePrivate({}) for {:?}",
            mode_num,
            String::from_utf8_lossy(set_seq)
        );
        let reset_commands = process_bytes(reset_seq);
        assert_eq!(
            reset_commands,
            vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(
                mode_num
            )))],
            "Expected ResetModePrivate({}) for {:?}",
            mode_num,
            String::from_utf8_lossy(reset_seq)
        );
    }
}

#[test]
fn it_should_process_dec_private_mode_bracketed_paste_2004() {
    let bytes_set = b"\x1b[?2004h";
    let commands_set = process_bytes(bytes_set);
    assert_eq!(
        commands_set,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetModePrivate(2004)))],
        "Expected SetModePrivate(2004) for CSI ?2004h"
    );

    let bytes_reset = b"\x1b[?2004l";
    let commands_reset = process_bytes(bytes_reset);
    assert_eq!(
        commands_reset,
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(
            2004
        )))],
        "Expected ResetModePrivate(2004) for CSI ?2004l"
    );
}

#[test]
fn it_should_process_dec_private_mode_focus_event_1004() {
    let bytes_set = b"\x1b[?1004h";
    let commands_set = process_bytes(bytes_set);
    assert_eq!(
        commands_set,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetModePrivate(1004)))],
        "Expected SetModePrivate(1004) for CSI ?1004h"
    );

    let bytes_reset = b"\x1b[?1004l";
    let commands_reset = process_bytes(bytes_reset);
    assert_eq!(
        commands_reset,
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(
            1004
        )))],
        "Expected ResetModePrivate(1004) for CSI ?1004l"
    );
}

#[test]
fn it_should_process_dec_private_mode_uncommon_7727() {
    let bytes = b"\x1b[?7727l";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetModePrivate(
            7727
        )))],
        "Expected ResetModePrivate(7727) for CSI ?7727l"
    );
}

#[test]
fn it_should_process_csi_set_cursor_style_decscusr() {
    let bytes_steady_block = b"\x1b[2 q";
    let commands_steady_block = process_bytes(bytes_steady_block);
    assert_eq!(
        commands_steady_block,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetCursorStyle {
            shape: 2
        }))],
        "Expected SetCursorStyle for CSI 2 SP q"
    );

    let bytes_default_cursor = b"\x1b[0 q";
    let commands_default_cursor = process_bytes(bytes_default_cursor);
    assert_eq!(
        commands_default_cursor,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetCursorStyle {
            shape: 0
        }))],
        "Expected SetCursorStyle for CSI 0 SP q"
    );

    let bytes_blink_underline = b"\x1b[3 q";
    let commands_blink_underline = process_bytes(bytes_blink_underline);
    assert_eq!(
        commands_blink_underline,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetCursorStyle {
            shape: 3
        }))],
        "Expected SetCursorStyle for CSI 3 SP q"
    );
}

#[test]
fn it_should_process_csi_window_manipulation_t() {
    let bytes_23_0_0_t = b"\x1b[23;0;0t";
    let commands_23_0_0_t = process_bytes(bytes_23_0_0_t);
    assert_eq!(
        commands_23_0_0_t,
        vec![Command(AnsiCommand::Csi(CsiCommand::WindowManipulation {
            ps1: 23,
            ps2: Some(0),
            ps3: Some(0)
        }))],
        "Expected WindowManipulation for CSI 23;0;0t"
    );

    let bytes_18_t = b"\x1b[18t";
    let commands_18_t = process_bytes(bytes_18_t);
    assert_eq!(
        commands_18_t,
        vec![Command(AnsiCommand::Csi(CsiCommand::WindowManipulation {
            ps1: 18,
            ps2: None,
            ps3: None
        }))],
        "Expected WindowManipulation for CSI 18t"
    );

    let bytes_14_t = b"\x1b[14t";
    let commands_14_t = process_bytes(bytes_14_t);
    assert_eq!(
        commands_14_t,
        vec![Command(AnsiCommand::Csi(CsiCommand::WindowManipulation {
            ps1: 14,
            ps2: None,
            ps3: None
        }))],
        "Expected WindowManipulation for CSI 14t"
    );
}

#[test]
fn it_should_not_treat_a_t_with_other_intermediates_as_window_manipulation() {
    // 't' is only WindowManipulation with no intermediate or a single space
    // intermediate; any other intermediate belongs to a different (currently
    // unsupported) sequence and must not be misparsed as WindowManipulation.
    // The parser remaps the resulting `CsiCommand::Unsupported` to `Error`.
    let commands = process_bytes(b"\x1b[1$t");
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Error(b't'))],
        "CSI 1 $ t should not be parsed as WindowManipulation"
    );
}

#[test]
fn it_should_process_csi_set_and_reset_mode() {
    // CSI 4 h -> SetMode(IRM), CSI 4 l -> ResetMode(IRM)
    assert_eq!(
        process_bytes(b"\x1b[4h"),
        vec![Command(AnsiCommand::Csi(CsiCommand::SetMode(4)))]
    );
    assert_eq!(
        process_bytes(b"\x1b[4l"),
        vec![Command(AnsiCommand::Csi(CsiCommand::ResetMode(4)))]
    );
}

#[test]
fn it_should_process_csi_clear_tab_stops_via_g() {
    // CSI 3 g -> ClearTabStops(3), distinct from the CSI...W (TBC) path
    let commands = process_bytes(b"\x1b[3g");
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::ClearTabStops(3)))]
    );
}

#[test]
fn it_should_process_csi_sequence_fragmented_across_param_bytes() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1B[1");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC [ 1)");
    let commands_frag2 = parse(&mut processor, b";2H");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(1, 2)))],
        "After fragment 2 (;2H)"
    );
}

#[test]
fn it_should_process_csi_sequence_fragmented_across_intermediate_bytes() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1B[?");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC [ ?)");
    let commands_frag2 = parse(&mut processor, b"25h");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetModePrivate(25)))],
        "After fragment 2 (25h)"
    );
}

#[test]
fn it_should_process_csi_sequence_fragmented_after_esc() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1B");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC)");
    let commands_frag2 = parse(&mut processor, b"[1A");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Csi(CsiCommand::CursorUp(1)))],
        "After fragment 2 ([1A)"
    );
}

#[test]
fn it_should_process_string_interspersed_with_fragmented_csi() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"Hello ");
    assert_eq!(
        commands_frag1,
        vec![
            Char('H'),
            Char('e'),
            Char('l'),
            Char('l'),
            Char('o'),
            Char(' '),
        ],
        "After fragment 1 (Hello )"
    );
    let commands_frag2 = parse(&mut processor, b"\x1B[31");
    assert_eq!(commands_frag2, vec![], "After fragment 2 (ESC [ 31)");
    let commands_frag3 = parse(&mut processor, b"m World");
    assert_eq!(
        commands_frag3,
        vec![
            Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(vec![
                Attribute::Foreground(Color::Named(NamedColor::Red))
            ]))),
            Char(' '),
            Char('W'),
            Char('o'),
            Char('r'),
            Char('l'),
            Char('d'),
        ],
        "After fragment 3 (m World)"
    );
}

#[test]
fn it_should_handle_fragmented_utf8_input_with_intermediate_finalization() {
    // This test demonstrates how AnsiProcessor (which calls lexer.finalize()
    // within its process_bytes) handles UTF-8 fragments delivered in separate calls.
    let mut processor_refined = AnsiProcessor::new();
    assert_eq!(
        parse(&mut processor_refined, b"A"),
        vec![Char('A')],
        "Refined Frag 0: Print 'A'"
    );
    // \xE4 is start of '你'. Since it's an incomplete sequence when process_bytes finishes, finalize() converts it.
    assert_eq!(
        parse(&mut processor_refined, b"\xE4"),
        vec![Char(char::REPLACEMENT_CHARACTER)],
        "Refined Frag 1: Incomplete UTF-8 (E4) yields replacement char"
    );
    // \xBD is now treated as a new byte. It's an invalid UTF-8 start. finalize() converts it.
    assert_eq!(
        parse(&mut processor_refined, b"\xBD"),
        vec![Char(char::REPLACEMENT_CHARACTER)],
        "Refined Frag 2: Invalid UTF-8 start (BD) yields replacement char"
    );
    // \xA0 is also an invalid UTF-8 start. finalize() converts it.
    assert_eq!(
        parse(&mut processor_refined, b"\xA0"),
        vec![Char(char::REPLACEMENT_CHARACTER)],
        "Refined Frag 3: Invalid UTF-8 start (A0) yields replacement char"
    );
    assert_eq!(
        parse(&mut processor_refined, b"B"),
        vec![Char('B')],
        "Refined Frag 4: Print 'B'"
    );

    // For contrast, show how a complete multi-byte char is processed in one call
    let mut processor_complete = AnsiProcessor::new();
    assert_eq!(
        parse(&mut processor_complete, b"\xE4\xBD\xA0"),
        vec![Char('你')],
        "Complete '你' in one call"
    );
}

#[test]
fn it_should_complete_csi_if_final_byte_arrives_after_params() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1B[31");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC [ 31)");
    let commands_frag2 = parse(&mut processor, b"A");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Csi(CsiCommand::CursorUp(31)))],
        "After fragment 2 (A)"
    );
    let commands_frag3 = parse(&mut processor, b"BC");
    assert_eq!(
        commands_frag3,
        vec![Char('B'), Char('C')],
        "After fragment 3 (BC)"
    );
}

#[test]
fn it_should_complete_osc_if_terminator_arrives_after_string_fragment() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1B]0;Ti");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC ] 0 ; Ti)");
    let commands_frag2 = parse(&mut processor, b"tle\x07");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Osc(b"0;Title".to_vec()))],
        "After fragment 2 (tle BEL)"
    );
}

#[test]
fn it_should_complete_dcs_if_terminator_arrives_after_string_fragment() {
    let mut processor = AnsiProcessor::new();
    let commands_frag1 = parse(&mut processor, b"\x1BPSt");
    assert_eq!(commands_frag1, vec![], "After fragment 1 (ESC P St)");
    let commands_frag2 = parse(&mut processor, b"uff\x1B\\");
    assert_eq!(
        commands_frag2,
        vec![Command(AnsiCommand::Dcs(b"Stuff".to_vec()))],
        "After fragment 2 (uff ESC \\)"
    );
}

// --- String Sequence Tests ---

#[test]
fn it_should_process_osc_string_terminated_by_bel() {
    let bytes = b"\x1B]0;Set Title\x07";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Osc(b"0;Set Title".to_vec()))]
    );
}

#[test]
fn it_should_process_osc_string_terminated_by_st() {
    let bytes = b"\x1B]2;Another Title\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Osc(b"2;Another Title".to_vec()))]
    );
}

#[test]
fn it_should_process_dcs_string_terminated_by_st() {
    let bytes = b"\x1BP1;1$rText\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Dcs(b"1;1$rText".to_vec()))]
    );
}

#[test]
fn it_should_process_pm_string_terminated_by_st() {
    let bytes = b"\x1B^Privacy Message\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Pm(b"Privacy Message".to_vec()))]
    );
}

#[test]
fn it_should_process_apc_string_terminated_by_st() {
    let bytes = b"\x1B_Application Command\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Apc(b"Application Command".to_vec()))]
    );
}

// --- Edge Case / Error Tests ---

#[test]
fn it_should_process_empty_input_as_no_commands() {
    let bytes = b"";
    let commands = process_bytes(bytes);
    assert!(commands.is_empty());
}

#[test]
fn it_should_buffer_incomplete_csi_sequence() {
    let bytes = b"\x1B[1;2"; // Incomplete CSI
    let commands = process_bytes(bytes);
    // AnsiProcessor calls finalize, which might clear incomplete CSI state
    // or the parser might hold it. If it holds, empty is correct.
    // If finalize clears it without error, empty is also correct.
    assert!(
        commands.is_empty(),
        "Incomplete CSI should not produce commands yet, or should be cleared by finalize if unrecoverable by next process_bytes call"
    );
}

#[test]
fn it_should_process_csi_with_invalid_final_byte_as_error() {
    let bytes = b"\x1B[31a"; // 'a' is not a valid CSI final byte
    let commands = process_bytes(bytes);
    assert_eq!(commands, vec![Command(AnsiCommand::Error(b'a'))]);
}

#[test]
fn it_should_buffer_incomplete_osc_sequence() {
    let bytes = b"\x1B]0;Title"; // Incomplete OSC
    let commands = process_bytes(bytes);
    assert!(
        commands.is_empty(),
        "Incomplete OSC should not produce commands yet"
    );
}

#[test]
fn it_should_buffer_incomplete_dcs_sequence() {
    let bytes = b"\x1BPStuff"; // Incomplete DCS
    let commands = process_bytes(bytes);
    assert!(
        commands.is_empty(),
        "Incomplete DCS should not produce commands yet"
    );
}

#[test]
fn it_should_terminate_osc_on_bel_and_process_subsequent_chars() {
    let bytes = b"\x1B]0;String\x08with\x07BEL"; // BEL (0x07) terminates OSC
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::Osc(b"0;String\x08with".to_vec())),
            Char('B'),
            Char('E'),
            Char('L'),
        ]
    );
}

#[test]
fn it_should_abort_osc_on_esc_and_process_subsequent_commands() {
    let bytes = b"\x1B]0;String\x1B\x07BEL"; // ESC (0x1B) aborts OSC
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::C0Control(C0Control::ESC)),
            Command(AnsiCommand::C0Control(C0Control::BEL)),
            Char('B'),
            Char('E'),
            Char('L'),
        ]
    );
}

#[test]
fn it_should_include_c0_controls_within_dcs_data() {
    let bytes = b"\x1BPString\x08with\x0BC0\x1B\\"; // C0 controls are part of DCS data
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Dcs(b"String\x08with\x0BC0".to_vec()))]
    );
}

#[test]
fn it_should_abort_dcs_on_esc_and_process_subsequent_st() {
    let bytes = b"\x1BPString\x1B\x1B\\"; // First ESC aborts DCS, second ESC + \ is ST
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::C0Control(C0Control::ESC)),
            Command(AnsiCommand::StringTerminator),
        ]
    );
}

#[test]
fn it_should_not_process_st_in_ground_state() {
    let bytes_esc_st = b"\x1B\\"; // ST (ESC \)
    let commands_esc_st = process_bytes(bytes_esc_st);
    assert_eq!(
        commands_esc_st,
        vec![Command(AnsiCommand::StringTerminator)]
    );

    let bytes_c1_st = b"\x9C"; // ST (C1 version)
    let commands_c1_st = process_bytes(bytes_c1_st);
    assert_eq!(
        commands_c1_st,
        vec![Char(std::char::REPLACEMENT_CHARACTER)],
        "standalone C1 ST (0x9C) should print replacment"
    );
}

#[test]
fn it_should_abort_csi_on_esc_and_process_subsequent_csi() {
    let bytes = b"\x1B[1;2\x1B[3m"; // ESC aborts first CSI, second CSI is processed
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
            vec![Attribute::Italic]
        )))]
    );
}

#[test]
fn it_should_abort_csi_entry_on_esc_and_process_subsequent_csi() {
    // ESC aborts the CSI before any params/intermediates are collected.
    let bytes = b"\x1B[\x1B[3m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
            vec![Attribute::Italic]
        )))]
    );
}

#[test]
fn it_should_abort_csi_intermediate_on_esc_and_process_subsequent_csi() {
    // ' ' pushes into CsiIntermediate state (DECSCUSR-style), then ESC aborts.
    let bytes = b"\x1B[ \x1B[3m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
            vec![Attribute::Italic]
        )))]
    );
}

#[test]
fn it_should_dispatch_non_esc_c0_control_received_in_csi_entry() {
    // A C0 control other than ESC, received before any CSI params, is
    // dispatched as its own command (and the CSI is dropped) rather than
    // being treated as an ESC-abort into the Escape state.
    let bytes = b"\x1B[\x07A"; // ESC [ BEL A
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::C0Control(C0Control::BEL)), Char('A')]
    );
}

#[test]
fn it_should_dispatch_non_esc_c0_control_received_in_csi_param() {
    let bytes = b"\x1B[1\x07A"; // ESC [ 1 BEL A
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::C0Control(C0Control::BEL)), Char('A')]
    );
}

#[test]
fn it_should_dispatch_non_esc_c0_control_received_in_csi_intermediate() {
    let bytes = b"\x1B[ \x07A"; // ESC [ ' ' BEL A
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::C0Control(C0Control::BEL)), Char('A')]
    );
}

#[test]
fn it_should_report_error_for_unexpected_char_in_csi_entry() {
    // ':' is not a digit, ';', private marker, intermediate, or final byte,
    // so it hits the CsiEntry fallback and is reported as an Error.
    let bytes = b"\x1B[:";
    let commands = process_bytes(bytes);
    assert_eq!(commands, vec![Command(AnsiCommand::Error(b':'))]);
}

#[test]
fn it_should_discard_rest_of_malformed_csi_instead_of_printing_it() {
    // A colon sub-parameter (as used by the ITU T.416 SGR truecolor form,
    // e.g. `CSI 38:2:255:0:0 m`) is not modeled by this parser and is
    // reported as an Error at the point it's found. Regression test for a
    // bug where the parser then fell back to `Ground`, so the rest of the
    // malformed sequence ("2:255:0:0m") was read as literal printable text
    // and would have shown up on screen as garbage.
    let bytes = b"\x1B[38:2:255:0:0mXY";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Error(b':')), Char('X'), Char('Y')],
        "the malformed sequence's tail must be discarded, not printed"
    );
}

#[test]
fn it_should_recover_to_ground_and_parse_the_next_csi_after_a_malformed_one() {
    // A malformed CSI sequence must not corrupt parsing of whatever comes
    // next: a fully valid CSI sequence right after it should parse normally.
    let bytes = b"\x1B[38:2:1:2:3m\x1B[31m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::Error(b':')),
            Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(vec![
                Attribute::Foreground(Color::Named(NamedColor::Red))
            ]))),
        ]
    );
}

#[test]
fn it_should_abort_csi_ignore_on_esc_and_process_subsequent_csi() {
    // ESC while discarding a malformed CSI's tail aborts it (like the other
    // CSI sub-states) rather than absorbing the ESC as more garbage.
    let bytes = b"\x1B[38:2\x1B[3m";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::Error(b':')),
            Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(vec![
                Attribute::Italic
            ]))),
        ]
    );
}

#[test]
fn it_should_dispatch_non_esc_c0_control_received_while_discarding_a_malformed_csi() {
    // A C0 control other than ESC, received while discarding a malformed
    // CSI's tail, is dispatched as its own command (like the other CSI
    // sub-states) rather than being swallowed as more garbage.
    let bytes = b"\x1B[38:2\x07A";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::Error(b':')),
            Command(AnsiCommand::C0Control(C0Control::BEL)),
            Char('A'),
        ]
    );
}

#[test]
fn it_should_stay_in_escape_state_on_repeated_esc() {
    // A second ESC while already in the Escape state re-arms rather than
    // being dispatched as an (invalid) C0 control.
    let bytes = b"\x1B\x1Bc"; // ESC ESC c -> RIS, no stray C0Control(ESC) command
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::ResetToInitialState))]
    );
}

#[test]
fn it_should_ignore_invalid_esc_intermediate_charset_designator() {
    // ' ' (0x20) is below the valid charset-designator range ('0'..='~'),
    // so both the intermediate and the final byte are reported as Ignored
    // rather than forming a SelectCharacterSet command.
    let bytes = b"\x1B( ";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Command(AnsiCommand::Ignore(b'(')),
            Command(AnsiCommand::Ignore(b' '))
        ]
    );
}

#[test]
fn it_should_dispatch_non_esc_c0_control_received_in_escape_state() {
    // A C0 control other than ESC, received right after a bare ESC, aborts
    // the pending escape sequence and is dispatched as its own command.
    let bytes = b"\x1B\x07"; // ESC BEL
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::C0Control(C0Control::BEL))]
    );
}

#[cfg(test)]
mod unicode_wide_tests {
    use super::{parse, Char, Command, Parsed};
    use crate::ansi::{AnsiCommand, AnsiProcessor};
    use std::char; // For char::REPLACEMENT_CHARACTER

    // Import C0Control and EscCommand if they are used in expected AnsiCommand variants
    use crate::ansi::commands::{C0Control, EscCommand};
    use test_log::test;

    // Define byte constants for clarity in tests
    const NUL: u8 = 0x00;
    const ETX: u8 = 0x03;
    const ESC: u8 = 0x1B;
    const BEL_BYTE: u8 = 0x07;
    const C1_PAD_BYTE: u8 = 0x80; // PAD
    const IND_C1_BYTE: u8 = 0x84; // IND
    const ST_C1_BYTE: u8 = 0x9C; // String Terminator

    const CHAR_A_BYTE: u8 = 0x41; // 'A'
    const CHAR_B_BYTE: u8 = 0x42; // 'B'
    const CHAR_C_BYTE: u8 = 0x63; // 'c' (used in RIS)

    // Helper function, assuming AnsiProcessor is the public API to test
    fn process_bytes_unicode(bytes: &[u8]) -> Vec<Parsed> {
        let mut processor = AnsiProcessor::new();
        parse(&mut processor, bytes)
    }

    #[test]
    fn it_should_handle_esc_c_ris_after_interrupted_utf8() {
        let bytes = &[0xE2, ESC, CHAR_C_BYTE]; // Incomplete '€', then ESC c
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::Esc(EscCommand::ResetToInitialState)), // Assuming from_esc maps 'c' to this
            ],
            "ESC c (RIS) should be processed after UTF-8 interruption"
        );
    }

    #[test]
    fn it_should_handle_c0_bel_and_char_after_interrupted_utf8() {
        let bytes = &[0xF0, BEL_BYTE, CHAR_A_BYTE]; // Incomplete '😀', then BEL, then 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::C0Control(C0Control::BEL)),
                Char('A'),
            ],
            "BEL and char should be processed after UTF-8 interruption"
        );
    }

    #[test]
    fn it_should_decode_valid_utf8_containing_c1_byte_value_for_ind_and_then_char() {
        let bytes = &[0xE2, 0x82, IND_C1_BYTE, CHAR_B_BYTE]; // E2 82 84 is '₄' (U+2084)
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Char('₄'), Char('B'),],
            "0xE2 0x82 0x84 should decode to '₄', not be interrupted by 0x84 as C1 IND"
        );
    }

    #[test]
    fn it_should_handle_complex_interruptions_and_valid_chars_in_sequence() {
        let bytes = &[
            0xE2,        // Start of '€'
            ESC,         // ESC (interrupts '€')
            CHAR_A_BYTE, // 'A' (becomes part of ESC A or Print('A') depending on parser)
            0xF0,
            0x9F,     // Start of '😀'
            BEL_BYTE, // BEL (interrupts '😀')
            0xC2,
            0xA2,        // '¢' (complete char)
            ESC,         // ESC
            CHAR_C_BYTE, // 'c' (RIS)
        ];
        let commands = process_bytes_unicode(bytes);

        let mut expected_commands = vec![
            Char(char::REPLACEMENT_CHARACTER), // For interrupted 0xE2
        ];
        // Check how ESC 'A' is handled (assuming it's not a defined sequence, might print 'A')
        match AnsiCommand::from_esc('A') {
            None => expected_commands.push(Char('A')),
            Some(command) => expected_commands.push(Command(command)),
        }
        expected_commands.extend(vec![
            Char(char::REPLACEMENT_CHARACTER), // For interrupted 0xF0, 0x9F
            Command(AnsiCommand::C0Control(C0Control::BEL)),
            Char('¢'),
            Command(AnsiCommand::Esc(EscCommand::ResetToInitialState)),
        ]);
        assert_eq!(commands, expected_commands);
    }

    #[test]
    fn it_should_process_bel_correctly() {
        let bytes = &[BEL_BYTE];
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Command(AnsiCommand::C0Control(C0Control::BEL))]
        );
    }

    #[test]
    fn it_should_process_esc_c_ris_correctly() {
        let bytes = &[ESC, CHAR_C_BYTE];
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Command(AnsiCommand::Esc(EscCommand::ResetToInitialState))]
        );
    }

    #[test]
    fn it_should_handle_c0_nul_and_print_after_interrupted_utf8() {
        let bytes = &[0xE2, 0x82, NUL, CHAR_A_BYTE]; // Partial '€', NUL, 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::C0Control(C0Control::NUL)),
                Char('A'),
            ]
        );
    }

    #[test]
    fn it_should_handle_c0_etx_and_esc_sequence_after_interrupted_utf8() {
        let bytes = &[0xF0, 0x9F, ETX, ESC, b'D']; // Partial '😀', ETX, ESC D (IND)
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::C0Control(C0Control::ETX)),
                Command(AnsiCommand::Esc(EscCommand::Index)), // Assuming from_esc maps 'D' to Index
            ]
        );
    }

    #[test]
    fn it_should_decode_valid_utf8_containing_c1_byte_value_for_pad_and_then_char() {
        let bytes = &[0xC2, C1_PAD_BYTE, CHAR_A_BYTE]; // C2 80 is U+0080 (PAD control char)
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char('\u{0080}'), // Valid UTF-8 for C1 PAD
                Char('A'),
            ]
        );
    }

    #[test]
    fn it_should_handle_c1_st_and_char_after_interrupted_4_byte_utf8() {
        let bytes = &[0xF0, 0x9F, ST_C1_BYTE, CHAR_A_BYTE]; // Partial '😀', C1 ST (0x9C), 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                // 0x9C (ST_C1_BYTE) is now ignored by process_byte_as_new_token
                // after the UTF-8 sequence F0 9F 9C fails and 9C is reprocessed.
                Char('A'),
            ],
            "C1 ST (0x9C) after failed UTF-8 should be ignored, then 'A' printed"
        );
    }

    #[test]
    fn it_should_handle_esc_ris_after_3_byte_utf8_interrupted_at_2nd_byte() {
        let bytes = &[0xE2, 0x82, ESC, CHAR_C_BYTE]; // Partial '€', ESC c
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::Esc(EscCommand::ResetToInitialState)),
            ]
        );
    }

    #[test]
    fn it_should_handle_esc_ris_after_4_byte_utf8_interrupted_at_1st_byte() {
        let bytes = &[0xF0, ESC, CHAR_C_BYTE]; // Partial '😀', ESC c
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::Esc(EscCommand::ResetToInitialState)),
            ]
        );
    }

    #[test]
    fn it_should_handle_esc_ris_after_4_byte_utf8_interrupted_at_3rd_byte() {
        let bytes = &[0xF0, 0x9F, 0x98, ESC, CHAR_C_BYTE]; // Partial '😀', ESC c
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::Esc(EscCommand::ResetToInitialState)),
            ]
        );
    }

    #[test]
    fn it_should_handle_double_utf8_interruption_by_esc_then_c0() {
        let bytes = &[0xE2, ESC, b'M', 0xF0, 0x9F, BEL_BYTE]; // Partial '€', ESC M (RI), Partial '😀', BEL
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::Esc(EscCommand::ReverseIndex)), // Assuming from_esc maps 'M' to RI
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::C0Control(C0Control::BEL)),
            ]
        );
    }

    #[test]
    fn it_should_handle_invalid_utf8_continuation_followed_by_chars() {
        let bytes = &[0xE2, 0x41, 0x42]; // 0xE2 (start €), 'A' (invalid cont.), 'B'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER), // For 0xE2 + 0x41 attempt
                Char('A'),
                Char('B'),
            ]
        );
    }

    #[test]
    fn it_should_handle_overlong_utf8_sequence_c1_af_as_replacement_chars() {
        let bytes = &[0xC1, 0xAF]; // 0xC1 is invalid start, 0xAF is invalid start
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Char(char::REPLACEMENT_CHARACTER),
            ]
        );
    }

    #[test]
    fn it_should_replace_incomplete_3_of_4_byte_utf8_at_stream_end() {
        let bytes = &[0xF0, 0x9F, 0x98]; // Incomplete '😀'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(commands, vec![Char(char::REPLACEMENT_CHARACTER),]);
    }

    #[test]
    fn it_should_handle_del_interrupting_utf8_then_char() {
        let bytes = &[0xE2, 0x7F, CHAR_A_BYTE]; // Partial '€', DEL (0x7F), 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER),
                Command(AnsiCommand::C0Control(C0Control::DEL)),
                Char('A'),
            ]
        );
    }

    #[test]
    fn it_should_handle_standalone_c1_nel_between_chars_as_replacement() {
        let bytes = &[0x41, 0x84, 0x42]; // A, NEL (C1), B
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Char('A'), Char(std::char::REPLACEMENT_CHARACTER), Char('B'),],
            "C1 NEL (0x84) should be ignored between A and B"
        );
    }

    #[test]
    fn it_should_handle_c1_like_byte_as_part_of_invalid_utf8_sequence() {
        let bytes = &[0xE2, 0x84, 0x41]; // Partial UTF-8 'E2', then 0x84 (C1 NEL), then 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER), // For the invalid E2 84 41 sequence

                Char('A'),
            ],
            "0x84, when consumed by Utf8Decoder as part of an invalid sequence, should lead to REPLACEMENT_CHARACTER for the sequence, then 'A'"
        );
    }

    #[test]
    fn it_should_handle_c1_like_byte_in_invalid_4_byte_utf8_sequence() {
        let bytes = &[0xF0, 0x9F, 0x84, 0x41]; // Partial UTF-8, 0x84 (C1 NEL), 'A'
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char(char::REPLACEMENT_CHARACTER), // For the invalid F0 9F 84 41 sequence
                Char('A'),
            ],
            "0x84, when consumed by Utf8Decoder as part of an invalid 4-byte sequence, should lead to REPLACEMENT_CHARACTER, then 'A'"
        );
    }

    #[test]
    fn it_should_correctly_decode_euro_sign_followed_by_char() {
        let bytes = &[0xE2, 0x82, 0xAC, 0x41]; // € then A
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Char('€'), Char('A'),],
            "Euro sign (E2 82 AC) should decode correctly, followed by A"
        );
    }

    #[test]
    fn it_should_replace_standalone_c1_ind_after_valid_utf8() {
        let bytes = &[0xE2, 0x82, 0xAC, 0x85, 0x41]; // € , IND (C1), A
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![Char('€'), Char(std::char::REPLACEMENT_CHARACTER), Char('A'),],
            "C1 IND (0x85) should be ignored after €"
        );
    }

    #[test]
    fn it_should_ignore_sequence_of_standalone_c1_controls() {
        let bytes = &[0x41, 0x84, 0x85, 0x42]; // A, NEL (C1), IND (C1), B
        let commands = process_bytes_unicode(bytes);
        assert_eq!(
            commands,
            vec![
                Char('A'),
                Char(std::char::REPLACEMENT_CHARACTER),
                Char(std::char::REPLACEMENT_CHARACTER),
                Char('B'),
            ],
            "Sequence of C1 controls (0x84, 0x85) should be ignored"
        );
    }
}

#[test]
fn it_should_handle_esc_k_screen_title_sequence() {
    let bytes = b"\x1Bkls\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Apc(b"ls".to_vec()))],
        "ESC k (screen title sequence) should consume title text and not print it"
    );
}

#[test]
fn it_should_handle_esc_k_with_empty_title() {
    let bytes = b"\x1Bk\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Apc(b"".to_vec()))],
        "ESC k with empty title should produce empty Apc command"
    );
}

#[test]
fn it_should_handle_esc_k_with_longer_title() {
    let bytes = b"\x1Bkvim ~/.bashrc\x1B\\";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Apc(b"vim ~/.bashrc".to_vec()))],
        "ESC k with longer title should consume all text until ST"
    );
}

#[test]
fn it_should_handle_text_before_and_after_esc_k_sequence() {
    let bytes = b"Before\x1Bkls\x1B\\After";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![
            Char('B'),
            Char('e'),
            Char('f'),
            Char('o'),
            Char('r'),
            Char('e'),
            Command(AnsiCommand::Apc(b"ls".to_vec())),
            Char('A'),
            Char('f'),
            Char('t'),
            Char('e'),
            Char('r'),
        ],
        "Text before and after ESC k sequence should print correctly, title should be consumed"
    );
}

// --- Character Set Designation Tests (ESC ( ) * + with final byte) ---

#[test]
fn it_should_process_esc_open_paren_b_usascii_charset() {
    // ESC ( B - Select US ASCII as G0 character set
    let bytes = b"\x1B(B";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '(', 'B'
        )))],
        "ESC ( B should select US ASCII charset"
    );
}

#[test]
fn it_should_process_esc_open_paren_0_dec_graphics_charset() {
    // ESC ( 0 - Select DEC Special Character and Line Drawing Set as G0
    let bytes = b"\x1B(0";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '(', '0'
        )))],
        "ESC ( 0 should select DEC Special Graphics charset"
    );
}

#[test]
fn it_should_process_esc_close_paren_a_uk_charset() {
    // ESC ) A - Select UK as G1 character set
    let bytes = b"\x1B)A";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            ')', 'A'
        )))],
        "ESC ) A should select UK charset as G1"
    );
}

#[test]
fn it_should_process_esc_star_with_dec_supplemental() {
    // ESC * < - Select DEC Supplemental as G2
    let bytes = b"\x1B*<";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '*', '<'
        )))],
        "ESC * < should select DEC Supplemental charset as G2"
    );
}

#[test]
fn it_should_process_esc_plus_with_dec_technical() {
    // ESC + > - Select DEC Technical as G3
    let bytes = b"\x1B+>";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '+', '>'
        )))],
        "ESC + > should select DEC Technical charset as G3"
    );
}

#[test]
fn it_should_process_charset_designator_boundary_low() {
    // ESC ( 0 - '0' is 0x30, the lowest valid charset designator
    let bytes = b"\x1B(0";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '(', '0'
        )))],
        "ESC ( 0 (0x30) should be valid - lowest boundary"
    );
}

#[test]
fn it_should_process_charset_designator_boundary_high() {
    // ESC ( ~ - '~' is 0x7E, the highest valid charset designator
    let bytes = b"\x1B(~";
    let commands = process_bytes(bytes);
    assert_eq!(
        commands,
        vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
            '(', '~'
        )))],
        "ESC ( ~ (0x7E) should be valid - highest boundary"
    );
}

#[test]
fn it_should_process_charset_special_designators() {
    // Test special characters that are valid charset designators
    let test_cases = [
        (':', "colon"),
        (';', "semicolon"),
        ('=', "equals (Swiss charset)"),
        ('?', "question mark"),
        ('@', "at sign"),
        ('[', "open bracket"),
        (']', "close bracket"),
        ('^', "caret"),
        ('_', "underscore"),
        ('`', "backtick"),
        ('{', "open brace"),
        ('|', "pipe"),
        ('}', "close brace"),
    ];

    for (designator, name) in test_cases {
        let bytes = format!("\x1B({}", designator);
        let commands = process_bytes(bytes.as_bytes());
        assert_eq!(
            commands,
            vec![Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(
                '(', designator
            )))],
            "ESC ( {} ({}) should be a valid charset designator",
            designator,
            name
        );
    }
}

#[test]
fn it_should_reject_charset_designator_below_valid_range() {
    // ESC ( / - '/' is 0x2F, below the valid range (0x30-0x7E)
    let bytes = b"\x1B(/";
    let commands = process_bytes(bytes);
    // Invalid charset designator should not produce a SelectCharacterSet command
    assert!(
        !commands.iter().any(|c| matches!(
            c,
            Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(_, _)))
        )),
        "ESC ( / (0x2F) should be rejected - below valid range"
    );
}

#[test]
fn it_should_reject_charset_designator_above_valid_range() {
    // ESC ( DEL - DEL is 0x7F, above the valid range (0x30-0x7E)
    let bytes = b"\x1B(\x7F";
    let commands = process_bytes(bytes);
    // Invalid charset designator should not produce a SelectCharacterSet command
    assert!(
        !commands.iter().any(|c| matches!(
            c,
            Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(_, _)))
        )),
        "ESC ( DEL (0x7F) should be rejected - above valid range"
    );
}

#[test]
fn it_should_reject_space_as_charset_designator() {
    // ESC ( SP - Space is 0x20, below the valid range
    let bytes = b"\x1B( ";
    let commands = process_bytes(bytes);
    assert!(
        !commands.iter().any(|c| matches!(
            c,
            Command(AnsiCommand::Esc(EscCommand::SelectCharacterSet(_, _)))
        )),
        "ESC ( SP (0x20) should be rejected - not a valid charset designator"
    );
}

// ---------------------------------------------------------------------------
// Mutation tests
//
// Each test here is designed to kill a specific class of mutation that might
// otherwise survive the test suite above. The comments name the mutation.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod mutation_tests {
    use super::{
        super::commands::{AnsiCommand, Attribute, CsiCommand, EscCommand},
        process_bytes, Char, Command,
    };
    use crate::color::{Color, NamedColor};
    use test_log::test;

    // -----------------------------------------------------------------------
    // SGR basic attributes
    // Mutations: swap SGR constants, wrong Attribute variant, missing arms
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_sgr_1_as_bold() {
        let cmds = process_bytes(b"\x1b[1m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Bold]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_2_as_faint() {
        let cmds = process_bytes(b"\x1b[2m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Faint]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_3_as_italic() {
        let cmds = process_bytes(b"\x1b[3m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Italic]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_4_as_underline() {
        let cmds = process_bytes(b"\x1b[4m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Underline]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_5_as_blink_slow() {
        let cmds = process_bytes(b"\x1b[5m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::BlinkSlow]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_6_as_blink_rapid() {
        let cmds = process_bytes(b"\x1b[6m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::BlinkRapid]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_7_as_reverse() {
        let cmds = process_bytes(b"\x1b[7m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Reverse]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_8_as_conceal() {
        let cmds = process_bytes(b"\x1b[8m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Conceal]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_9_as_strikethrough() {
        let cmds = process_bytes(b"\x1b[9m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Strikethrough]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_21_as_underline_double() {
        let cmds = process_bytes(b"\x1b[21m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::UnderlineDouble]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_22_as_normal_intensity() {
        let cmds = process_bytes(b"\x1b[22m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoBold]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_23_as_no_italic() {
        let cmds = process_bytes(b"\x1b[23m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoItalic]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_24_as_no_underline() {
        let cmds = process_bytes(b"\x1b[24m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoUnderline]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_25_as_no_blink() {
        let cmds = process_bytes(b"\x1b[25m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoBlink]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_27_as_no_reverse() {
        let cmds = process_bytes(b"\x1b[27m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoReverse]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_28_as_no_conceal() {
        let cmds = process_bytes(b"\x1b[28m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoConceal]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_29_as_no_strikethrough() {
        let cmds = process_bytes(b"\x1b[29m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoStrikethrough]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_53_as_overlined() {
        let cmds = process_bytes(b"\x1b[53m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Overlined]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_55_as_no_overlined() {
        let cmds = process_bytes(b"\x1b[55m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::NoOverlined]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_58_as_underline_color_set() {
        // 58;5;42 -> UnderlineColor(Indexed(42))
        let cmds = process_bytes(b"\x1b[58;5;42m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::UnderlineColor(Color::Indexed(42))]
            )))]
        );

        // 58;2;10;20;30 -> UnderlineColor(Rgb(10, 20, 30))
        let cmds = process_bytes(b"\x1b[58;2;10;20;30m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::UnderlineColor(Color::Rgb(10, 20, 30))]
            )))]
        );
    }

    #[test]
    fn it_should_parse_sgr_59_as_underline_color_default() {
        let cmds = process_bytes(b"\x1b[59m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::UnderlineColor(Color::Default)]
            )))]
        );
    }

    // -----------------------------------------------------------------------
    // SGR foreground color offset arithmetic (param - SGR_FG_BLACK)
    // Mutations: wrong base constant (29 instead of 30), wrong NamedColor variant
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_map_sgr_30_to_37_to_the_eight_normal_foreground_colors() {
        // Tests every entry in map_basic_code_to_color for Normal intensity.
        // A mutation that shifts the base constant by ±1 would fail on Black or White.
        let cases: &[(u8, NamedColor)] = &[
            (30, NamedColor::Black),
            (31, NamedColor::Red),
            (32, NamedColor::Green),
            (33, NamedColor::Yellow),
            (34, NamedColor::Blue),
            (35, NamedColor::Magenta),
            (36, NamedColor::Cyan),
            (37, NamedColor::White),
        ];
        for &(code, expected_color) in cases {
            let input = format!("\x1b[{}m", code);
            let cmds = process_bytes(input.as_bytes());
            assert_eq!(
                cmds,
                vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                    vec![Attribute::Foreground(Color::Named(expected_color))]
                )))],
                "SGR {} should produce Foreground({:?})",
                code,
                expected_color
            );
        }
    }

    #[test]
    fn it_should_parse_sgr_39_as_fg_default() {
        // Mutation: wrong constant (38 vs 39 would change to extended-color path)
        let cmds = process_bytes(b"\x1b[39m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Foreground(Color::Default)]
            )))]
        );
    }

    // -----------------------------------------------------------------------
    // SGR background color offset arithmetic (param - SGR_BG_BLACK)
    // Mutations: wrong base constant (39 instead of 40), wrong variant
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_map_sgr_40_to_47_to_the_eight_normal_background_colors() {
        let cases: &[(u8, NamedColor)] = &[
            (40, NamedColor::Black),
            (41, NamedColor::Red),
            (42, NamedColor::Green),
            (43, NamedColor::Yellow),
            (44, NamedColor::Blue),
            (45, NamedColor::Magenta),
            (46, NamedColor::Cyan),
            (47, NamedColor::White),
        ];
        for &(code, expected_color) in cases {
            let input = format!("\x1b[{}m", code);
            let cmds = process_bytes(input.as_bytes());
            assert_eq!(
                cmds,
                vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                    vec![Attribute::Background(Color::Named(expected_color))]
                )))],
                "SGR {} should produce Background({:?})",
                code,
                expected_color
            );
        }
    }

    #[test]
    fn it_should_parse_sgr_49_as_bg_default() {
        let cmds = process_bytes(b"\x1b[49m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Background(Color::Default)]
            )))]
        );
    }

    // -----------------------------------------------------------------------
    // SGR bright foreground colors (90-97)
    // Mutations: wrong base (89 vs 90), wrong intensity branch
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_map_sgr_90_to_97_to_the_eight_bright_foreground_colors() {
        let cases: &[(u8, NamedColor)] = &[
            (90, NamedColor::BrightBlack),
            (91, NamedColor::BrightRed),
            (92, NamedColor::BrightGreen),
            (93, NamedColor::BrightYellow),
            (94, NamedColor::BrightBlue),
            (95, NamedColor::BrightMagenta),
            (96, NamedColor::BrightCyan),
            (97, NamedColor::BrightWhite),
        ];
        for &(code, expected_color) in cases {
            let input = format!("\x1b[{}m", code);
            let cmds = process_bytes(input.as_bytes());
            assert_eq!(
                cmds,
                vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                    vec![Attribute::Foreground(Color::Named(expected_color))]
                )))],
                "SGR {} should produce Foreground({:?})",
                code,
                expected_color
            );
        }
    }

    // -----------------------------------------------------------------------
    // SGR bright background colors (100-107)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_map_sgr_100_to_107_to_the_eight_bright_background_colors() {
        let cases: &[(u8, NamedColor)] = &[
            (100, NamedColor::BrightBlack),
            (101, NamedColor::BrightRed),
            (102, NamedColor::BrightGreen),
            (103, NamedColor::BrightYellow),
            (104, NamedColor::BrightBlue),
            (105, NamedColor::BrightMagenta),
            (106, NamedColor::BrightCyan),
            (107, NamedColor::BrightWhite),
        ];
        for &(code, expected_color) in cases {
            let input = format!("\x1b[{}m", code);
            let cmds = process_bytes(input.as_bytes());
            assert_eq!(
                cmds,
                vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                    vec![Attribute::Background(Color::Named(expected_color))]
                )))],
                "SGR {} should produce Background({:?})",
                code,
                expected_color
            );
        }
    }

    // -----------------------------------------------------------------------
    // SGR 256-color and RGB truecolor
    // Mutations: wrong mode sub-parameter (4 vs 5, 1 vs 2), Fg vs Bg confusion
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_select_indexed_foreground_color_zero() {
        // 38;5;0 -> Foreground(Indexed(0))
        let cmds = process_bytes(b"\x1b[38;5;0m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Foreground(Color::Indexed(0))]
            )))]
        );
    }

    #[test]
    fn it_should_select_indexed_foreground_color_255() {
        // 38;5;255 -> Foreground(Indexed(255))
        let cmds = process_bytes(b"\x1b[38;5;255m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Foreground(Color::Indexed(255))]
            )))]
        );
    }

    #[test]
    fn it_should_select_an_indexed_background_color() {
        // 48;5;100 -> Background(Indexed(100))
        // Mutation: mixing up 38 and 48 would swap Fg/Bg
        let cmds = process_bytes(b"\x1b[48;5;100m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Background(Color::Indexed(100))]
            )))]
        );
    }

    #[test]
    fn it_should_select_a_truecolor_foreground() {
        // 38;2;255;128;0 -> Foreground(Rgb(255, 128, 0))
        let cmds = process_bytes(b"\x1b[38;2;255;128;0m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Foreground(Color::Rgb(255, 128, 0))]
            )))]
        );
    }

    #[test]
    fn it_should_select_a_truecolor_background() {
        // 48;2;10;20;30 -> Background(Rgb(10, 20, 30))
        let cmds = process_bytes(b"\x1b[48;2;10;20;30m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Background(Color::Rgb(10, 20, 30))]
            )))]
        );
    }

    #[test]
    fn it_should_read_truecolor_channels_in_red_green_blue_order() {
        // Explicitly verify R,G,B order - a mutation swapping two channel reads would survive
        // a test using equal values. Using distinct non-symmetric values.
        let cmds = process_bytes(b"\x1b[38;2;1;2;3m");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(
                vec![Attribute::Foreground(Color::Rgb(1, 2, 3))]
            )))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI cursor movement: default parameter must be 1
    // Mutations: param_or_1 returns 0 instead of 1, or uses param_or(0) default
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_move_the_cursor_up_one_row_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[A");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorUp(1)))]
        );
    }

    #[test]
    fn it_should_treat_a_zero_cursor_up_count_as_one() {
        // param_or_1 applies max(1), so 0 -> 1
        let cmds = process_bytes(b"\x1b[0A");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorUp(1)))]
        );
    }

    #[test]
    fn it_should_move_the_cursor_up_by_an_explicit_count() {
        let cmds = process_bytes(b"\x1b[5A");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorUp(5)))]
        );
    }

    #[test]
    fn it_should_move_the_cursor_down_one_row_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[B");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorDown(1)))]
        );
    }

    #[test]
    fn it_should_move_the_cursor_forward_one_column_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[C");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorForward(1)))]
        );
    }

    #[test]
    fn it_should_move_the_cursor_backward_one_column_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[D");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorBackward(1)))]
        );
    }

    #[test]
    fn it_should_move_to_the_next_line_by_one_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[E");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorNextLine(1)))]
        );
    }

    #[test]
    fn it_should_move_to_the_previous_line_by_one_when_no_count_is_given() {
        let cmds = process_bytes(b"\x1b[F");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorPrevLine(1)))]
        );
    }

    #[test]
    fn it_should_move_to_column_one_when_cursor_character_absolute_has_no_count() {
        let cmds = process_bytes(b"\x1b[G");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(
                CsiCommand::CursorCharacterAbsolute(1)
            ))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI cursor position: both row and col default to 1
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_position_the_cursor_at_the_given_row_and_column() {
        let cmds = process_bytes(b"\x1b[5;10H");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(5, 10)))]
        );
    }

    #[test]
    fn it_should_default_the_column_to_one_when_only_a_row_is_given() {
        let cmds = process_bytes(b"\x1b[3H");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(3, 1)))]
        );
    }

    #[test]
    fn it_should_home_the_cursor_when_cup_has_no_parameters() {
        // ESC [ H with no params = home (1,1); tested above but repeat here for clarity
        let cmds = process_bytes(b"\x1b[H");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(1, 1)))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI erase: EraseInDisplay and EraseInLine default to 0, not 1
    // Mutation: using param_or_1 instead of param_or(0,0) would give 1
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_erase_from_the_cursor_to_the_end_of_the_display_when_no_mode_is_given() {
        let cmds = process_bytes(b"\x1b[J");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::EraseInDisplay(0)))]
        );
    }

    #[test]
    fn it_should_erase_the_whole_display_for_mode_two() {
        let cmds = process_bytes(b"\x1b[2J");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::EraseInDisplay(2)))]
        );
    }

    #[test]
    fn it_should_erase_from_the_cursor_to_the_end_of_the_line_when_no_mode_is_given() {
        let cmds = process_bytes(b"\x1b[K");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::EraseInLine(0)))]
        );
    }

    #[test]
    fn it_should_erase_from_the_line_start_to_the_cursor_for_mode_one() {
        let cmds = process_bytes(b"\x1b[1K");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::EraseInLine(1)))]
        );
    }

    // -----------------------------------------------------------------------
    // ESC command dispatch: every ESC final-char mapping
    // Mutations: wrong char in from_esc match arm, swapped EscCommand variants
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_esc_d_as_index() {
        let cmds = process_bytes(b"\x1bD");
        assert_eq!(cmds, vec![Command(AnsiCommand::Esc(EscCommand::Index))]);
    }

    #[test]
    fn it_should_parse_esc_e_as_next_line() {
        let cmds = process_bytes(b"\x1bE");
        assert_eq!(cmds, vec![Command(AnsiCommand::Esc(EscCommand::NextLine))]);
    }

    #[test]
    fn it_should_parse_esc_h_as_set_tab_stop() {
        let cmds = process_bytes(b"\x1bH");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::SetTabStop))]
        );
    }

    #[test]
    fn it_should_parse_esc_m_as_reverse_index() {
        let cmds = process_bytes(b"\x1bM");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::ReverseIndex))]
        );
    }

    #[test]
    fn it_should_parse_esc_7_as_save_cursor() {
        let cmds = process_bytes(b"\x1b7");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::SaveCursor))]
        );
    }

    #[test]
    fn it_should_parse_esc_8_as_restore_cursor() {
        let cmds = process_bytes(b"\x1b8");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::RestoreCursor))]
        );
    }

    #[test]
    fn it_should_parse_esc_c_as_reset_to_initial_state() {
        let cmds = process_bytes(b"\x1bc");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::ResetToInitialState))]
        );
    }

    #[test]
    fn it_should_parse_esc_n_as_single_shift_2() {
        let cmds = process_bytes(b"\x1bN");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::SingleShift2))]
        );
    }

    #[test]
    fn it_should_parse_esc_o_as_single_shift_3() {
        let cmds = process_bytes(b"\x1bO");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Esc(EscCommand::SingleShift3))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI MAX_PARAMS boundary enforcement
    // Mutation: `<` to `<=` in add_param would allow 17 params (the 17th
    //           would be added and the 16th dropped or the limit off by one).
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_accept_exactly_sixteen_csi_parameters() {
        // SGR with 16 parameters: 1;2;0;0;... (14 zeros)
        // All 16 must be collected and processed.
        let cmds = process_bytes(b"\x1b[1;2;0;0;0;0;0;0;0;0;0;0;0;0;0;0m");
        let Some(Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(attrs)))) = cmds.first()
        else {
            panic!("expected SetGraphicsRendition, got {:?}", cmds);
        };
        // Checking len kills mutations that reduce MAX_PARAMS below 16.
        assert_eq!(attrs.len(), 16, "all 16 params must be retained");
        assert_eq!(
            attrs[0],
            Attribute::Bold,
            "first of 16 params should be Bold"
        );
        assert_eq!(
            attrs[1],
            Attribute::Faint,
            "second of 16 params should be Faint"
        );
    }

    #[test]
    fn it_should_drop_the_seventeenth_csi_parameter() {
        // 16 zeros then ;7 (Reverse). The 17th param (7) must be ignored.
        // We send: ESC [ 0;0;0;0;0;0;0;0;0;0;0;0;0;0;0;0;7m
        //          that's 16 zeros + 1 extra -> the 7 (Reverse) is the 17th and dropped.
        let cmds = process_bytes(b"\x1b[0;0;0;0;0;0;0;0;0;0;0;0;0;0;0;0;7m");
        let Some(Command(AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(attrs)))) = cmds.first()
        else {
            panic!("expected SetGraphicsRendition, got {:?}", cmds);
        };
        // Every kept attribute should be Reset (0); Reverse (7) must NOT appear.
        assert!(
            !attrs.contains(&Attribute::Reverse),
            "17th param (Reverse) should have been dropped; got attrs: {:?}",
            attrs
        );
    }

    // -----------------------------------------------------------------------
    // UTF-8 boundary: exact invalid/valid byte transitions
    // Mutations: off-by-one on UTF8_2_BYTE_MIN (0xC2), UTF8_4_BYTE_MAX (0xF4),
    //            continuation range (0x80..=0xBF)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_replace_an_0xc1_byte_as_an_invalid_utf8_start() {
        // 0xC1 is just below the valid 2-byte start range (0xC2)
        let cmds = process_bytes(&[0xC1, 0x80]);
        // Both bytes should produce replacement characters, not a valid char
        assert!(
            cmds.iter().all(|c| c == &Char(char::REPLACEMENT_CHARACTER)),
            "0xC1 must be an invalid start; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_decode_a_two_byte_utf8_sequence_starting_at_0xc2() {
        // 0xC2 0x80 = U+0080 (PAD) - lowest valid 2-byte sequence
        let cmds = process_bytes(&[0xC2, 0x80]);
        assert_eq!(
            cmds,
            vec![Char('\u{0080}')],
            "0xC2 0x80 must decode to U+0080"
        );
    }

    #[test]
    fn it_should_decode_the_highest_valid_four_byte_utf8_sequence() {
        // 0xF4 0x8F 0xBF 0xBF = U+10FFFF (highest valid code point)
        let cmds = process_bytes(&[0xF4, 0x8F, 0xBF, 0xBF]);
        assert_eq!(
            cmds,
            vec![Char('\u{10FFFF}')],
            "0xF4 0x8F 0xBF 0xBF must decode to U+10FFFF"
        );
    }

    #[test]
    fn it_should_replace_an_0xf5_byte_as_an_invalid_utf8_start() {
        // 0xF5 is just above the valid 4-byte start range (0xF4)
        let cmds = process_bytes(&[0xF5, 0x80, 0x80, 0x80]);
        assert!(
            cmds.iter().any(|c| c == &Char(char::REPLACEMENT_CHARACTER)),
            "0xF5 must be invalid; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_reject_0x7f_as_a_utf8_continuation_byte() {
        // 0xE2 starts a 3-byte sequence; 0x7F is DEL (not a continuation byte 0x80..=0xBF)
        // Should abort the UTF-8 sequence and emit replacement + DEL control
        let cmds = process_bytes(&[0xE2, 0x7F]);
        assert!(
            cmds.iter().any(|c| c == &Char(char::REPLACEMENT_CHARACTER)),
            "0x7F after 3-byte start must not be a valid continuation; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_reject_0xc0_as_a_utf8_continuation_byte() {
        // 0xC0 is above the continuation range (0x80..=0xBF)
        // Should abort the UTF-8 sequence
        let cmds = process_bytes(&[0xE2, 0xC0]);
        assert!(
            cmds.iter().any(|c| c == &Char(char::REPLACEMENT_CHARACTER)),
            "0xC0 after 3-byte start must not be a valid continuation; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_accept_0xbf_as_a_utf8_continuation_byte() {
        // 0xDF 0xBF = U+07FF - uses 0xBF which is the highest continuation byte
        let cmds = process_bytes(&[0xDF, 0xBF]);
        assert_eq!(
            cmds,
            vec![Char('\u{07FF}')],
            "0xDF 0xBF must decode to U+07FF"
        );
    }

    // -----------------------------------------------------------------------
    // CAN / SUB cancel string sequences
    // Mutations: wrong C0 byte constant in the match (0x17 instead of 0x18)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_cancel_an_osc_string_on_can() {
        // CAN (0x18) inside an OSC should discard the string and return to ground
        let cmds = process_bytes(b"\x1b]0;title\x18rest");
        // No Osc command should appear; "rest" prints normally
        assert!(
            !cmds
                .iter()
                .any(|c| matches!(c, Command(AnsiCommand::Osc(_)))),
            "CAN must cancel OSC; got {:?}",
            cmds
        );
        assert!(
            cmds.iter().any(|c| c == &Char('r')),
            "text after CAN must print; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_cancel_an_osc_string_on_sub() {
        // SUB (0x1A) inside an OSC should also discard it
        let cmds = process_bytes(b"\x1b]0;title\x1Arest");
        assert!(
            !cmds
                .iter()
                .any(|c| matches!(c, Command(AnsiCommand::Osc(_)))),
            "SUB must cancel OSC; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_cancel_a_dcs_string_on_can() {
        let cmds = process_bytes(b"\x1bPdata\x18rest");
        assert!(
            !cmds
                .iter()
                .any(|c| matches!(c, Command(AnsiCommand::Dcs(_)))),
            "CAN must cancel DCS; got {:?}",
            cmds
        );
    }

    #[test]
    fn it_should_truncate_an_osc_string_past_the_length_limit_instead_of_dropping_it() {
        // Mirrors MAX_OSC_LEN in ansi/parser.rs. A hostile or buggy peer can send an
        // unbounded OSC payload, so the parser caps it — but the command must still
        // arrive, truncated, rather than being discarded or growing without bound.
        const MAX_OSC_LEN: usize = 1024;

        let mut input = b"\x1b]0;".to_vec();
        input.extend_from_slice(&vec![b'x'; MAX_OSC_LEN * 2]);
        input.push(0x07); // BEL terminates the string

        let cmds = process_bytes(&input);
        let Some(Command(AnsiCommand::Osc(data))) = cmds.first() else {
            panic!("an over-long OSC must still yield an Osc command; got {cmds:?}");
        };
        assert_eq!(
            data.len(),
            MAX_OSC_LEN,
            "OSC payload must be capped at MAX_OSC_LEN (ansi/parser.rs)"
        );
    }

    #[test]
    fn it_should_not_leak_a_cancelled_osc_string_into_the_next_one() {
        // Cancelling must clear the string buffer, not merely return to ground:
        // a retained buffer would prefix the *next* OSC's payload.
        let cmds = process_bytes(b"\x1b]0;oldjunk\x18\x1b]1;newdata\x07");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Osc(b"1;newdata".to_vec()))],
            "the cancelled sequence's bytes must not appear in the next OSC's payload"
        );
    }

    // -----------------------------------------------------------------------
    // CSI param overflow: u16 saturation at MAX
    // Mutation: removing checked_mul/checked_add would panic or wrap on overflow
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_saturate_an_overflowing_csi_parameter_instead_of_panicking() {
        // A number larger than u16::MAX (65535) should saturate to u16::MAX, not panic
        let cmds = process_bytes(b"\x1b[99999A");
        // Should produce CursorUp with some value (saturated), not panic
        assert_eq!(cmds.len(), 1, "should produce exactly one command");
        let Command(AnsiCommand::Csi(CsiCommand::CursorUp(n))) = cmds[0] else {
            panic!("should still produce CursorUp; got {:?}", cmds);
        };
        assert_eq!(n, u16::MAX, "overflow must saturate to u16::MAX, got {}", n);
    }

    // -----------------------------------------------------------------------
    // CSI clear-tab-stop parameter values
    // Mutation: wrong W-param mapping (0->SetTabStop, 2->ClearTabStops(0),
    //           5->ClearTabStops(3) - each value is distinct)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_set_a_tab_stop_for_ctc_zero() {
        let cmds = process_bytes(b"\x1b[0W");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetTabStop))]
        );
    }

    #[test]
    fn it_should_clear_the_current_tab_stop_for_ctc_two() {
        let cmds = process_bytes(b"\x1b[2W");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::ClearTabStops(0)))]
        );
    }

    #[test]
    fn it_should_clear_all_tab_stops_for_ctc_five() {
        let cmds = process_bytes(b"\x1b[5W");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::ClearTabStops(3)))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI scroll up/down distinction
    // Mutations: confusing S (scroll up) with T (scroll down)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_csi_s_as_scroll_up() {
        let cmds = process_bytes(b"\x1b[3S");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::ScrollUp(3)))]
        );
    }

    #[test]
    fn it_should_parse_csi_t_as_scroll_down() {
        let cmds = process_bytes(b"\x1b[3T");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::ScrollDown(3)))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI delete / insert / erase character distinction
    // Mutations: wrong command for P, @, X
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_csi_at_as_insert_character() {
        let cmds = process_bytes(b"\x1b[2@");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::InsertCharacter(2)))]
        );
    }

    #[test]
    fn it_should_parse_csi_p_as_delete_character() {
        let cmds = process_bytes(b"\x1b[2P");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::DeleteCharacter(2)))]
        );
    }

    #[test]
    fn it_should_parse_csi_x_as_erase_character() {
        let cmds = process_bytes(b"\x1b[2X");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::EraseCharacter(2)))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI insert / delete line distinction (L vs M)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_csi_l_as_insert_line() {
        let cmds = process_bytes(b"\x1b[4L");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::InsertLine(4)))]
        );
    }

    #[test]
    fn it_should_parse_csi_m_as_delete_line() {
        let cmds = process_bytes(b"\x1b[4M");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::DeleteLine(4)))]
        );
    }

    // -----------------------------------------------------------------------
    // DECSTBM scrolling region: top/bottom defaults and values
    // Mutations: swapped row/col, wrong default (1 vs 0)
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_set_the_scroll_region_to_the_given_top_and_bottom() {
        let cmds = process_bytes(b"\x1b[5;24r");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetScrollingRegion {
                top: 5,
                bottom: 24
            }))]
        );
    }

    #[test]
    fn it_should_default_the_scroll_region_top_to_one() {
        // No params: top=1, bottom=0 (convention for "last line")
        let cmds = process_bytes(b"\x1b[r");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SetScrollingRegion {
                top: 1,
                bottom: 0
            }))]
        );
    }

    // -----------------------------------------------------------------------
    // CSI final bytes with no tests elsewhere
    // Mutations: typo in final-byte match arm, wrong CsiCommand variant
    // -----------------------------------------------------------------------

    #[test]
    fn it_should_parse_csi_f_as_an_alias_of_cup() {
        // 'f' is an alias for 'H' (CursorPosition / HVP).
        // A mutation removing the `| (false, b"", b'f')` arm would produce Error.
        let cmds = process_bytes(b"\x1b[5;10f");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::CursorPosition(5, 10)))]
        );
    }

    #[test]
    fn it_should_move_only_the_row_for_vpa() {
        // 'd' = VPA (Vertical Position Absolute). Per ECMA-48/xterm, VPA moves
        // only the row and leaves the column wherever it already was — it
        // must not reset the column to 1. Regression test for a bug where
        // this was parsed as `CursorPosition(row, 1)`, silently clobbering
        // the column on every VPA.
        let cmds = process_bytes(b"\x1b[7d");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::LinePositionAbsolute(
                7
            )))]
        );
    }

    #[test]
    fn it_should_default_the_vpa_row_to_one() {
        // No param: row defaults to 1 (param_or_1). VPA does not touch the column.
        let cmds = process_bytes(b"\x1b[d");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::LinePositionAbsolute(
                1
            )))]
        );
    }

    #[test]
    fn it_should_parse_csi_c_as_primary_device_attributes() {
        // 'c' with no params triggers PrimaryDeviceAttributes.
        // Mutation: confusing 'c' with other single-char finals.
        let cmds = process_bytes(b"\x1b[c");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(
                CsiCommand::PrimaryDeviceAttributes
            ))]
        );
    }

    #[test]
    fn it_should_parse_csi_n_as_a_device_status_report() {
        // 'n' with param 6 = DSR cursor position request.
        // Mutation: confusing 'n' with 'm' (SGR) or wrong default.
        let cmds = process_bytes(b"\x1b[6n");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::DeviceStatusReport(6)))]
        );
    }

    #[test]
    fn it_should_default_the_device_status_report_parameter_to_zero() {
        // No param: DSR(0).
        let cmds = process_bytes(b"\x1b[n");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::DeviceStatusReport(0)))]
        );
    }

    #[test]
    fn it_should_parse_csi_s_as_save_cursor() {
        // 's' = save cursor (ANSI). Mutation: confusing 's' with 'S' (ScrollUp).
        let cmds = process_bytes(b"\x1b[s");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::SaveCursor))]
        );
    }

    #[test]
    fn it_should_parse_csi_u_as_restore_cursor() {
        // 'u' = restore cursor (ANSI). Mutation: confusing 'u' with 'U'.
        let cmds = process_bytes(b"\x1b[u");
        assert_eq!(
            cmds,
            vec![Command(AnsiCommand::Csi(CsiCommand::RestoreCursor))]
        );
    }
}
