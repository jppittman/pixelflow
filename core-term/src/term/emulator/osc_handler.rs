// src/term/emulator/osc_handler.rs

use super::TerminalEmulator;
use crate::term::action::{EmulatorAction, Selection, SelectionReport};
use crate::term::base64;
use log::debug;

/// OSC 52: manipulate selection data.
const OSC_SELECTION: u32 = 52;
/// An OSC 52 payload asking for the selection's contents back.
const OSC_SELECTION_QUERY: &str = "?";

impl TerminalEmulator {
    pub(super) fn handle_osc(&mut self, data: Vec<u8>) -> Option<EmulatorAction> {
        let osc_str = String::from_utf8_lossy(&data);
        // PERFORMANCE: Avoid heap allocation from splitn().collect::<Vec<_>>() by using split_once().
        // This makes OSC parsing faster and avoids unnecessary memory allocations.
        let (ps_str, content_str) = match osc_str.split_once(';') {
            Some((ps, content)) => (ps, content),
            None => {
                // No semicolon found, treat the whole string as Ps, content is empty
                debug!(
                    "OSC sequence without semicolon: '{}'. Interpreting Ps='{}', Pt=''",
                    osc_str, osc_str
                );
                (osc_str.as_ref(), "")
            }
        };

        // Ps is a number. A sequence whose Ps is not one names no command, so
        // it is ignored, as xterm ignores it: guessing "set the title" would
        // let any malformed sequence rename the window.
        let Ok(ps) = ps_str.parse::<u32>() else {
            debug!(
                "Ignoring OSC with a non-numeric command code: Ps='{}', Pt='{}'",
                ps_str, content_str
            );
            return None;
        };

        match ps {
            // OSC Set Icon Name (0) or Set Window Title (2)
            0 | 2 => Some(EmulatorAction::SetTitle(content_str.to_string())),
            OSC_SELECTION => set_selection(content_str),
            _ => {
                debug!(
                    "Unhandled OSC command code: Ps={}, Pt='{}'",
                    ps, content_str
                );
                None
            }
        }
    }
}

/// OSC 52 `Pc;Pd`: put base64-encoded `Pd` in the selections `Pc` names.
///
/// `c` (or no target at all, which xterm reads as its configured default) is
/// the clipboard; `p` alone is the primary selection. A `Pd` of `?` asks for
/// the selection's contents to be written back to the program; whether that
/// is answered is the app's call (`behavior.allow_clipboard_read`).
fn set_selection(content: &str) -> Option<EmulatorAction> {
    let (targets, payload) = content.split_once(';')?;
    let selection = match (
        targets.is_empty() || targets.contains('c'),
        targets.contains('p'),
    ) {
        (false, true) => Selection::Primary,
        _ => Selection::Clipboard,
    };
    if payload == OSC_SELECTION_QUERY {
        return Some(EmulatorAction::ReportSelection {
            selection,
            report: SelectionReport::new(targets),
        });
    }
    let text = String::from_utf8(base64::decode(payload)?).ok()?;
    Some(EmulatorAction::Copy { selection, text })
}

#[cfg(test)]
mod tests {
    use crate::ansi::commands::AnsiCommand;
    use crate::term::action::{EmulatorAction, Selection};
    use crate::term::{EmulatorInput, TerminalEmulator};

    fn osc(payload: &str) -> Option<EmulatorAction> {
        TerminalEmulator::new(80, 24).interpret_input(EmulatorInput::Ansi(AnsiCommand::Osc(
            payload.as_bytes().to_vec(),
        )))
    }

    fn copy(selection: Selection, text: &str) -> Option<EmulatorAction> {
        Some(EmulatorAction::Copy {
            selection,
            text: text.to_string(),
        })
    }

    #[test]
    fn it_should_put_osc_52_decoded_text_in_the_named_selection() {
        assert_eq!(osc("52;c;aGVsbG8="), copy(Selection::Clipboard, "hello"));
        assert_eq!(osc("52;;aGVsbG8"), copy(Selection::Clipboard, "hello"));
        assert_eq!(osc("52;p;aMOpbGxv"), copy(Selection::Primary, "héllo"));
        assert_eq!(osc("52;c;"), copy(Selection::Clipboard, ""));
    }

    /// `p` alone means primary; `p` alongside `c` does not — the clipboard
    /// target wins, the same as `c` alone.
    #[test]
    fn it_should_write_the_clipboard_when_osc_52_targets_both_clipboard_and_primary() {
        assert_eq!(osc("52;cp;aGVsbG8="), copy(Selection::Clipboard, "hello"));
        assert_eq!(osc("52;pc;aGVsbG8="), copy(Selection::Clipboard, "hello"));
    }

    #[test]
    fn it_should_ask_for_the_named_selection_and_echo_its_target_on_an_osc_52_query() {
        let Some(EmulatorAction::ReportSelection { selection, report }) = osc("52;c;?") else {
            panic!("a query must ask for the selection");
        };
        assert_eq!(selection, Selection::Clipboard);
        assert_eq!(report.reply("hi"), b"\x1b]52;c;aGk=\x1b\\".to_vec());

        let Some(EmulatorAction::ReportSelection { selection, report }) = osc("52;p;?") else {
            panic!("a query must ask for the selection");
        };
        assert_eq!(selection, Selection::Primary);
        assert_eq!(report.reply(""), b"\x1b]52;p;\x1b\\".to_vec());
    }

    #[test]
    fn it_should_ignore_an_osc_whose_command_code_is_not_a_number() {
        assert_eq!(osc("5x2;hello"), None);
        assert_eq!(osc("title;hello"), None);
        assert_eq!(osc(";hello"), None);
        assert_eq!(osc("Implicit Title"), None, "no code and no semicolon");
        assert_eq!(osc("-0;hello"), None);
    }

    #[test]
    fn it_should_set_the_title_only_for_osc_0_and_osc_2() {
        let title = |text: &str| Some(EmulatorAction::SetTitle(text.to_string()));
        assert_eq!(osc("0;hello"), title("hello"));
        assert_eq!(osc("2;hello"), title("hello"));
        assert_eq!(osc("2"), title(""), "a code with no text is an empty title");
        assert_eq!(osc("1;hello"), None, "icon name alone is not the title");
    }

    #[test]
    fn it_should_ignore_a_malformed_osc_52_payload() {
        assert_eq!(osc("52;c;not base64!"), None);
        assert_eq!(osc("52;c;/w=="), None, "0xFF is not UTF-8");
    }

    #[test]
    fn it_should_preserve_interior_nul_bytes_in_osc_title_and_clipboard_payloads() {
        use crate::ansi::{AnsiParser, AnsiProcessor, AnsiSink};

        struct ActionCollector {
            emulator: TerminalEmulator,
            actions: Vec<EmulatorAction>,
        }

        impl AnsiSink for ActionCollector {
            fn text(&mut self, _run: &str) {}

            fn command(&mut self, command: AnsiCommand) {
                if let Some(action) = self.emulator.interpret_input(EmulatorInput::Ansi(command)) {
                    self.actions.push(action);
                }
            }
        }

        assert_eq!(
            osc("0;hello\0world"),
            Some(EmulatorAction::SetTitle("hello\0world".to_string()))
        );
        assert_eq!(
            osc("2;hello\0world"),
            Some(EmulatorAction::SetTitle("hello\0world".to_string()))
        );
        // "YQBi" decodes to "a\0b".
        assert_eq!(osc("52;c;YQBi"), copy(Selection::Clipboard, "a\0b"));

        let mut parser = AnsiProcessor::new();
        let mut collector = ActionCollector {
            emulator: TerminalEmulator::new(80, 24),
            actions: Vec::new(),
        };
        for raw in [
            b"\x1b]0;hello\x00world\x07".as_slice(),
            b"\x1b]52;c;YQBi\x07".as_slice(),
        ] {
            let mut batch = parser.process_bytes(raw);
            batch.drain_into(&mut collector);
        }

        assert_eq!(
            collector.actions,
            vec![
                EmulatorAction::SetTitle("hello\0world".to_string()),
                EmulatorAction::Copy {
                    selection: Selection::Clipboard,
                    text: "a\0b".to_string(),
                },
            ]
        );
    }
}
