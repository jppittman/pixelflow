// src/ansi/mod.rs

//! # ANSI Escape Sequence Parser
//!
//! Converts raw PTY byte streams into structured ANSI commands for terminal emulation.
//!
//! ## Architecture: Two-Stage Pipeline
//!
//! ```text
//! PTY Bytes          Lexer              Parser              AnsiBatch
//! (UTF-8)            (tokens)           (state machine)     (text runs + commands)
//!    ↓                ↓                  ↓                   ↓
//! [0x41, 0x1B]  →  [Print('A'),  →  text "A",         →  text: "A",
//!                   C0Control(ESC)]    Csi(...)            commands: [(1, Csi(...)), ...]
//! ```
//!
//! The parser follows the **ANSI/ECMA-48** standard, handling:
//! - **C0 Control codes**: LF, CR, BEL, ESC, etc.
//! - **ESC sequences**: Cursor position, tab stops, character sets
//! - **CSI sequences**: Cursor movement, erase, text attributes (SGR), modes
//! - **OSC sequences**: Operating system commands (title, clipboard, etc.)
//! - **UTF-8 decoding**: Stateful multi-byte character handling
//!
//! ## Stage 1: Lexer (lexer.rs)
//!
//! Converts a **byte stream** into **tokens**.
//!
//! ### Responsibilities
//! - **UTF-8 decoding**: Accumulates bytes into valid Unicode characters
//! - **C0 control detection**: Identifies bytes 0x00-0x1F and 0x7F as control codes
//! - **Printable character extraction**: Emits `Print(char)` tokens
//! - **Incremental processing**: Handles partial multi-byte sequences across chunk boundaries
//!
//! ### Key Detail: Stateful UTF-8
//!
//! The lexer maintains a UTF-8 decoder state across `process_byte()` calls:
//!
//! ```text
//! Scenario: UTF-8 sequence split across chunks
//!
//! Chunk 1: [0xE0, 0xA4]  (start of 3-byte sequence for 'ā')
//! ├─ 0xE0: recognized as 3-byte start → buffer[0]=0xE0, expected=3
//! └─ 0xA4: continuation byte → buffer[1]=0xA4, still need 1 more
//!
//! Chunk 2: [0xB8]  (continuation completes sequence)
//! ├─ 0xB8: continuation byte → buffer[2]=0xB8, now complete
//! └─ Emit Print('ā') token
//! ```
//!
//! ### Failure Handling
//!
//! Invalid UTF-8 sequences (orphaned continuations, invalid starts) emit:
//! - **Replacement token**: `Print('\u{FFFD}')` (Unicode replacement character)
//! - **Logging**: Warnings logged via `log` crate for debugging
//!
//! ## Stage 2: Parser (parser.rs)
//!
//! Converts **tokens** into **commands** using a state machine.
//!
//! ### State Machine Stages
//!
//! 1. **Ground state**: Regular printing or waiting for control
//! 2. **ESC state**: After ESC byte (0x1B)
//! 3. **CSI state**: After ESC+[ (Control Sequence Introducer)
//! 4. **OSC state**: After ESC+] (Operating System Command)
//! 5. **DCS state**: After ESC+P (Device Control String)
//! 6. **Other string states**: PM (Privacy Message), APC (Application Program Command)
//!
//! ### CSI Command Parsing
//!
//! CSI sequences follow the pattern: `ESC [ params ; modifiers final_byte`
//!
//! Example: `ESC [ 1 ; 31 m` → Set Graphics Rendition (bold red)
//!
//! ```text
//! ESC        →  Enter CSI state
//! [          →  Confirms CSI
//! 1          →  Parameter: 1 (bold)
//! ;          →  Parameter separator
//! 31         →  Parameter: 31 (red foreground)
//! m          →  Final byte → emit CsiCommand::SetGraphicsRendition([Bold, Foreground(Red)])
//! ```
//!
//! The parser accumulates parameters as a vector, parsing them only when the final byte arrives.
//! This defers parsing costs until a complete sequence is recognized.
//!
//! ### Supported Command Types
//!
//! Printable characters are not commands: they are the batch's text.
//!
//! | Variant | Example | Meaning |
//! |---------|---------|---------|
//! | C0Control | LF, CR, BEL | ASCII control codes |
//! | Csi(CsiCommand) | CursorPosition(5, 10) | Cursor movement, text attributes |
//! | Esc(EscCommand) | SaveCursor | Direct ESC sequences |
//! | Osc(Vec<u8>) | OSC 0 ; "title" ST | Operating system command (raw bytes) |
//! | Unsupported(...) | Unknown sequence | Parsed but not recognized |
//!
//! ## Stage 3: Application Integration
//!
//! Once parsed into an `AnsiBatch`, the application:
//! 1. **Applies semantics**: text runs → glyphs, SetGraphicsRendition → update text attributes
//! 2. **Updates terminal state**: CursorPosition → move cursor, EraseInLine → clear line
//! 3. **Queues renders**: Signal that screen needs redrawing
//!
//! Example flow:
//! ```text
//! PTY sends: "hello\x1b[1;31m(bold red)\x1b[0m"
//!
//! → Lexer: [Print('h'), Print('e'), Print('l'), Print('l'), Print('o'),
//!           C0Control(ESC), ...]
//! → Parser: AnsiBatch { text: "hello(bold red)",
//!                        commands: [(5, Csi(SetGraphicsRendition([Bold, Foreground(Red)]))),
//!                                   (15, Csi(SetGraphicsRendition([Reset])))] }
//! → App: Render "hello", then "(bold red)" in bold red, then reset
//! ```
//!
//! ## Incremental Processing Contract
//!
//! ### Precondition
//! - `AnsiProcessor` is created once and reused across multiple `process_bytes()` calls
//! - Bytes may arrive in any chunk size (could split multi-byte UTF-8 or multi-byte sequences)
//! - Order is preserved (bytes arrive in the order they were sent by PTY)
//!
//! ### Postcondition
//! - The returned `AnsiBatch` holds all text and complete commands parsed from the bytes
//! - Incomplete sequences (partial UTF-8, partial ESC sequences) are buffered internally
//! - Next `process_bytes()` call will continue from where the previous call left off
//!
//! ### Example: Fragmented Input
//!
//! ```
//! use core_term::ansi::commands::{AnsiCommand, Attribute, CsiCommand};
//! use core_term::ansi::{AnsiParser, AnsiProcessor, AnsiSink};
//! use core_term::color::{Color, NamedColor};
//!
//! #[derive(Default)]
//! struct Record {
//!     text: String,
//!     commands: Vec<AnsiCommand>,
//! }
//! impl AnsiSink for Record {
//!     fn text(&mut self, run: &str) {
//!         self.text.push_str(run);
//!     }
//!     fn command(&mut self, command: AnsiCommand) {
//!         self.commands.push(command);
//!     }
//! }
//!
//! let mut parser = AnsiProcessor::new();
//! let mut seen = Record::default();
//!
//! // First chunk: text, then an incomplete escape sequence. The ESC is held.
//! parser.process_bytes(b"hello\x1b").drain_into(&mut seen);
//! assert_eq!(seen.text, "hello");
//! assert_eq!(seen.commands, []);
//!
//! // Second chunk: completes the sequence.
//! parser.process_bytes(b"[1;31m").drain_into(&mut seen);
//! assert_eq!(
//!     seen.commands,
//!     [AnsiCommand::Csi(CsiCommand::SetGraphicsRendition(vec![
//!         Attribute::Bold,
//!         Attribute::Foreground(Color::Named(NamedColor::Red)),
//!     ]))]
//! );
//! ```
//!
//! ## Design Decisions
//!
//! ### Why Two-Stage?
//! - **Separation of concerns**: UTF-8 decoding is orthogonal to ANSI command recognition
//! - **Simpler state machines**: Lexer handles only UTF-8 state; parser handles only ANSI state
//! - **Correctness**: UTF-8 validation is explicit and testable separately
//!
//! ### Why Stateful?
//! - **Zero-copy**: No intermediate buffer needed; state fits in stack (< 100 bytes)
//! - **Streaming**: Perfect for unbuffered PTY I/O or line-by-line input
//! - **Testable**: Can inject partial sequences and verify state is preserved
//!
//! ### Why Deferred Parameter Parsing?
//! - **Lazy evaluation**: Only parse parameters when a complete sequence is known
//! - **Extensibility**: New command types don't require parser changes; can be added in `commands.rs`
//! - **Performance**: Most sequences have 0-2 parameters; accumulating as strings is fast
//!
//! ## Unsupported Sequences
//!
//! Some ANSI features are parsed but not fully interpreted:
//! - **OSC (Operating System Command)**: Returned as raw bytes; application interprets
//! - **DCS, PM, APC**: Device control; returned as raw bytes
//! - **Character set selection**: Parsed but typically ignored by modern Unicode terminals
//!
//! These are intentionally left to the application layer because:
//! 1. Semantics depend on the terminal (xterm, VT100, etc.)
//! 2. Allows flexibility (e.g., clipboard integration via OSC 52)
//!
//! ## Testing
//!
//! The module includes comprehensive tests covering:
//! - UTF-8 sequences (ASCII, 2-byte, 3-byte, 4-byte, invalid)
//! - Fragmented input (sequences split across chunks)
//! - All CSI command variants
//! - Edge cases (ESC followed by non-sequence, orphaned parameters)

mod batch;
pub mod commands;
mod lexer;
mod parser;

pub use batch::{AnsiBatch, AnsiSink};
pub use commands::AnsiCommand;
use lexer::AnsiLexer;
use parser::{AnsiParser as ParserImpl, is_printable_ascii};

/// Trait for stateful ANSI escape sequence parsers.
///
/// # Overview
///
/// Defines the contract for parsing byte streams into ANSI commands.
/// Implementations are **stateful**: they maintain internal buffers for incomplete
/// sequences and can process input incrementally (one chunk at a time).
///
/// # Contract
///
/// **Precondition**: Parser is in a valid state (just created or from a prior call)
///
/// **Postcondition**:
/// - Returns a batch of all text and complete commands parsed from the bytes
/// - Incomplete sequences are buffered internally
/// - Internal state is updated for next call
///
/// **Determinism**: The same bytes in the same order always produce the same commands
///
/// # Guarantees
///
/// - **Order**: Commands are emitted in the order bytes were received
/// - **Completeness**: Every complete sequence eventually produces a command
/// - **Statelessness of output**: Commands depend only on the byte stream, not on application state
/// - **Streaming**: Parser uses bounded memory regardless of input size
pub trait AnsiParser {
    /// Processes a byte slice and returns everything newly parsed.
    ///
    /// This method feeds the given bytes into the parser's state machine.
    /// Bytes are processed one at a time, updating internal state. When a complete
    /// command sequence is recognized, it's added to the output batch.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Slice of bytes to be processed (any size, including empty)
    ///
    /// # Returns
    ///
    /// The text and commands completed during this call, in order.
    /// Empty if nothing was completed.
    ///
    /// # Note
    ///
    /// The parser may buffer bytes if they form an incomplete sequence.
    /// Call `process_bytes` again with more data to complete the sequence.
    fn process_bytes(&mut self, bytes: &[u8]) -> AnsiBatch;
}

/// Stateful processor for ANSI escape sequence parsing.
///
/// # Overview
///
/// Main entry point for ANSI parsing. Combines a lexer (byte → token) and parser (token → command)
/// into a single, easy-to-use interface.
///
/// # Contract
///
/// **Creation**: `AnsiProcessor::new()` creates a fresh parser ready to process bytes
///
/// **Reuse**: Same instance should be reused across multiple `process_bytes()` calls.
/// This ensures correct handling of sequences split across input chunks.
///
/// **Stateful**: Maintains:
/// - UTF-8 decoder state (for multi-byte characters)
/// - Escape sequence parser state (for incomplete CSI, OSC, etc.)
/// - Command accumulator (returns all completed commands)
///
/// # Memory Usage
///
/// - Fixed overhead: ~500 bytes (state machines, buffers)
/// - Grows with: Max parameter count in CSI (typically 0-10)
/// - No unbounded growth (all strings are capped)
///
/// The [module docs](self) show a sequence split across two calls.
#[derive(Debug, Default)]
pub struct AnsiProcessor {
    pub(super) lexer: AnsiLexer,
    pub(super) parser: ParserImpl,
}

impl AnsiProcessor {
    /// Creates a new, default `AnsiProcessor` ready to process bytes.
    ///
    /// The parser starts in the **ground state**:
    /// - No partial UTF-8 sequences
    /// - No pending escape sequences
    /// - Ready for any input
    #[must_use]
    pub fn new() -> Self {
        AnsiProcessor {
            lexer: AnsiLexer::new(),
            parser: ParserImpl::new(),
        }
    }
}

impl AnsiParser for AnsiProcessor {
    fn process_bytes(&mut self, bytes: &[u8]) -> AnsiBatch {
        let Self { lexer, parser } = self;
        // Printable text is at most one byte out per byte in, bar the rare
        // replacement character; sizing once keeps the hot loop from growing.
        parser.reserve_text(bytes.len());

        let mut rest = bytes;
        while let Some((&byte, tail)) = rest.split_first() {
            // Printable ASCII between sequences needs neither the UTF-8
            // decoder nor the state machine: take the whole run at once.
            if is_printable_ascii(byte) && lexer.is_idle() && parser.is_ground() {
                let run_len = rest
                    .iter()
                    .position(|&b| !is_printable_ascii(b))
                    .unwrap_or(rest.len());
                let (run, after) = rest.split_at(run_len);
                parser.print_ascii_run(run);
                rest = after;
                continue;
            }
            lexer.process_byte(byte, &mut |token| parser.process_token(token));
            rest = tail;
        }
        // Finalize any pending UTF-8 sequence in the lexer.
        lexer.finalize(&mut |token| parser.process_token(token));
        parser.take_batch()
    }
}

// Include tests module if defined in this file
#[cfg(test)]
mod tests; // Assuming tests are in ansi/tests.rs

#[cfg(test)]
mod pict; // PICT-style pairwise covering-array generator (POC)
#[cfg(test)]
mod pict_sgr_tests; // Pairwise SGR parser testing built on `pict`
