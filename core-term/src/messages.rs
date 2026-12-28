//! Message types for App thread ↔ Engine communication.
//!
//! The terminal application runs in a worker thread and receives events from
//! the rendering engine and PTY stream as [`TerminalData`] messages.

use crate::ansi::AnsiBatch;
use pixelflow_runtime::EngineEventData;

/// Unified data message for TerminalApp (combines Engine and PTY streams).
#[derive(Debug, Clone)]
pub enum TerminalData {
    /// Data event from the engine (frame request).
    Engine(EngineEventData),
    /// Data from the PTY (text runs and ANSI commands).
    Pty(AnsiBatch),
    /// The PTY child process exited (EOF on the master FD).
    ChildExited,
}
