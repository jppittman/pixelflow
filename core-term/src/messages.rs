//! What the terminal app is sent, by the engine and by the PTY.

use crate::ansi::AnsiBatch;
use actor_scheduler::{ActorHandle, Message};
use pixelflow_runtime::{EngineEventControl, EngineEventData, EngineEventManagement};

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

/// Anything the terminal app can be sent.
pub type AppMessage = Message<TerminalData, EngineEventControl, EngineEventManagement>;

/// One producer's way to the terminal app.
pub type TerminalAppHandle = ActorHandle<TerminalData, EngineEventControl, EngineEventManagement>;
