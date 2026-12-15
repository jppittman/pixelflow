// Public API - organized under api module
pub mod api;
pub mod audio;

// Internal modules
pub mod config;
pub(crate) mod coordinator_node;
pub mod display;
pub(crate) mod engine_core;
pub mod engine_troupe;
pub mod error;
pub mod input;
pub mod pixel;
pub mod platform;
pub mod render_coordinator;
pub use platform::support::*;
pub mod traits;
pub mod vsync_actor;

// Re-export public API types at crate root (new, preferred)
pub use api::public::*;

// Re-export priority-channel as actor module
/// Actor model primitives (message passing, scheduling, priority lanes)
pub use actor_scheduler as actor;

// Make private API available throughout crate (not exported)
#[allow(unused_imports)]
use api::private::*;

pub use config::{EngineConfig, WindowConfig};

// `Troupe` is the engine's actor-scheduler wiring; `EngineTroupe` is the name callers use.
pub use engine_troupe::Troupe as EngineTroupe;
