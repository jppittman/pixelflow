// Public API - organized under api module
pub mod api;
pub mod audio;

// Internal modules
pub mod config;
pub(crate) mod coordinator_node;
pub mod display;
pub(crate) mod driver_line;
pub(crate) mod engine_core;
pub(crate) mod engine_node;
pub mod engine_troupe;
pub mod error;
pub mod geometry;
pub mod input;
pub mod pixel;
pub mod platform;
pub mod render_coordinator;
pub mod testing;
pub use error::RuntimeError;
pub mod traits;
pub mod vsync_actor;

// Re-export public API types at crate root (new, preferred)
pub use api::public::*;

// Re-export priority-channel as actor module
/// Actor model primitives (message passing, scheduling, priority lanes)
pub use actor_scheduler as actor;

pub use config::{EngineConfig, WindowConfig};
pub use platform::PlatformInit;

pub use engine_troupe::EngineTroupe;
