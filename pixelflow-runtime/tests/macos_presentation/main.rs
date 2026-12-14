//! macOS presentation against a real window server, on the main thread.
//!
//! AppKit refuses a window made off the main thread, and libtest runs every test on a thread
//! of its own, so this target has no libtest harness (`harness = false` in `Cargo.toml`): its
//! `main` is the test runner, and speaks enough of libtest's command line for `cargo test` and
//! `cargo nextest` to list and run each test by name.

#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod platform;

#[cfg(not(target_os = "macos"))]
#[path = "elsewhere.rs"]
mod platform;

fn main() {
    platform::main();
}
