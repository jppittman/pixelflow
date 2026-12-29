//! A native application enters through Rust's process entry point.

/// Start the same application function on every supported platform.
/// Invoke once at the root of the application crate with a zero-argument function.
#[macro_export]
macro_rules! application {
    ($run:path) => {
        fn main() {
            $run()
        }
    };
}
