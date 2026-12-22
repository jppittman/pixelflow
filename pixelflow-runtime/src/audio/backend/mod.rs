#[cfg(all(feature = "audio", not(target_os = "wasi")))]
#[path = "../device.rs"]
mod device;
#[cfg(target_os = "wasi")]
pub(crate) mod worklet;
#[cfg(all(feature = "audio", not(target_os = "wasi")))]
use super::AudioScene;
#[cfg(all(test, not(target_os = "wasi")))]
mod tests;
