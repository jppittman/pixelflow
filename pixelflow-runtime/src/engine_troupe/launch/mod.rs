#[cfg(not(target_os = "wasi"))]
mod native;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::configure;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::play;
#[cfg(target_os = "wasi")]
mod browser;
#[cfg(target_os = "wasi")]
pub(super) use crate::platform::web::waker;
#[cfg(target_os = "wasi")]
pub(super) use browser::configure;
#[cfg(target_os = "wasi")]
pub(super) use browser::play;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::ops;
#[cfg(target_os = "linux")]
pub(super) use linux::waker;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos::ops;
#[cfg(target_os = "macos")]
pub(super) use macos::waker;
