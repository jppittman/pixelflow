#[cfg(not(target_os = "wasi"))]
mod native;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as os;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as os;

#[cfg(target_os = "wasi")]
mod browser;
#[cfg(target_os = "wasi")]
use browser as os;

pub(super) use os::{configure, play, waker};
