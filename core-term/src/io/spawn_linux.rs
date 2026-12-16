// src/io/spawn_linux.rs

//! Spawn-time file actions and attributes glibc provides but POSIX does not name.

use nix::unistd::Pid;
use std::ffi::{c_char, c_int};

/// `POSIX_SPAWN_SETSID`.
pub(crate) const SETSID: c_int = libc::POSIX_SPAWN_SETSID;

/// No hold on Linux, and none needed: a slave's output is queued on the
/// master's side as it is written, and stays readable there after every slave
/// fd has closed, whichever process closes last (see `held_child.rs`).
pub(crate) const START_HELD: c_int = 0;

/// A child spawned with [`START_HELD`] is already running.
pub(crate) fn release(_pid: Pid) -> nix::Result<()> {
    Ok(())
}

/// Adds a `chdir` to `path` to the child's spawn-time file actions.
///
/// # Safety
/// `actions` must be initialized and `path` a NUL-terminated string that
/// outlives the spawn.
pub(crate) unsafe fn add_chdir(
    actions: *mut libc::posix_spawn_file_actions_t,
    path: *const c_char,
) -> c_int {
    unsafe { libc::posix_spawn_file_actions_addchdir_np(actions, path) }
}
