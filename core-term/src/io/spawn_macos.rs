// src/io/spawn_macos.rs

//! Spawn-time file actions and attributes macOS provides but POSIX does not name.

use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use std::ffi::{c_char, c_int};

/// `POSIX_SPAWN_SETSID`: the libc crate doesn't expose it for Apple targets.
/// Value from macOS `<spawn.h>` (available since 10.13).
pub(crate) const SETSID: c_int = 0x0400;

/// Spawn flag that leaves the child stopped before its first instruction, with
/// its file actions already applied, until [`release`].
///
/// macOS needs the hold: the last close of a PTY's slave side discards output
/// the master has not read, so the child must not be able to exit while the
/// parent still holds a slave fd (see `held_child.rs`).
pub(crate) const START_HELD: c_int = libc::POSIX_SPAWN_START_SUSPENDED;

/// Lets a child spawned with [`START_HELD`] run.
pub(crate) fn release(pid: Pid) -> nix::Result<()> {
    kill(pid, Signal::SIGCONT)
}

unsafe extern "C" {
    // In libSystem since macOS 10.15; the libc crate does not bind it for Apple targets.
    fn posix_spawn_file_actions_addchdir_np(
        actions: *mut libc::posix_spawn_file_actions_t,
        path: *const c_char,
    ) -> c_int;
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
    unsafe { posix_spawn_file_actions_addchdir_np(actions, path) }
}
